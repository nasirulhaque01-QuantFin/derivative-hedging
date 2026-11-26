"""Markov decision process for a short European call hedge."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .market import black_scholes_call, black_scholes_delta, simulate_gbm_paths


@dataclass(frozen=True)
class HedgeConfig:
    spot0: float = 100.0
    strike: float = 100.0
    maturity: float = 30.0 / 252.0
    n_steps: int = 30
    rate: float = 0.0
    drift: float = 0.0
    transaction_cost: float = 0.002
    cost_penalty: float = 0.02
    reward_scale: float = 1000.0
    action_count: int = 21


class HedgingEnvironment:
    """Single-path episodic environment.

    State = [log-moneyness, time remaining, current hedge, BS delta, volatility].
    Action = target hedge ratio on an evenly spaced grid in [0, 1].
    Reward = negative conditional variance of the local hedge error minus an
    explicit transaction-cost penalty, both normalized by initial spot. This is
    a low-noise estimator of the mean-variance objective in Kolm and Ritter.
    Terminal realized wealth is separately retained for economic evaluation.
    """

    def __init__(self, config: HedgeConfig, volatility: float, seed: int = 0):
        self.config = config
        self.volatility = float(volatility)
        self.rng = np.random.default_rng(seed)
        self.action_grid = np.linspace(0.0, 1.0, config.action_count)
        self.path: np.ndarray | None = None
        self.vol_path: np.ndarray | None = None
        self.step_index = 0
        self.hedge = 0.0
        self.cash = 0.0
        self.total_cost = 0.0
        self.total_turnover = 0.0

    def reset(
        self,
        seed: int | None = None,
        path: np.ndarray | None = None,
        vol_path: np.ndarray | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if path is None:
            path_seed = int(self.rng.integers(0, 2**31 - 1))
            path = simulate_gbm_paths(
                1,
                self.config.n_steps,
                self.config.spot0,
                self.config.maturity,
                self.config.drift,
                self.volatility,
                path_seed,
            )[0]
        if len(path) != self.config.n_steps + 1:
            raise ValueError("path must contain n_steps + 1 prices")
        self.path = np.asarray(path, dtype=np.float64)
        if vol_path is None:
            self.vol_path = np.full(self.config.n_steps + 1, self.volatility, dtype=np.float64)
        else:
            if len(vol_path) != self.config.n_steps + 1:
                raise ValueError("vol_path must contain n_steps + 1 observations")
            self.vol_path = np.asarray(vol_path, dtype=np.float64)
        self.step_index = 0
        self.hedge = 0.0
        premium = float(
            black_scholes_call(
                self.config.spot0,
                self.config.strike,
                self.config.maturity,
                self.config.rate,
                self.vol_path[0],
            )
        )
        self.cash = premium
        self.total_cost = 0.0
        self.total_turnover = 0.0
        return self._state()

    def _state(self) -> np.ndarray:
        assert self.path is not None and self.vol_path is not None
        s = self.path[self.step_index]
        tau = self.config.maturity * (1.0 - self.step_index / self.config.n_steps)
        current_vol = float(self.vol_path[self.step_index])
        delta = float(black_scholes_delta(s, self.config.strike, tau, self.config.rate, current_vol))
        return np.array(
            [
                np.log(s / self.config.strike),
                tau / self.config.maturity,
                self.hedge,
                delta,
                current_vol / 0.40,
            ],
            dtype=np.float64,
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        if self.path is None or self.vol_path is None:
            raise RuntimeError("reset must be called before step")
        if not 0 <= action < len(self.action_grid):
            raise ValueError("invalid action index")
        return self.step_target(float(self.action_grid[action]))

    def step_target(self, target: float) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        """Advance using a continuous target; used for an exact delta baseline."""
        if self.path is None:
            raise RuntimeError("reset must be called before step")
        if not 0.0 <= target <= 1.0:
            raise ValueError("target hedge must lie in [0, 1]")
        cfg = self.config
        s0 = float(self.path[self.step_index])
        tau0 = cfg.maturity * (1.0 - self.step_index / cfg.n_steps)
        vol0 = float(self.vol_path[self.step_index])
        option0 = float(black_scholes_call(s0, cfg.strike, tau0, cfg.rate, vol0))
        delta0 = float(black_scholes_delta(s0, cfg.strike, tau0, cfg.rate, vol0))

        trade = target - self.hedge
        cost = cfg.transaction_cost * s0 * abs(trade)
        self.cash -= trade * s0 + cost
        self.total_cost += cost
        self.total_turnover += abs(trade)
        self.hedge = target

        self.step_index += 1
        s1 = float(self.path[self.step_index])
        tau1 = cfg.maturity * (1.0 - self.step_index / cfg.n_steps)
        vol1 = float(self.vol_path[self.step_index])
        option1 = float(black_scholes_call(s1, cfg.strike, tau1, cfg.rate, vol1))
        residual = self.hedge * (s1 - s0) - (option1 - option0)
        dt = cfg.maturity / cfg.n_steps
        conditional_variance = (
            (self.hedge - delta0) ** 2 * vol0**2 * s0**2 * dt / cfg.spot0**2
        )
        reward = -cfg.reward_scale * (
            conditional_variance + cfg.cost_penalty * cost / cfg.spot0
        )
        done = self.step_index == cfg.n_steps
        if done:
            payoff = max(s1 - cfg.strike, 0.0)
            terminal_wealth = self.cash + self.hedge * s1 - payoff
            next_state = np.zeros(5, dtype=np.float64)
        else:
            terminal_wealth = float("nan")
            next_state = self._state()
        info = {
            "cost": cost,
            "turnover": abs(trade),
            "residual": residual,
            "conditional_variance": conditional_variance,
            "terminal_wealth": terminal_wealth,
            "hedge": self.hedge,
        }
        return next_state, float(reward), done, info
