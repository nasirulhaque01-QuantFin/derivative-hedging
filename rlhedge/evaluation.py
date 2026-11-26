"""Paired-policy backtesting and uncertainty quantification."""

from __future__ import annotations

from dataclasses import asdict
from typing import Callable
import numpy as np
import pandas as pd

from .environment import HedgeConfig, HedgingEnvironment
from .market import black_scholes_call, black_scholes_delta, simulate_gbm_paths


Policy = Callable[[np.ndarray], int]
BatchTargetPolicy = Callable[[np.ndarray], np.ndarray]


def run_policy(
    paths: np.ndarray,
    volatility: float,
    config: HedgeConfig,
    policy_name: str,
    policy: Policy | None = None,
) -> pd.DataFrame:
    """Evaluate one policy path-by-path with exact accounting."""
    env = HedgingEnvironment(config, volatility)
    records: list[dict[str, float | int | str]] = []
    for path_id, path in enumerate(paths):
        state = env.reset(path=path)
        rewards = 0.0
        while True:
            if policy_name == "Delta hedge":
                target = float(state[3])
                next_state, reward, done, info = env.step_target(target)
            elif policy_name == "No hedge":
                next_state, reward, done, info = env.step_target(0.0)
            elif policy is not None:
                action = policy(state)
                next_state, reward, done, info = env.step(action)
            else:
                raise ValueError("a policy callback is required")
            state = next_state
            rewards += reward
            if done:
                records.append(
                    {
                        "path_id": path_id,
                        "policy": policy_name,
                        "volatility": volatility,
                        "terminal_pnl": info["terminal_wealth"],
                        "transaction_cost": env.total_cost,
                        "turnover": env.total_turnover,
                        "episode_reward": rewards,
                    }
                )
                break
    return pd.DataFrame.from_records(records)


def metric_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Risk and implementation metrics by regime and policy."""
    rows = []
    for (vol, policy), group in raw.groupby(["volatility", "policy"], sort=True):
        pnl = group["terminal_pnl"].to_numpy()
        losses = -pnl
        var95 = float(np.quantile(losses, 0.95))
        tail = losses[losses >= var95]
        rows.append(
            {
                "volatility": vol,
                "regime": {0.10: "Low", 0.20: "Base", 0.35: "High"}.get(float(vol), f"{vol:.0%}"),
                "policy": policy,
                "mean_pnl": pnl.mean(),
                "pnl_std": pnl.std(ddof=1),
                "rmse": np.sqrt(np.mean(pnl**2)),
                "loss_var_95": var95,
                "loss_cvar_95": tail.mean(),
                "mean_cost": group["transaction_cost"].mean(),
                "mean_turnover": group["turnover"].mean(),
                "mean_reward": group["episode_reward"].mean(),
                "n_paths": len(group),
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap(raw: pd.DataFrame, n_boot: int = 1000, seed: int = 20260904) -> pd.DataFrame:
    """Paired bootstrap CIs for RL minus delta on shared test paths."""
    rng = np.random.default_rng(seed)
    rows = []
    for vol, frame in raw.groupby("volatility"):
        pivot_pnl = frame.pivot(index="path_id", columns="policy", values="terminal_pnl")
        pivot_cost = frame.pivot(index="path_id", columns="policy", values="transaction_cost")
        if not {"DQN", "Delta hedge"}.issubset(pivot_pnl.columns):
            continue
        d_mse = pivot_pnl["DQN"].to_numpy() ** 2 - pivot_pnl["Delta hedge"].to_numpy() ** 2
        d_cost = pivot_cost["DQN"].to_numpy() - pivot_cost["Delta hedge"].to_numpy()
        n = len(d_mse)
        indices = rng.integers(0, n, size=(n_boot, n))
        for name, values in [("squared_pnl", d_mse), ("transaction_cost", d_cost)]:
            means = values[indices].mean(axis=1)
            rows.append(
                {
                    "volatility": vol,
                    "metric": name,
                    "estimate": values.mean(),
                    "ci_low": np.quantile(means, 0.025),
                    "ci_high": np.quantile(means, 0.975),
                    "probability_dqn_better": float(np.mean(means < 0.0)),
                    "n_paths": n,
                    "n_bootstrap": n_boot,
                }
            )
    return pd.DataFrame(rows)


def policy_surface(policy: Policy, config: HedgeConfig) -> pd.DataFrame:
    """Interpretable slices through the learned policy."""
    grid = np.linspace(0.75, 1.25, 41) * config.strike
    rows = []
    for vol in (0.10, 0.20, 0.35):
        for tau_fraction in (1.0, 0.5, 0.1):
            tau = config.maturity * tau_fraction
            for prior_hedge in (0.0, 0.5, 1.0):
                for spot in grid:
                    delta = float(black_scholes_delta(spot, config.strike, tau, config.rate, vol))
                    state = np.array(
                        [np.log(spot / config.strike), tau_fraction, prior_hedge, delta, vol / 0.40]
                    )
                    action = policy(state)
                    rows.append(
                        {
                            "spot": spot,
                            "volatility": vol,
                            "tau_fraction": tau_fraction,
                            "prior_hedge": prior_hedge,
                            "bs_delta": delta,
                            "dqn_hedge": np.linspace(0.0, 1.0, config.action_count)[action],
                        }
                    )
    return pd.DataFrame(rows)


def build_test_paths(config: HedgeConfig, n_paths: int, seed: int) -> dict[float, np.ndarray]:
    return {
        vol: simulate_gbm_paths(
            n_paths,
            config.n_steps,
            config.spot0,
            config.maturity,
            config.drift,
            vol,
            seed + i * 10_000,
        )
        for i, vol in enumerate((0.10, 0.20, 0.35))
    }


def config_record(config: HedgeConfig) -> dict[str, float | int]:
    return asdict(config)


def run_policy_vectorized(
    paths: np.ndarray,
    vol_paths: np.ndarray | float,
    config: HedgeConfig,
    policy_name: str,
    target_policy: BatchTargetPolicy,
    scenario: str,
) -> pd.DataFrame:
    """Vectorized pathwise ledger used by the conference benchmark."""
    paths = np.asarray(paths, dtype=np.float64)
    n_paths, width = paths.shape
    if width != config.n_steps + 1:
        raise ValueError("paths have incompatible horizon")
    if np.isscalar(vol_paths):
        vols = np.full_like(paths, float(vol_paths))
    else:
        vols = np.asarray(vol_paths, dtype=np.float64)
        if vols.shape != paths.shape:
            raise ValueError("vol_paths must match paths")
    premium = black_scholes_call(
        np.full(n_paths, config.spot0), config.strike, config.maturity, config.rate, vols[:, 0]
    )
    cash = premium.copy()
    hedge = np.zeros(n_paths)
    total_cost = np.zeros(n_paths)
    turnover = np.zeros(n_paths)
    episode_reward = np.zeros(n_paths)
    dt = config.maturity / config.n_steps
    for t in range(config.n_steps):
        spot = paths[:, t]
        tau = config.maturity * (1.0 - t / config.n_steps)
        vol = vols[:, t]
        delta = black_scholes_delta(spot, config.strike, tau, config.rate, vol)
        states = np.column_stack(
            [np.log(spot / config.strike), np.full(n_paths, tau / config.maturity), hedge, delta, vol / 0.40]
        )
        target = np.clip(np.asarray(target_policy(states), dtype=np.float64), 0.0, 1.0)
        if target.shape != hedge.shape:
            raise ValueError("target_policy must return one target per path")
        trade = target - hedge
        cost = config.transaction_cost * spot * np.abs(trade)
        cash -= trade * spot + cost
        total_cost += cost
        turnover += np.abs(trade)
        conditional_variance = (target - delta) ** 2 * vol**2 * spot**2 * dt / config.spot0**2
        episode_reward -= config.reward_scale * (
            conditional_variance + config.cost_penalty * cost / config.spot0
        )
        hedge = target
    terminal = paths[:, -1]
    pnl = cash + hedge * terminal - np.maximum(terminal - config.strike, 0.0)
    return pd.DataFrame(
        {
            "path_id": np.arange(n_paths),
            "scenario": scenario,
            "policy": policy_name,
            "terminal_pnl": pnl,
            "transaction_cost": total_cost,
            "turnover": turnover,
            "episode_reward": episode_reward,
        }
    )


def exact_delta_targets(states: np.ndarray) -> np.ndarray:
    return states[:, 3]


def no_hedge_targets(states: np.ndarray) -> np.ndarray:
    return np.zeros(len(states))


def delta_band_targets(band: float) -> BatchTargetPolicy:
    """Return a symmetric no-trade-band policy around analytic delta."""
    def policy(states: np.ndarray) -> np.ndarray:
        prior = states[:, 2]
        delta = states[:, 3]
        lower = np.clip(delta - band, 0.0, 1.0)
        upper = np.clip(delta + band, 0.0, 1.0)
        return np.where(prior < lower, lower, np.where(prior > upper, upper, prior))
    return policy


def summarize_scenarios(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, policy), group in raw.groupby(["scenario", "policy"], sort=False):
        pnl = group.terminal_pnl.to_numpy()
        loss = -pnl
        q95 = float(np.quantile(loss, 0.95))
        rows.append(
            {
                "scenario": scenario,
                "policy": policy,
                "mean_pnl": pnl.mean(),
                "pnl_std": pnl.std(ddof=1),
                "rmse": np.sqrt(np.mean(pnl**2)),
                "loss_var_95": q95,
                "loss_cvar_95": loss[loss >= q95].mean(),
                "mean_cost": group.transaction_cost.mean(),
                "mean_turnover": group.turnover.mean(),
                "mean_reward": group.episode_reward.mean(),
                "n_paths": len(group),
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap_scenarios(
    raw: pd.DataFrame,
    focal_policy: str,
    baselines: tuple[str, ...],
    n_boot: int = 1000,
    seed: int = 20260904,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for scenario, frame in raw.groupby("scenario", sort=False):
        for baseline in baselines:
            left = frame[frame.policy == focal_policy].set_index("path_id")
            right = frame[frame.policy == baseline].set_index("path_id")
            common = left.index.intersection(right.index)
            if len(common) == 0:
                continue
            differences = {
                "squared_pnl": left.loc[common, "terminal_pnl"].to_numpy() ** 2 - right.loc[common, "terminal_pnl"].to_numpy() ** 2,
                "transaction_cost": left.loc[common, "transaction_cost"].to_numpy() - right.loc[common, "transaction_cost"].to_numpy(),
            }
            idx = rng.integers(0, len(common), size=(n_boot, len(common)))
            for metric, values in differences.items():
                means = values[idx].mean(axis=1)
                rows.append(
                    {
                        "scenario": scenario,
                        "focal_policy": focal_policy,
                        "baseline": baseline,
                        "metric": metric,
                        "estimate": values.mean(),
                        "ci_low": np.quantile(means, 0.025),
                        "ci_high": np.quantile(means, 0.975),
                        "probability_focal_better": np.mean(means < 0.0),
                        "n_paths": len(common),
                    }
                )
    return pd.DataFrame(rows)
