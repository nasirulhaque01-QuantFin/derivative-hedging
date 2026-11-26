"""Market simulation and Black-Scholes analytics.

The simulator deliberately separates the physical drift used for path generation
from the risk-free rate used to mark the option. This makes the experiment's
measure choices explicit and prevents accidental look-ahead through terminal
payoffs.
"""

from __future__ import annotations

import numpy as np


def _norm_cdf(x: np.ndarray | float) -> np.ndarray:
    """Fast, dependency-free normal CDF (Abramowitz-Stegun approximation)."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * ax)
    poly = t * (
        0.319381530
        + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    density = np.exp(-0.5 * ax * ax) / np.sqrt(2.0 * np.pi)
    approx = 1.0 - density * poly
    return np.where(x >= 0.0, approx, 1.0 - approx)


def black_scholes_call(
    spot: np.ndarray | float,
    strike: float,
    tau: np.ndarray | float,
    rate: float,
    volatility: np.ndarray | float,
) -> np.ndarray:
    """European call price, with exact intrinsic value at expiry."""
    s = np.asarray(spot, dtype=np.float64)
    t = np.asarray(tau, dtype=np.float64)
    vol = np.asarray(volatility, dtype=np.float64)
    safe_t = np.maximum(t, 1e-12)
    safe_vol = np.maximum(vol, 1e-8)
    root_t = np.sqrt(safe_t)
    d1 = (np.log(np.maximum(s, 1e-12) / strike) + (rate + 0.5 * safe_vol**2) * safe_t) / (
        safe_vol * root_t
    )
    d2 = d1 - safe_vol * root_t
    value = s * _norm_cdf(d1) - strike * np.exp(-rate * safe_t) * _norm_cdf(d2)
    return np.where(t <= 0.0, np.maximum(s - strike, 0.0), value)


def black_scholes_delta(
    spot: np.ndarray | float,
    strike: float,
    tau: np.ndarray | float,
    rate: float,
    volatility: np.ndarray | float,
) -> np.ndarray:
    """European call delta, using the standard terminal convention."""
    s = np.asarray(spot, dtype=np.float64)
    t = np.asarray(tau, dtype=np.float64)
    vol = np.asarray(volatility, dtype=np.float64)
    safe_t = np.maximum(t, 1e-12)
    safe_vol = np.maximum(vol, 1e-8)
    d1 = (np.log(np.maximum(s, 1e-12) / strike) + (rate + 0.5 * safe_vol**2) * safe_t) / (
        safe_vol * np.sqrt(safe_t)
    )
    terminal = np.where(s > strike, 1.0, np.where(s < strike, 0.0, 0.5))
    return np.where(t <= 0.0, terminal, _norm_cdf(d1))


def simulate_gbm_paths(
    n_paths: int,
    n_steps: int,
    spot0: float,
    maturity: float,
    drift: float,
    volatility: float,
    seed: int,
) -> np.ndarray:
    """Simulate exact-discretization GBM paths, including initial spot."""
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    increments = (drift - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * z
    log_paths = np.cumsum(increments, axis=1)
    paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    paths[:, 0] = spot0
    paths[:, 1:] = spot0 * np.exp(log_paths)
    return paths


def simulate_piecewise_gbm_paths(
    n_paths: int,
    spot0: float,
    maturity: float,
    volatilities: np.ndarray,
    drift: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """GBM with a deterministic volatility schedule; returns spot and state vol paths."""
    vols = np.asarray(volatilities, dtype=np.float64)
    n_steps = len(vols)
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    increments = (drift - 0.5 * vols[None, :] ** 2) * dt + vols[None, :] * np.sqrt(dt) * z
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = spot0
    paths[:, 1:] = spot0 * np.exp(np.cumsum(increments, axis=1))
    state_vols = np.empty_like(paths)
    state_vols[:, :-1] = vols[None, :]
    state_vols[:, -1] = vols[-1]
    return paths, state_vols


def simulate_merton_jump_paths(
    n_paths: int,
    n_steps: int,
    spot0: float,
    maturity: float,
    drift: float,
    volatility: float,
    jump_intensity: float,
    jump_mean: float,
    jump_volatility: float,
    seed: int,
) -> np.ndarray:
    """Merton jump-diffusion paths with compensator-adjusted drift."""
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    counts = rng.poisson(jump_intensity * dt, size=(n_paths, n_steps))
    jump_z = rng.standard_normal((n_paths, n_steps))
    jump_log = counts * jump_mean + np.sqrt(counts) * jump_volatility * jump_z
    compensator = jump_intensity * (np.exp(jump_mean + 0.5 * jump_volatility**2) - 1.0)
    increments = (
        (drift - compensator - 0.5 * volatility**2) * dt
        + volatility * np.sqrt(dt) * z
        + jump_log
    )
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = spot0
    paths[:, 1:] = spot0 * np.exp(np.cumsum(increments, axis=1))
    return paths
