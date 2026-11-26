import numpy as np

from rlhedge.market import black_scholes_call, black_scholes_delta, simulate_gbm_paths


def test_putative_call_bounds_and_monotonicity():
    spots = np.array([80.0, 100.0, 120.0])
    calls = black_scholes_call(spots, 100.0, 0.25, 0.0, 0.2)
    assert np.all(calls >= np.maximum(spots - 100.0, 0.0))
    assert np.all(calls <= spots)
    assert np.all(np.diff(calls) > 0.0)


def test_delta_bounds_and_atm_symmetry():
    delta = black_scholes_delta(np.array([50.0, 100.0, 150.0]), 100.0, 0.1, 0.0, 0.2)
    assert np.all((0.0 <= delta) & (delta <= 1.0))
    assert 0.50 < delta[1] < 0.55


def test_simulation_is_seed_reproducible():
    a = simulate_gbm_paths(4, 3, 100.0, 0.1, 0.0, 0.2, 7)
    b = simulate_gbm_paths(4, 3, 100.0, 0.1, 0.0, 0.2, 7)
    np.testing.assert_array_equal(a, b)
    assert np.all(a[:, 0] == 100.0)

