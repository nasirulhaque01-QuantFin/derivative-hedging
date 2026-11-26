import numpy as np

from rlhedge.environment import HedgeConfig, HedgingEnvironment


def test_zero_cost_constant_path_accounting():
    cfg = HedgeConfig(n_steps=2, transaction_cost=0.0)
    env = HedgingEnvironment(cfg, volatility=0.2)
    state = env.reset(path=np.array([100.0, 100.0, 100.0]))
    assert state.shape == (5,)
    _, _, done, _ = env.step(0)
    assert not done
    _, _, done, info = env.step(0)
    assert done
    # Short-call premium remains when the ATM option expires worthless.
    assert info["terminal_wealth"] > 0.0


def test_transaction_cost_is_symmetric_in_trade_direction():
    cfg = HedgeConfig(n_steps=2, transaction_cost=0.01, action_count=3)
    env = HedgingEnvironment(cfg, volatility=0.2)
    env.reset(path=np.array([100.0, 100.0, 100.0]))
    _, _, _, first = env.step(2)
    _, _, _, second = env.step(0)
    assert first["cost"] == second["cost"] == 1.0
    assert env.total_turnover == 2.0


def test_action_bounds_enforced():
    cfg = HedgeConfig(n_steps=1)
    env = HedgingEnvironment(cfg, volatility=0.2)
    env.reset(path=np.array([100.0, 101.0]))
    try:
        env.step(cfg.action_count)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range action should fail")

