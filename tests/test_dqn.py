import numpy as np

from rlhedge.dqn import DQNAgent, DQNConfig


def test_checkpoint_roundtrip(tmp_path):
    cfg = DQNConfig(warmup_steps=2, batch_size=2, train_interval=1)
    agent = DQNAgent(5, 3, cfg, seed=9)
    s = np.array([0.0, 1.0, 0.0, 0.5, 0.5])
    for _ in range(4):
        agent.observe(s, 1, -0.1, s, False)
    before, _ = agent.online.forward(s[None, :])
    path = tmp_path / "agent.npz"
    agent.save(str(path))
    restored = DQNAgent(5, 3, cfg, seed=100)
    restored.load(str(path))
    after, _ = restored.online.forward(s[None, :])
    np.testing.assert_allclose(before, after)

