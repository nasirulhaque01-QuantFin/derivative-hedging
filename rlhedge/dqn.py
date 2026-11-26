"""Small, auditable NumPy implementation of Double DQN."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 48
    replay_capacity: int = 100_000
    batch_size: int = 64
    gamma: float = 0.98
    learning_rate: float = 8e-4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay_steps: int = 60_000
    warmup_steps: int = 2_000
    train_interval: int = 4
    target_update_interval: int = 750
    gradient_clip: float = 5.0


class MLP:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, rng: np.random.Generator):
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_size), (hidden_size, hidden_size))
        self.b2 = np.zeros(hidden_size)
        self.w3 = rng.normal(0.0, np.sqrt(1.0 / hidden_size), (hidden_size, output_size))
        self.b3 = np.zeros(output_size)
        self._adam_m = [np.zeros_like(x) for x in self.parameters()]
        self._adam_v = [np.zeros_like(x) for x in self.parameters()]
        self._adam_t = 0

    def parameters(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def copy_from(self, other: "MLP") -> None:
        for dst, src in zip(self.parameters(), other.parameters()):
            dst[...] = src

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(z2, 0.0)
        q = h2 @ self.w3 + self.b3
        return q, (x, z1, h1, z2, h2)

    def train_batch(self, x: np.ndarray, actions: np.ndarray, targets: np.ndarray, lr: float, clip: float) -> float:
        q, cache = self.forward(x)
        chosen = q[np.arange(len(x)), actions]
        errors = chosen - targets
        # Huber loss is robust to rare large terminal/path moves.
        abs_e = np.abs(errors)
        loss = np.where(abs_e <= 1.0, 0.5 * errors**2, abs_e - 0.5).mean()
        grad_chosen = np.where(abs_e <= 1.0, errors, np.sign(errors)) / len(x)
        grad_q = np.zeros_like(q)
        grad_q[np.arange(len(x)), actions] = grad_chosen
        x0, z1, h1, z2, h2 = cache
        gw3 = h2.T @ grad_q
        gb3 = grad_q.sum(axis=0)
        gh2 = grad_q @ self.w3.T
        gz2 = gh2 * (z2 > 0.0)
        gw2 = h1.T @ gz2
        gb2 = gz2.sum(axis=0)
        gh1 = gz2 @ self.w2.T
        gz1 = gh1 * (z1 > 0.0)
        gw1 = x0.T @ gz1
        gb1 = gz1.sum(axis=0)
        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
        if norm > clip:
            grads = [g * (clip / (norm + 1e-12)) for g in grads]
        self._adam_t += 1
        for p, g, m, v in zip(self.parameters(), grads, self._adam_m, self._adam_v):
            m[...] = 0.9 * m + 0.1 * g
            v[...] = 0.999 * v + 0.001 * (g * g)
            m_hat = m / (1.0 - 0.9**self._adam_t)
            v_hat = v / (1.0 - 0.999**self._adam_t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return float(loss)


class ReplayBuffer:
    def __init__(self, capacity: int, state_size: int):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_size))
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity)
        self.next_states = np.zeros((capacity, state_size))
        self.dones = np.zeros(capacity, dtype=bool)
        self.size = 0
        self.cursor = 0

    def add(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> None:
        i = self.cursor
        self.states[i], self.actions[i], self.rewards[i] = s, a, r
        self.next_states[i], self.dones[i] = ns, done
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        idx = rng.integers(0, self.size, size=n)
        return self.states[idx], self.actions[idx], self.rewards[idx], self.next_states[idx], self.dones[idx]


class DQNAgent:
    def __init__(self, state_size: int, action_size: int, config: DQNConfig, seed: int = 0):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.online = MLP(state_size, config.hidden_size, action_size, self.rng)
        self.target = MLP(state_size, config.hidden_size, action_size, self.rng)
        self.target.copy_from(self.online)
        self.replay = ReplayBuffer(config.replay_capacity, state_size)
        self.action_size = action_size
        self.steps = 0

    @property
    def epsilon(self) -> float:
        c = self.config
        fraction = min(1.0, self.steps / c.epsilon_decay_steps)
        return c.epsilon_start + fraction * (c.epsilon_end - c.epsilon_start)

    def act(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_size))
        q, _ = self.online.forward(state[None, :])
        return int(np.argmax(q[0]))

    def act_batch(self, states: np.ndarray) -> np.ndarray:
        """Deterministic batched inference for fast, reproducible evaluation."""
        q, _ = self.online.forward(np.asarray(states, dtype=np.float64))
        return np.argmax(q, axis=1)

    def observe(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> float | None:
        self.replay.add(s, a, r, ns, done)
        self.steps += 1
        c = self.config
        if self.replay.size < c.warmup_steps:
            return None
        if self.steps % c.train_interval != 0:
            return None
        states, actions, rewards, next_states, dones = self.replay.sample(c.batch_size, self.rng)
        next_online, _ = self.online.forward(next_states)
        next_actions = np.argmax(next_online, axis=1)
        next_target, _ = self.target.forward(next_states)
        bootstrap = next_target[np.arange(c.batch_size), next_actions]
        targets = rewards + c.gamma * (~dones) * bootstrap
        loss = self.online.train_batch(states, actions, targets, c.learning_rate, c.gradient_clip)
        if self.steps % c.target_update_interval == 0:
            self.target.copy_from(self.online)
        return loss

    def save(self, path: str) -> None:
        np.savez(path, **{f"p{i}": p for i, p in enumerate(self.online.parameters())}, steps=self.steps)

    def load(self, path: str) -> None:
        data = np.load(path)
        for i, p in enumerate(self.online.parameters()):
            p[...] = data[f"p{i}"]
        self.target.copy_from(self.online)
        self.steps = int(data["steps"])
