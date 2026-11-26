"""Train Double DQN and execute paired out-of-sample hedging benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlhedge.dqn import DQNAgent, DQNConfig
from rlhedge.environment import HedgeConfig, HedgingEnvironment
from rlhedge.evaluation import build_test_paths, config_record, metric_table, paired_bootstrap, policy_surface, run_policy


def train_agent(episodes: int, seed: int, config: HedgeConfig) -> tuple[DQNAgent, pd.DataFrame]:
    dqn_config = DQNConfig(epsilon_decay_steps=max(20_000, episodes * config.n_steps * 3 // 4))
    agent = DQNAgent(5, config.action_count, dqn_config, seed=seed)
    rng = np.random.default_rng(seed + 1)
    env = HedgingEnvironment(config, volatility=0.20, seed=seed + 2)
    history = []
    losses: list[float] = []
    rolling_rewards: list[float] = []
    start = time.perf_counter()
    regimes = np.array([0.10, 0.20, 0.35])
    for episode in range(1, episodes + 1):
        # Domain randomization: balanced regime sampling prevents the policy from
        # being a base-volatility specialist.
        env.volatility = float(regimes[(episode - 1) % len(regimes)])
        state = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        total_reward = 0.0
        while True:
            action = agent.act(state, explore=True)
            next_state, reward, done, _ = env.step(action)
            loss = agent.observe(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)
            state = next_state
            total_reward += reward
            if done:
                break
        rolling_rewards.append(total_reward)
        if episode == 1 or episode % 100 == 0 or episode == episodes:
            history.append(
                {
                    "episode": episode,
                    "steps": agent.steps,
                    "epsilon": agent.epsilon,
                    "mean_reward_100": float(np.mean(rolling_rewards[-100:])),
                    "mean_loss_1000_updates": float(np.mean(losses[-1000:])) if losses else np.nan,
                    "elapsed_seconds": time.perf_counter() - start,
                }
            )
            print(
                f"episode={episode:4d} epsilon={agent.epsilon:.3f} "
                f"reward100={np.mean(rolling_rewards[-100:]):.6f}"
            )
    return agent, pd.DataFrame(history)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--test-paths", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--reuse-checkpoint", action="store_true", help="skip training and reuse output/checkpoints/dqn_hedger.npz")
    args = parser.parse_args()
    results_dir = args.output / "results"
    checkpoint_dir = args.output / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config = HedgeConfig()
    checkpoint_path = checkpoint_dir / "dqn_hedger.npz"
    if args.reuse_checkpoint:
        agent = DQNAgent(5, config.action_count, DQNConfig(), seed=args.seed)
        agent.load(str(checkpoint_path))
        history = pd.read_csv(results_dir / "training_history.csv")
    else:
        agent, history = train_agent(args.episodes, args.seed, config)
        agent.save(str(checkpoint_path))
        history.to_csv(results_dir / "training_history.csv", index=False)

    test_sets = build_test_paths(config, args.test_paths, args.seed + 100_000)
    frames = []
    for vol, paths in test_sets.items():
        frames.append(run_policy(paths, vol, config, "DQN", lambda s: agent.act(s, explore=False)))
        frames.append(run_policy(paths, vol, config, "Delta hedge"))
        frames.append(run_policy(paths, vol, config, "No hedge"))
    raw = pd.concat(frames, ignore_index=True)
    metrics = metric_table(raw)
    bootstrap = paired_bootstrap(raw)
    surface = policy_surface(lambda s: agent.act(s, explore=False), config)
    raw.to_csv(results_dir / "pathwise_results.csv", index=False)
    metrics.to_csv(results_dir / "summary_metrics.csv", index=False)
    bootstrap.to_csv(results_dir / "paired_bootstrap.csv", index=False)
    surface.to_csv(results_dir / "policy_surface.csv", index=False)

    # Fixed-policy sensitivity: does the 20 bp-trained policy remain sensible if
    # realized costs differ? Reuse the first 2,000 paths to keep this deterministic.
    sensitivity_tables = []
    sensitivity_n = min(args.test_paths, 2000)
    for cost in (0.0, 0.001, 0.002, 0.005):
        sensitivity_cfg = replace(config, transaction_cost=cost)
        cost_frames = []
        for vol, paths in test_sets.items():
            subset = paths[:sensitivity_n]
            cost_frames.append(
                run_policy(subset, vol, sensitivity_cfg, "DQN", lambda s: agent.act(s, explore=False))
            )
            cost_frames.append(run_policy(subset, vol, sensitivity_cfg, "Delta hedge"))
        cost_table = metric_table(pd.concat(cost_frames, ignore_index=True))
        cost_table.insert(0, "transaction_cost_rate", cost)
        sensitivity_tables.append(cost_table)
    sensitivity = pd.concat(sensitivity_tables, ignore_index=True)
    sensitivity.to_csv(results_dir / "cost_sensitivity.csv", index=False)
    metadata = {
        "experiment": "Double DQN dynamic hedge for a short European call",
        "seed": args.seed,
        "training_episodes": args.episodes,
        "test_paths_per_regime": args.test_paths,
        "hedge_config": config_record(config),
        "dqn_config": vars(agent.config),
        "regimes": {"low": 0.10, "base": 0.20, "high": 0.35},
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (results_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nOut-of-sample metrics:\n", metrics.to_string(index=False))
    print("\nPaired bootstrap:\n", bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
