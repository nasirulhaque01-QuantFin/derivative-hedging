"""Multi-seed, strong-baseline, and stress-test benchmark for the conference paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlhedge.dqn import DQNAgent, DQNConfig
from rlhedge.environment import HedgeConfig
from rlhedge.evaluation import (
    delta_band_targets,
    exact_delta_targets,
    no_hedge_targets,
    paired_bootstrap_scenarios,
    run_policy_vectorized,
    summarize_scenarios,
)
from rlhedge.market import simulate_gbm_paths, simulate_merton_jump_paths, simulate_piecewise_gbm_paths
from scripts.run_experiment import train_agent


def agent_targets(agent: DQNAgent, config: HedgeConfig):
    grid = np.linspace(0.0, 1.0, config.action_count)
    return lambda states: grid[agent.act_batch(states)]


def ensemble_targets(agents: list[DQNAgent], config: HedgeConfig):
    policies = [agent_targets(a, config) for a in agents]
    return lambda states: np.median(np.vstack([p(states) for p in policies]), axis=0)


def load_or_train_agents(
    seeds: list[int], episodes: int, config: HedgeConfig, checkpoint_dir: Path, history_dir: Path
) -> tuple[list[DQNAgent], pd.DataFrame]:
    agents: list[DQNAgent] = []
    histories = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    original = ROOT / "output" / "checkpoints" / "dqn_hedger.npz"
    for index, seed in enumerate(seeds):
        checkpoint = checkpoint_dir / f"dqn_seed_{index + 1}.npz"
        history_path = history_dir / f"training_seed_{index + 1}.csv"
        agent = DQNAgent(5, config.action_count, DQNConfig(), seed=seed)
        if checkpoint.exists():
            agent.load(str(checkpoint))
            history = pd.read_csv(history_path)
            print(f"seed {index + 1}/{len(seeds)}: reused conference checkpoint")
        elif index == 0 and original.exists() and episodes == 1800:
            agent.load(str(original))
            history = pd.read_csv(ROOT / "output" / "results" / "training_history.csv")
            agent.save(str(checkpoint))
            history.to_csv(history_path, index=False)
            print(f"seed {index + 1}/{len(seeds)}: reused original validated checkpoint")
        else:
            print(f"seed {index + 1}/{len(seeds)}: training with seed={seed}")
            agent, history = train_agent(episodes, seed, config)
            agent.save(str(checkpoint))
            history.to_csv(history_path, index=False)
        history = history.copy()
        history.insert(0, "seed_index", index + 1)
        history.insert(1, "seed", seed)
        histories.append(history)
        agents.append(agent)
    return agents, pd.concat(histories, ignore_index=True)


def tune_delta_band(config: HedgeConfig, n_paths: int, seed: int) -> tuple[float, pd.DataFrame]:
    rows = []
    candidates = np.round(np.arange(0.0, 0.251, 0.025), 3)
    validation_sets = {
        name: (simulate_gbm_paths(n_paths, config.n_steps, config.spot0, config.maturity, config.drift, vol, seed + i), vol)
        for i, (name, vol) in enumerate((("Low", 0.10), ("Base", 0.20), ("High", 0.35)))
    }
    for band in candidates:
        frames = []
        for name, (paths, vol) in validation_sets.items():
            frames.append(run_policy_vectorized(paths, vol, config, "Delta band", delta_band_targets(float(band)), name))
        raw = pd.concat(frames, ignore_index=True)
        rows.append(
            {
                "band": band,
                "mean_reward": raw.episode_reward.mean(),
                "mean_squared_pnl": np.mean(raw.terminal_pnl**2),
                "mean_cost": raw.transaction_cost.mean(),
            }
        )
    table = pd.DataFrame(rows)
    # Reward is fixed before test evaluation and matches the RL control objective.
    best = float(table.loc[table.mean_reward.idxmax(), "band"])
    return best, table


def scenario_sets(config: HedgeConfig, n_paths: int, seed: int):
    scenarios = []
    for i, (name, vol) in enumerate((("GBM low 10%", 0.10), ("GBM base 20%", 0.20), ("GBM high 35%", 0.35))):
        paths = simulate_gbm_paths(n_paths, config.n_steps, config.spot0, config.maturity, config.drift, vol, seed + i * 1000)
        scenarios.append((name, paths, vol))
    schedule = np.r_[np.full(config.n_steps // 2, 0.10), np.full(config.n_steps - config.n_steps // 2, 0.35)]
    switch_paths, switch_vols = simulate_piecewise_gbm_paths(
        n_paths, config.spot0, config.maturity, schedule, config.drift, seed + 10_000
    )
    scenarios.append(("OOD volatility switch", switch_paths, switch_vols))
    jump_paths = simulate_merton_jump_paths(
        n_paths, config.n_steps, config.spot0, config.maturity, config.drift, 0.20,
        jump_intensity=2.0, jump_mean=-0.05, jump_volatility=0.10, seed=seed + 20_000,
    )
    scenarios.append(("OOD Merton jumps", jump_paths, 0.20))
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--validation-paths", type=int, default=3000)
    parser.add_argument("--test-paths", type=int, default=5000)
    parser.add_argument("--master-seed", type=int, default=20260904)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "conference")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results_dir = args.output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    config = HedgeConfig()
    seeds = [args.master_seed + 1000 * i for i in range(args.seeds)]
    started = time.perf_counter()
    agents, histories = load_or_train_agents(
        seeds, args.episodes, config, args.output / "checkpoints", results_dir / "seed_histories"
    )
    histories.to_csv(results_dir / "training_histories.csv", index=False)

    best_band, validation = tune_delta_band(config, args.validation_paths, args.master_seed + 300_000)
    validation.to_csv(results_dir / "band_validation.csv", index=False)
    print(f"validation-selected delta band: {best_band:.3f}")

    policies = [(f"DQN seed {i+1}", agent_targets(agent, config)) for i, agent in enumerate(agents)]
    policies += [
        ("DQN median ensemble", ensemble_targets(agents, config)),
        (f"Delta band {best_band:.3f}", delta_band_targets(best_band)),
        ("Exact delta", exact_delta_targets),
        ("No hedge", no_hedge_targets),
    ]
    raw_frames = []
    for scenario, paths, vols in scenario_sets(config, args.test_paths, args.master_seed + 500_000):
        print(f"evaluating {scenario}")
        for name, policy in policies:
            raw_frames.append(run_policy_vectorized(paths, vols, config, name, policy, scenario))
    raw = pd.concat(raw_frames, ignore_index=True)
    summary = summarize_scenarios(raw)
    inference = paired_bootstrap_scenarios(
        raw,
        "DQN median ensemble",
        ("Exact delta", f"Delta band {best_band:.3f}"),
        n_boot=1000,
        seed=args.master_seed + 700_000,
    )
    raw.to_csv(results_dir / "pathwise_results.csv", index=False)
    summary.to_csv(results_dir / "summary_metrics.csv", index=False)
    inference.to_csv(results_dir / "paired_bootstrap.csv", index=False)

    dqn_seeds = summary[summary.policy.str.startswith("DQN seed")]
    seed_stability = (
        dqn_seeds.groupby("scenario")
        .agg(
            rmse_mean=("rmse", "mean"), rmse_seed_std=("rmse", "std"), rmse_min=("rmse", "min"), rmse_max=("rmse", "max"),
            cost_mean=("mean_cost", "mean"), cost_seed_std=("mean_cost", "std"), reward_mean=("mean_reward", "mean"),
        )
        .reset_index()
    )
    seed_stability.to_csv(results_dir / "seed_stability.csv", index=False)
    metadata = {
        "study": "Conference benchmark: robust RL derivative hedging",
        "episodes_per_seed": args.episodes,
        "training_seeds": seeds,
        "validation_paths_per_regime": args.validation_paths,
        "test_paths_per_scenario": args.test_paths,
        "selected_delta_band": best_band,
        "selection_rule": "maximize mean validation reward across three GBM volatility regimes",
        "test_scenarios": [x[0] for x in scenario_sets(config, 1, args.master_seed + 500_000)],
        "elapsed_seconds": time.perf_counter() - started,
        "hedge_config": vars(config),
        "dqn_config": vars(agents[0].config),
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (results_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nMain summary:\n", summary[summary.policy.isin(["DQN median ensemble", "Exact delta", f"Delta band {best_band:.3f}"])].to_string(index=False))
    print(f"elapsed_seconds={metadata['elapsed_seconds']:.1f}")


if __name__ == "__main__":
    main()

