# Reinforcement Learning Derivative Hedging

**Conference benchmark + portfolio case study.** This repository now includes a five-seed Double DQN study, a frozen median ensemble, a validation-tuned delta no-trade-band baseline, paired bootstrap inference, and out-of-distribution volatility-switch and jump-diffusion tests.

## Headline result

The DQN ensemble reduces transaction cost versus exact delta in all five scenarios and significantly improves squared terminal P&L under both out-of-distribution stresses. It does **not** beat the tuned no-trade band overall. The contribution is a rigorous benchmark showing why deep-hedging claims require friction-aware classical baselines.

An auditable research implementation of dynamic hedging for a short European call under proportional transaction costs. A NumPy Double DQN chooses target stock hedge ratios and is compared, path-for-path, with Black-Scholes delta hedging in low, base, and high volatility regimes.

## Research question

Can a transaction-cost-aware RL policy reduce the combined burden of hedging error and turnover relative to a textbook delta hedge when trading is discrete and costly?

The project does **not** claim universal dominance. It tests that narrower proposition in a controlled GBM/Black-Scholes laboratory and reports both favorable and unfavorable outcomes with paired uncertainty estimates.

## Method at a glance

- Liability: one short at-the-money European call, 30 trading days to expiry.
- Market: GBM paths at 10%, 20%, and 35% annualized volatility; zero drift/rate by default.
- State: log-moneyness, remaining time, current hedge, analytic delta, observed volatility.
- Action: 21 target hedge ratios from 0 to 1.
- Reward: negative conditional variance of the one-step hedge residual, normalized by spot squared, minus a direct transaction-cost penalty. The analytic local-variance reward reduces Monte Carlo noise; final comparisons still use realized terminal P&L on unseen paths.
- Agent: Double DQN with replay memory, target network, Huber loss, Adam, exploration decay, and domain randomization across regimes.
- Baselines: exact continuous Black-Scholes delta hedge and no hedge.
- Evaluation: 5,000 held-out paths per regime, shared across methods, with paired bootstrap confidence intervals.

## Reproduce

From the repository root:

```powershell
python scripts/run_experiment.py --episodes 1800 --test-paths 5000
python scripts/build_report.py
python scripts/run_conference_benchmark.py --seeds 5 --episodes 1800 --validation-paths 3000 --test-paths 5000
python scripts/build_conference_outputs.py
```

For a fast smoke run:

```powershell
python scripts/run_experiment.py --episodes 60 --test-paths 100 --output output/smoke
```

The full run writes the checkpoint and all pathwise evidence to `output/`; the final report is `output/pdf/rl_derivative_hedging_report.pdf`.

## Repository map

```text
rlhedge/                market, environment, DQN, and evaluation modules
scripts/                experiment and report entry points
tests/                  accounting, analytics, reproducibility, checkpoint tests
output/results/         pathwise data, summary statistics, bootstrap intervals
output/checkpoints/     trained DQN parameters
output/pdf/             final research report
output/conference/      multi-seed checkpoints and conference evidence
docs/                   research card and claim boundaries
```

## Scientific limitations

The simulator assumes GBM, known contemporaneous volatility, proportional costs, European exercise, and one stock hedge instrument. These choices make causal attribution and baseline validation clean, but they are not a claim of production readiness. The report specifies extensions to stochastic volatility, jumps, nonlinear impact, model misspecification, richer books, and walk-forward market calibration.

## Core references

- Bühler, Gonon, Teichmann, and Wood (2019), “Deep Hedging,” *Quantitative Finance*, 19(8), 1271-1291. https://doi.org/10.1080/14697688.2019.1571683
- Kolm and Ritter (2019), “Dynamic Replication and Hedging: A Reinforcement Learning Approach,” *Journal of Financial Data Science*, 1(1), 159-171. https://doi.org/10.3905/jfds.2019.1.1.159
- Buehler reference implementation: https://github.com/hansbuehler/deephedging
- FinRL research framework: https://github.com/AI4Finance-Foundation/FinRL
