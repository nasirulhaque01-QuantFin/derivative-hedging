# Research card

## Claim boundary

This benchmark does not claim that reinforcement learning universally improves option hedging. It tests a Double DQN against exact Black-Scholes delta and a validation-tuned no-trade band in a transparent synthetic laboratory.

## Main evidence

- Five independent training seeds, 1,800 episodes per seed.
- Frozen median-action ensemble; no best-seed selection.
- 3,000 validation paths per volatility regime used only to select the classical band width.
- 5,000 locked test paths in each of five scenarios.
- Paired bootstrap inference on shared paths.
- Out-of-distribution volatility-switch and Merton jump stresses.

## Central conclusion

The ensemble reduces cost relative to exact delta in every scenario and improves squared terminal P&L under the two out-of-distribution stresses. A tuned delta no-trade band remains stronger overall. The study therefore supports RL robustness relative to a frictionless textbook hedge, while rejecting superiority over a well-tuned friction-aware classical policy.

## Intended use

- Reproducible teaching and research benchmark.
- Baseline for extensions to stochastic volatility, nonlinear impact, richer derivative books, and continuous-control algorithms.
- Portfolio evidence of quantitative research and ML engineering capability.

## Not intended for

- Live trading or investment decisions.
- Claims about real-market profitability.
- Production risk management without external calibration and governance.

## Reproducibility risks

The simulator is synthetic, the DQN uses a discrete action grid, only five optimization seeds are reported, and the local variance reward is not a direct terminal CVaR objective. These limitations are disclosed in the paper and retained as explicit future work.

