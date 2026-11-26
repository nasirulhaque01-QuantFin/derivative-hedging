# Reinforcement Learning for Derivative Hedging

Can a learned hedge trade less without taking on too much hedging risk? This study benchmarks a NumPy Double DQN hedging a short European call against Black–Scholes delta, a validation-tuned no-trade band, and an unhedged position.

## Results

Across 5,000 simulated test paths per scenario, the five-seed median ensemble cut transaction costs by 10.3–31.6% relative to exact delta in the 10%, 20%, and 35% volatility scenarios. Its terminal P&L standard deviation was higher in all three. Under the volatility-switch and jump scenarios, it cut mean squared terminal P&L by 3.3–5.7% versus exact delta. The tuned no-trade band was the stronger overall benchmark.

## Run

Use Python 3.10 or newer. Run these commands from this folder in a virtual environment.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python scripts/run_conference_benchmark.py --seeds 5 --episodes 1800 --validation-paths 3000 --test-paths 5000
python scripts/build_conference_outputs.py
```

The benchmark simulates its own paths. It uses observed volatility, proportional transaction costs, and discrete rebalancing. Its conclusions apply to that simulation setup.

## Evidence

- [Benchmark metrics](output/conference/results/summary_metrics.csv)
- [Paired bootstrap results](output/conference/results/paired_bootstrap.csv)
- [Research paper](output/pdf/conference_paper_strong_baselines.pdf)
- [Research design and references](docs/research_card.md)
