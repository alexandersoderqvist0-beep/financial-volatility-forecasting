# Financial Volatility Forecasting

> **Status:** work in progress. Phase 1 (data and exploratory analysis) and Phase 2 (evaluation
> framework) are complete; Phase 3 (benchmark models) is next. A plain-language account of the
> work so far is in [`docs/PROGRESS_REPORT.md`](docs/PROGRESS_REPORT.md). The exploratory
> analysis of the development period 2010–2019, with figures, is in
> [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb).

Can signal processing and machine learning improve forecasts of **5-day future realized
variance** of the S&P 500 ETF (SPY) compared with established statistical and financial
benchmarks?

This repository is a research-style study rather than a trading system. It compares:

- **Benchmarks:** historical volatility, EWMA (RiskMetrics), GARCH(1,1), log-HAR, VIX
- **Machine learning:** Ridge regression and gradient-boosted trees (XGBoost)
- **Signal processing features:** Kalman-filtered latent log-variance and FFT-based spectral
  features

under a leakage-free walk-forward design with purging, a pre-registered final test period
(2020 onwards) and Diebold–Mariano tests on the QLIKE loss.

## Planned structure of this README

1. Research question and hypotheses
2. Data and its limitations
3. Target definition and evaluation methodology
4. Models and features
5. Results
6. Limitations and honest discussion
7. How to reproduce

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Data is downloaded with `yfinance` and is not stored in the repository
(see `data/README.md`).

## License

To be decided.
