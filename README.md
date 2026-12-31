# Financial Volatility Forecasting

> **Status:** work in progress. Phases 1–3 (data, evaluation framework, benchmark models) are
> complete; phase 4 (machine learning) is next. All results below are from the **validation
> period 2015–2019**. The final test period (2020 onwards) has not been touched and will be
> evaluated once, after the hypotheses are preregistered. A plain-language account of the work
> is in [`docs/PROGRESS_REPORT.md`](docs/PROGRESS_REPORT.md).

Can signal processing and machine learning improve forecasts of **5-day future realized
variance** of the S&P 500 ETF (SPY), compared with established statistical and financial
benchmarks?

This repository is a research-style study, not a trading system. Its goal is a correct,
reproducible and honestly reported comparison, not a model that "wins".

## The question

Volatility (how much prices fluctuate) is central to risk management, option pricing and
portfolio construction. It cannot be observed directly, but it is predictable: calm and
turbulent periods cluster. The study asks whether newer methods add anything over the
established forecasts:

- **Benchmarks:** naive constant, historical volatility, EWMA (RiskMetrics), GARCH(1,1),
  raw and calibrated VIX, log-HAR, and HAR with VIX
- **Signal processing** (phase 5): a Kalman-filtered latent log-variance and FFT-based spectral
  features
- **Machine learning** (phase 4): Ridge regression and gradient-boosted trees (XGBoost)

The four hypotheses (established models beat a constant; VIX adds information to past
volatility; machine learning beats log-HAR; signal-processing features improve machine
learning) are set out in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 (in Swedish).

## Data and target

- Daily prices 2010 → today for SPY, QQQ, IWM, TLT, GLD and the VIX index, from Yahoo Finance
  (adjusted closes, so returns include dividends). Data is downloaded by a script and never
  committed.
- Daily log return $r_t = \ln(C_t / C_{t-1})$.
- **Target:** the realized variance of the next five trading days,
  $RV_t = r_{t+1}^2 + \dots + r_{t+5}^2$, forecast at the close of day $t$.
- **Development period 2010–2019** (initial training to 2014, validation 2015–2019);
  **final test period 2020 onwards**, kept untouched.

## How models are evaluated

- **Walk-forward:** standing on each validation day, a model forecasts using only the data
  available then. Models are retrained every 21 trading days on an expanding window.
- **Purge:** a 5-day outcome is only known five days later, so a training row $s$ is allowed at
  forecast day $t$ only if $s + 5 \le t$.
- **Losses:** QLIKE $= y/\hat y - \ln(y/\hat y) - 1$ and MSE on the variance scale. Both rank
  models correctly even though $RV$ is a noisy measure of the true variance (Patton 2011).
  Errors in annualized volatility are reported for readability only.
- **Log-scale models** are trained on $\ln RV$ and transformed back with the bias correction
  $\exp(\hat z + s^2/2)$, where $s^2$ is estimated on out-of-sample residuals.

### Guarding against look-ahead bias

The most common error in forecasting studies is a model that quietly sees the future. This
project guards against it in code, not only by care:

- **Truncation test:** every feature is computed on data cut off at day $t$ and compared with
  its value on the full series; any difference reveals use of future data. The test checks
  itself with features known to leak.
- **The walk-forward engine** gives a model only rows up to day $t$, never the outcome column,
  and computes the outcomes itself after cutting the data, so validation outcomes never use a
  2020 return. The test period is locked unless explicitly unlocked.
- **Mutation checks:** typical leakage bugs (a purge one day short, a centred window, a missing
  bias correction, …) were deliberately inserted one at a time; the tests caught each.
- 160 automated tests run on every change (GitHub Actions).

## Results so far: benchmarks on the validation period

Forecast days 2015-01-02 … 2019-12-23, 1 253 per model. Point estimates only: the 5-day
outcomes overlap, and significance (Diebold–Mariano) is tested in phase 6.

| Model | QLIKE | MSE (10⁻⁷) | RMSE vol (pp) | MZ b | MZ R² | Mean forecast / mean outcome |
|---|---|---|---|---|---|---|
| B7 HAR+VIX | **0.430** | 2.02 | **5.44** | 0.86 | 0.33 | 0.93 |
| B5 VIX calibrated | 0.438 | **1.98** | 5.45 | 0.96 | 0.33 | 0.92 |
| B4 VIX raw | 0.547 | 2.11 | 6.68 | 1.01 | 0.34 | 1.37 |
| B3 GARCH(1,1) | 0.558 | 2.44 | 6.46 | 0.75 | 0.19 | 1.08 |
| level HAR (secondary) | 0.570 | 2.41 | 6.61 | 0.86 | 0.19 | 1.12 |
| B6 log-HAR | 0.594 | 2.55 | 6.88 | 0.71 | 0.18 | 1.21 |
| B2 EWMA | 0.666 | 2.62 | 6.66 | 0.66 | 0.15 | 1.01 |
| B0 naive constant | 0.770 | 3.08 | 8.43 | −0.58 | 0.00 | 1.30 |
| B1 historical vol | 0.783 | 2.96 | 7.04 | 0.49 | 0.11 | 1.01 |

![Benchmark ranking on QLIKE and MSE](results/figures/validation_ranking.png)

![Forecast and realized volatility 2015–2019](results/figures/validation_forecasts.png)

**What the validation results show** (details and more figures in
[`notebooks/02_benchmarks.ipynb`](notebooks/02_benchmarks.ipynb)):

- The models that use **VIX** lead on both losses. Adding VIX to log-HAR lowers QLIKE from 0.594
  to 0.430, with the gain spread over the whole period.
- **Raw VIX** follows realized variance closely (slope ≈ 1) but is 37 % too high on average: the
  variance risk premium. A simple calibration fixes the level.
- **log-HAR** is weaker than expected: its forecasts swing more than the outcomes justify
  (Mincer–Zarnowitz slope 0.71), and its daily component (a single squared return) is too noisy
  to be used.
- **The regime matters:** every mean-reverting model over-forecasts the record-calm year 2017,
  by a factor of 2 or more.
- The bar for the machine-learning and signal-processing models is therefore HAR+VIX, not
  log-HAR.

The exploratory analysis of the data (2010–2019) is in
[`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb).

## Reproduce

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt   # exact versions used
pip install -e . --no-deps
pytest                                 # 160 tests

python scripts/download_data.py        # raw prices -> data/raw/ (frozen; --force to replace)
python scripts/preprocess_data.py      # quality and calendar checks -> data/processed/daily.parquet
python scripts/build_features.py       # -> data/processed/features.parquet
python scripts/run_experiments.py      # benchmarks on the validation period -> results/
```

Yahoo Finance back-adjusts history when dividends are paid, so a later download can differ
slightly from the one used here; the download script stores a SHA-256 hash per file to make such
differences visible (see [`data/README.md`](data/README.md)).

## Repository layout

```
configs/default.yaml   all dates, tickers, windows and settings
src/volforecast/       the package: data/, features/, models/, evaluation/, utils/
scripts/               entry points: download, preprocess, build features, run experiments
tests/                 pytest, one file per module (incl. the truncation test)
notebooks/             analysis and figures; they only read saved results
results/               metrics tables and figures (forecasts are recreated, not committed)
docs/                  project plan, decision log, progress report
```

## Limitations

- One asset (SPY) and one horizon (5 days); daily closing prices only (no intraday data).
- Yahoo Finance via the unofficial `yfinance` library is convenient but not an institutional
  data source.
- VIX closes at 16:15 ET and the ETFs at 16:00, so VIX on day $t$ contains 15 minutes of
  information that belongs to day $t+1$. The effect is judged small; a robustness check with
  VIX lagged one day is planned.
- The validation period is five years and contains few crises; the 2020 test period will be a
  very different regime.

## How this project was built

I designed the study and made every methodological decision; each one is logged with its
reason in [`docs/DECISIONS.md`](docs/DECISIONS.md). The code was written with Claude Code (an AI
coding assistant) and reviewed line by line by me in a pull request before merging.

## License

[MIT](LICENSE) © 2026 Alexander Söderqvist
