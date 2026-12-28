# Progress report

A plain-language account of the project, written for readers outside the project. One section is
added each time a phase gate in `docs/PROJECT_PLAN.md` §12 is passed. Technical details are in
the code, the tests, `docs/DECISIONS.md` and the notebooks.

## Background and aim

The project investigates whether methods from signal processing and machine learning can
forecast stock-market **volatility** (how strongly prices fluctuate) better than established
financial models. The forecast target is next week's volatility of SPY, an exchange-traded fund
that tracks the US stock index S&P 500. The goal is a correct, reproducible and honestly
reported study, not a model that "wins".

## Key terms

- **Log return** $r_t = \ln(P_t / P_{t-1})$: the daily relative change in the price $P$,
  expressed with a logarithm. Log returns over several days can simply be added up.
- **Realized variance (RV)**: the sum of squared returns over the next five trading days,
  $RV_t = r_{t+1}^2 + \dots + r_{t+5}^2$. It measures how much the price actually moved during
  the week and is the project's forecast target.
- **Volatility**: the square root of the variance, usually quoted in percent per year.
- **VIX**: an index of the market's *expected* volatility over the next 30 days, computed from
  option prices (often called the "fear index").
- **EDA (exploratory data analysis)**: a systematic review of the data with statistics and
  charts before any model is built.
- **Leakage (look-ahead bias)**: when a model unintentionally gets access to information from
  the future. It produces unrealistically good results and is the most common methodological
  error in financial forecasting.
- **Development and test period**: 2010–2019 is used for all development work; 2020 onwards
  is kept untouched for one single final evaluation.
- **CI (continuous integration)**: all tests run automatically on GitHub on every code change.
- **Loss function**: a rule that turns a forecast and the actual outcome into a number measuring
  how wrong the forecast was; lower is better.
- **QLIKE**: the project's main loss function for variance forecasts,
  $L = y/\hat y - \ln(y/\hat y) - 1$ with outcome $y$ and forecast $\hat y$. It is zero for a
  perfect forecast, judges relative rather than absolute errors, and penalizes under-forecasting
  risk more than over-forecasting it.
- **Walk-forward evaluation**: testing a model the way it would have been used in real time:
  standing on each past day, training only on data available then, forecasting, and comparing
  with what happened next.
- **Purge**: removing the most recent training rows whose outcomes were not yet known at the
  forecast date (a 5-day outcome is only known five days later).
- **Burn-in**: the first 63 trading days, used only to start up rolling calculations and filters,
  never for training.
- **Truncation test**: an automated check that a feature computed on data cut off at day $t$ has
  the same value at $t$ as when computed on the full series; any difference reveals use of
  future data.
- **Inner validation**: the last year of each training window, held out to tune and calibrate a
  model on data it was not fitted on.
- **Benchmark**: an established, simpler model that a new method must beat to be worth its
  complexity.
- **GARCH(1,1)**: the standard econometric volatility model; tomorrow's variance is a weighted
  mix of a long-run level, today's squared return and today's variance, so it reverts to the
  long-run level after a shock.
- **HAR (heterogeneous autoregressive) model**: a regression of future variance on past variance
  measured over a day, a week and a month, reflecting traders with different horizons.
- **Variance risk premium**: the amount by which VIX (the market's expected volatility) is on
  average above the volatility that later occurs; investors pay it for protection.
- **Bias correction**: a model fitted on the logarithm of variance forecasts too low when
  transformed back with the exponential; multiplying by $\exp(s^2/2)$, with $s^2$ the spread of
  the out-of-sample errors, corrects this.
- **Mincer–Zarnowitz regression**: a regression of outcomes on forecasts; a well-calibrated
  forecast has slope 1. A slope below 1 means the forecasts swing more than the outcomes.
- **Regime**: a period with a distinct market character, for example the record-calm year 2017
  or the turbulent 2018.

## How the work is done

Every module follows the same cycle: an explanation of method and mathematics, approval,
implementation with automated tests, and review through a pull request on GitHub before the
code enters the main branch. All tests run automatically on a clean Linux machine, and exact
software versions are pinned so results can be reproduced. Every design decision is logged
with its reason in `docs/DECISIONS.md`.

---

## Phase 1 — Data and exploratory analysis (completed 2026-12-25)

Phase 1 had two aims: to build a correct, reviewed and reproducible data foundation, and to
check whether the data has the properties the project's model choices rely on.

### What was done

**Download.** Daily prices from 2010 onwards for SPY, four other funds (QQQ, IWM, TLT, GLD) and
VIX were fetched from Yahoo Finance. Prices are adjusted for dividends; otherwise every dividend
payment would look like a price drop and add fake volatility. Each file gets a digital
fingerprint (SHA-256), so any change in a later download becomes visible. The dataset is
"frozen" and can only be replaced deliberately, and the current trading day, which has no real
closing price yet, is never included.

**Quality control.** Automated checks look for impossible or suspicious values: a daily high
below the close, non-positive prices, duplicate dates, missing values and daily moves above
25 %. The checks never change the data; they only report. The funds had no findings. VIX had 53
large jumps; every one of them coincided with a strong opposite move in SPY on the same day and
with known market events, so all were judged genuine and kept. Three VIX values on US market
holidays were removed.

**Preprocessing.** All series were put on SPY's trading calendar. If a date is missing in any
series, the process stops rather than silently merging dates: such a merge would turn a two-day
return into a "one-day" return and roughly double its contribution to the forecast target. The
result is one table with 4,267 trading days.

**Exploratory analysis.** Nine analyses were carried out on the development period only
([`notebooks/01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb)). The
forecast target was computed in a way that prevents any information from 2020 from leaking in.

### Findings

The data shows the properties that financial research describes for volatility:

1. **Direction is unpredictable, size is predictable.** Today's return says almost nothing
   about tomorrow's, but large moves are followed by large moves for several weeks (*volatility
   clustering*). This is the premise of the whole study.
2. **Fat tails.** Extreme days are about a hundred times more common than a normal distribution
   predicts. The models are therefore trained on the logarithm of RV, which turned out to be
   almost normally distributed.
3. **Information on several time scales.** Both last week's and last month's volatility
   predict next week. This supports the HAR model, which combines day, week and month.
4. **Asymmetry.** Price falls are followed by higher volatility than equally large rises (the
   *leverage effect*).
5. **VIX overestimates.** VIX was above the volatility that actually followed on 85 % of days.
   This is the *variance risk premium*: option sellers charge for bearing risk. VIX must
   therefore be calibrated before it is used as a forecast.
6. **The Kalman filter's assumptions hold only approximately**, which motivates the planned
   sensitivity analyses.

No finding required a change to the project plan. The analysis did, however, set realistic
expectations, for example that two of the funds largely repeat SPY's information.

### Conclusion

Phase 1 delivered a verified data foundation in which every trading day is real, every extreme
value is explained and every decision is documented. The model choices are supported by the
data. The test period has not been used for any modelling decision and remains an honest final
test. The repository has 36 automated tests, all passing. The phase gate is marked in git with
the tag `phase-1-done`.

**Next: Phase 2 — Framework.** The evaluation framework: the forecast loss functions, the
walk-forward scheme in which models are retrained over time without access to future data, and
the truncation test that automatically detects leakage.

---

## Phase 2 — Evaluation framework (completed 2026-12-27)

Phase 2 built no forecasting model and produced no results. It built the rules and tools that
every model in the study is trained and judged with. This is what makes a forecasting study
trustworthy: the most common error in financial forecasting is not a weak model but a flawed
evaluation, in which the model quietly sees the future or is scored with a measure that rewards
the wrong thing.

### What was built

**Loss functions** (`src/volforecast/evaluation/metrics.py`). The true variance can never be
observed; only the noisy realized variance RV is available. Many common error measures then rank
models incorrectly (Patton 2011). The project therefore uses two measures that are proven to
rank correctly with a noisy outcome: QLIKE, which judges relative errors and penalizes
under-estimating risk more than over-estimating it, and the mean squared error (MSE), which is
dominated by turbulent periods. Errors in annualized volatility (RMSE, MAE) are reported only
for readability. The functions return the loss for every day, because the statistical tests in
phase 6 compare two models day by day.

**Truncation test** (`tests/test_truncation.py`). An automated check that no feature uses future
data: each feature is computed on data cut off at day $t$ and compared with its value at $t$ on
the full series. The test checks itself: a feature known to be clean must pass, and three
features known to leak (the forward-looking target, a centred moving window, and a
standardization with full-sample statistics) must be caught. All are.

**Model interface** (`src/volforecast/models/base.py`). A common contract for all models, from
the naive constant to XGBoost: `fit` estimates the parameters on training data, `predict` makes
one forecast. When forecasting day $t$, a model receives all data up to and including day $t$ and
nothing after it, and never the outcome column, so it physically cannot use the future.

**Walk-forward engine** (`src/volforecast/evaluation/walk_forward.py`). The engine replays the
past day by day: on each day of the evaluation period it asks the model for a forecast, using
only the information available then. Models are retrained every 21 trading days on a growing
window of past data, from which the most recent rows whose outcomes were still unknown are
removed (the purge). The final test period (2020 onwards) is locked: the engine refuses to touch
it unless explicitly told to, which will happen only once, after the hypotheses and models have
been preregistered. Even the outcomes of the last validation forecasts are kept inside 2019, so
validation ends on 2019-12-23.

### How it was verified

The engine was tested with a "spy" model that records exactly what it is shown. The tests
confirm the purge, the start-up period, the retraining schedule, and that a model never sees a
date after 2019. The strongest test replaces all data after 2019 with absurd values: the
validation results stay identical, proving that nothing from the test period leaks in. Finally,
three typical leakage bugs were deliberately inserted into the engine one at a time; the tests
caught each of them. The repository now has 70 automated tests, all passing.

### Conclusion

Every model in the coming phases will be trained and judged in exactly the same way, under the
same information constraints and with measures suited to a noisy outcome. If one model later
beats another, it will be because of the model and not because of an unfair advantage in the
evaluation. The phase gate is marked in git with the tag `phase-2-done`.

**Next: Phase 3 — Benchmarks.** The first real models and results: a naive constant, historical
volatility, EWMA, GARCH(1,1), raw and calibrated VIX, log-HAR and HAR with VIX, all run through
the walk-forward engine on the validation period 2015–2019.

---

## Phase 3 — Benchmarks (completed 2026-12-28)

Phase 3 built the established forecasting models that every new method in the study is compared
with, and produced the study's first results. They are results on the validation period
2015–2019 only; the final test period (2020 onwards) remains untouched.

### What was built

**Inputs** (`src/volforecast/features/`). The average squared daily return over the last day,
week (5 days) and month (22 days); an EWMA variance, in which recent days weigh more and the
weight halves about every 11 days; and VIX converted to a 5-day variance. Each passed the
truncation test, so none uses future data.

**Eight benchmark models** (`src/volforecast/models/`):

| Code | Model | Idea |
|---|---|---|
| B0 | Naive constant | The average of the past; no forecasting skill by design |
| B1 | Historical volatility | The last month's average |
| B2 | EWMA | A weighted average favouring recent days |
| B3 | GARCH(1,1) | Reacts to shocks, then reverts to a long-run level |
| B4 | Raw VIX | The market's own forecast from option prices |
| B5 | Calibrated VIX | VIX rescaled by regression to remove its systematic premium |
| B6 | log-HAR | Regression on day, week and month volatility |
| B7 | HAR+VIX | log-HAR plus VIX |

plus a secondary variant, HAR on the variance itself (level HAR). The three regression models
work on the logarithm of variance and use a bias correction estimated on held-out data, so
that their forecasts are right on average.

### How it was verified

Each model was checked against hand calculations and, where possible, against an independent
implementation: our GARCH filter and five-day forecast match the `arch` package to eight
digits, and the bias correction gives the right average on simulated data. Typical mistakes (a
forecast shifted by one day, a missing rescaling, a missing correction, errors estimated on the
training data itself) were deliberately inserted one at a time and caught by the tests. Before
looking at the results, expectations were written down; the two that were not met were
investigated rather than adjusted. Finally, forecasts and outcomes were recomputed by hand from
the raw closing prices on four dates and matched exactly. The repository has 160 automated
tests.

### Results on the validation period

| Model | QLIKE (lower is better) | Mean forecast / mean outcome |
|---|---|---|
| B7 HAR+VIX | **0.430** | 0.93 |
| B5 VIX calibrated | 0.438 | 0.92 |
| B4 VIX raw | 0.547 | 1.37 |
| B3 GARCH(1,1) | 0.558 | 1.08 |
| Level HAR | 0.570 | 1.12 |
| B6 log-HAR | 0.594 | 1.21 |
| B2 EWMA | 0.666 | 1.01 |
| B0 naive constant | 0.770 | 1.30 |
| B1 historical volatility | 0.783 | 1.01 |

The main findings:

- **VIX carries information.** The two models using VIX lead on both loss functions. Adding VIX
  to log-HAR lowers QLIKE from 0.594 to 0.430, and the gain is spread over the whole period
  rather than coming from one episode. This is a first, descriptive indication for hypothesis
  H2; it is tested formally in phase 6.
- **Raw VIX has the right shape but the wrong level.** It moves with realized volatility but is
  37 % too high on average, the variance risk premium. A simple calibration removes it.
- **log-HAR is weaker than expected.** Its daily component, a single squared return, is so noisy
  that the regression almost ignores it, and its forecasts swing more than the outcomes.
- **The regime matters.** Every model that reverts to a long-run level over-forecast the
  record-calm year 2017 by a factor of two or more; the models without a long-run level did
  not. Two models (historical volatility on QLIKE, and log-HAR) ranked lower than expected;
  both were traced to such regime effects and to the asymmetry of QLIKE, not to errors.

The results, with figures, are in `notebooks/02_benchmarks.ipynb`; the repository README now
presents the project and these results.

### Conclusion

The benchmarks are in place, verified and documented, and the repository can be shown. The bar
for the machine-learning and signal-processing models is set: they must beat HAR+VIX, a model
that already uses the market's own forecast, not only log-HAR. Four questions are carried
forward: the 15-minute timing difference between VIX and the ETF closes (to be checked with VIX
lagged one day), 2017 as a separate regime, the noisy daily HAR component (which the Kalman
filter of phase 5 targets), and the statistical significance of all differences (phase 6). The
phase gate is marked in git with the tag `phase-3-done`.

**Next: Phase 4 — Machine learning.** Ridge regression and gradient-boosted trees (XGBoost) on
a wider set of inputs, with hyperparameters tuned on the development period and then frozen.
