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
