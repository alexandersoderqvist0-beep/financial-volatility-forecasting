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
