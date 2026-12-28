# CLAUDE.md — Project memory for Claude Code

Read this file at the start of every session. The full plan is in `docs/PROJECT_PLAN.md`
(Swedish). Design decisions are logged in `docs/DECISIONS.md`.

## What this project is

A research-style study of whether signal processing (EWMA, Kalman filter, FFT) and machine
learning (Ridge, XGBoost) improve forecasts of **5-day future realized variance of SPY**
compared with established benchmarks (historical vol, EWMA, GARCH(1,1), log-HAR, VIX).
The goal is a correct, reproducible, honestly reported study — not a model that "wins".

## How to work with me (the owner)

I am an EE student at KTH building this to learn. Act as a **technical mentor and critical
reviewer**, not a code generator.

- Before writing non-trivial code, explain the math, the assumptions and how we will test it.
  Wait for my go-ahead on design choices that are not already fixed in the plan.
- Work **one phase and one module at a time**. Do not implement anything from a later phase.
- Prefer small, readable functions over clever abstractions. I must be able to explain every line.
- Push back when something in the plan or my request is statistically wrong or unnecessary.
- Never add a dependency, feature group, model or configuration that is not in the plan without
  asking me first. Accepted changes go into `docs/DECISIONS.md`.
- **Claude writes the code; I review every line in the PR.** Keep it as simple as possible.
  Comments must say clearly what happens and, where relevant, the math behind it.
- Workflow per module: explain → my "go" → branch `phaseN/<module>` → code + tests in the same
  commit → ruff + pytest locally → push → PR. CI must be green. **I merge; Claude never merges.**
- Speak Swedish to me in chat if I write in Swedish; all code, comments, docstrings, commit
  messages and the README are in **English**.

## Current status

- Phase: **4 — ML** (not started). Phase 3 gate passed 2026-12-28 (tag `phase-3-done`);
  phase 2 gate passed 2026-12-27 (`phase-2-done`); phase 1 gate 2026-12-25 (`phase-1-done`).
- Framework to build on (do not re-implement): `features/targets.py` (`realized_variance`,
  `log_target`, `annualized_vol`); `models/base.py` (`ForecastModel`, `TARGET_COLUMN`);
  `evaluation/walk_forward.py` (`run_walk_forward`, `inner_validation_split`; test period only
  with `allow_test_period=True`); `evaluation/metrics.py` (`qlike_loss`, `squared_error`,
  `evaluate`, `mincer_zarnowitz`, `metrics_table`). New features go into the `FEATURES`
  registry in `tests/test_truncation.py`.
- Phase 3 modules to build on: `features/realized.py` (`rolling_realized_variance`),
  `features/ewma.py` (`ewma_variance`), `features/market.py` (`vix_variance`),
  `features/build.py` (`build_feature_table`: spy_ret, rv_1d, rv_5d, rv_22d, ewma_var, vix_var);
  `models/benchmarks.py` (B0, B1, B2, B4), `models/garch.py` (B3), `models/har.py`
  (`LogLinearRegression` with the inner-validation bias correction, reusable for Ridge/XGBoost;
  B5, B6, B7, `LevelHAR`); `models/registry.py` (`benchmark_suite`);
  `scripts/run_experiments.py` (validation run → `results/`).
- Validation results (bar for phase 4–5): best QLIKE B7 HAR+VIX 0.430
  (`results/metrics/validation_benchmarks.csv`, `notebooks/02_benchmarks.ipynb`).
- Open questions carried forward: (1) VIX 16:15 vs ETF 16:00 close: robustness check with VIX
  lagged one day, name it in the preregistration; (2) 2017 as a regime (§9.4); (3) noisy daily
  HAR component (Kalman, phase 5); (4) significance only via Diebold–Mariano (phase 6).
- Phase 3 decisions (2026-12-28, see `docs/DECISIONS.md`): bias correction and test 10.7 moved
  into phase 3 (lognormal variant only); EWMA starts at row 63; GARCH estimated with `arch`,
  own filter and 5-step formula.
- Data pipeline: `scripts/download_data.py` (frozen raw data, `--force` to replace) →
  `scripts/preprocess_data.py` → `data/processed/daily.parquet` →
  `scripts/build_features.py` → `data/processed/features.parquet`.
- Update this line when a phase gate in `docs/PROJECT_PLAN.md` §12 is passed, and add that
  phase's section to `docs/PROGRESS_REPORT.md` (plain-language report for outside readers).

## Non-negotiable methodology rules

1. **Information set.** A feature at row `t` may only use data up to and including the close of
   day `t`. Target: `RV[t] = sum(r[t+1..t+5]**2)`.
2. **Truncation test.** Every feature function must pass: value at `t` computed on `data[:t+1]`
   equals value at `t` computed on the full series. Add the feature to the truncation test in
   the same commit as the feature.
3. **Purge.** When (re)training at origin `t`, a training row `s` is allowed only if `s + 5 <= t`.
4. **Time split.** Development 2010–2019 (initial train to 2014-12-31, validation 2015–2019).
   Final test 2020-01-01 onwards. **Do not compute or look at test-period metrics** until
   `PREREGISTRATION.md` is committed and tagged `v1.1-prereg`. EDA uses 2010–2019 only.
5. **Fitting only on training data**: scaling, epsilon, Kalman `q`, bias correction `s²`,
   hyperparameters, regime thresholds.
6. **Kalman**: use the filtered state `h[t|t]` only, never smoothed states.
7. **Log-scale models** (HAR, Ridge, XGBoost) train on `ln RV` and are back-transformed with a
   bias correction estimated on out-of-sample (inner validation) residuals.
8. **Primary losses**: QLIKE and MSE on the variance scale. MAE/RMSE on vol scale are secondary.
9. No forward-filling of prices. Validate trading dates, then inner-join.

## Repository layout

```
configs/default.yaml        all dates, tickers, windows, hyperparameters, seeds
data/raw, data/processed    git-ignored; recreated by scripts/download_data.py
docs/                       PROJECT_PLAN.md, DECISIONS.md
notebooks/                  analysis and figures only; they READ saved results
scripts/                    entry points: download_data, build_features, run_experiments
src/volforecast/            the package: data/, features/, models/, evaluation/, utils/
tests/                      pytest; one test file per module
results/                    forecasts (Parquet), metrics, figures
```

Computation lives in `src/` and is driven by `scripts/` + `configs/`. Notebooks never contain
logic that results depend on.

## Commands

```bash
pip install -e ".[dev]"      # install package + dev tools (inside the project venv)
pytest                       # run all tests
ruff check . && ruff format . # lint and format
```

## Code conventions

- Python 3.11+, type hints on public functions, NumPy-style docstrings with the formula.
- pandas objects indexed by a `DatetimeIndex` of trading days; no timezone.
- Functions are pure where possible: data in, data out, no hidden global state.
- Random seeds come from the config.
- Every model implements the interface in `models/base.py`: `fit(train)` and
  `predict(origin) -> variance forecast`.

## Commit discipline

Small commits with clear messages. Tests and lint must pass before committing.
Never commit anything under `data/`.
