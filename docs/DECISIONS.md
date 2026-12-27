# Decision log

Every change to the locked plan (`docs/PROJECT_PLAN.md`, v1.1) is recorded here, newest first.
Format: date · decision · reason · plan section affected.

| Date | Decision | Reason | Section |
| --- | --- | --- | --- |
| 2026-12-27 | Walk-forward engine computes RV itself after cutting the data at the period end, so validation forecast days end 2019-12-23 (outcomes never use a 2020 return); the test period is locked unless `run_walk_forward(..., allow_test_period=True)` (phase 6 only) | Rule 4 enforced technically, consistent with the EDA; a caller-computed RV would carry January 2020 returns into late-2019 outcomes | §4, §4.1, §9.6 |
| 2026-12-27 | Model interface: `predict(history)` receives all rows up to and including the forecast day t and nothing after; `history` never contains the target column `rv` (past outcomes only via `fit(train)`, which is purged) | Look-ahead becomes impossible by construction; RV[s] for s > t-5 contains returns after t | §4.1, §11 |
| 2026-12-25 | `features/targets.py` (RV and annualized vol) and test 10.1 moved from phase 2 to phase 1; EDA uses 22-day windows (not 21) for rolling vol and SPY–TLT correlation | The EDA needs the target (RV distribution, leverage, VIX vs RV); one definition from the start. 22 days matches §6.4 and HAR | §5, §6.4, §12 |
| 2026-12-25 | Data review (download 2026-12-19): all 53 `large_return` flags (all VIX) are kept unchanged; the check stays active for VIX. Future VIX flags are judged with the same test | All 53 moves have the opposite sign of SPY's return that day (chance ≈ 0.5^53); median \|SPY return\| 3.0 % vs 0.49 % on all days; the largest match known events (2011-08-08, 2016-06-24, 2018-02-05, 2020-02-24, 2024-08-05, 2025-04). 0.25 is an ETF price threshold, not meaningful for a volatility index. ETFs: no findings | §2.2 |
| 2026-12-25 | Data review: the 3 extra VIX dates (2026-05-25, 2026-09-07, 2026-11-26: Memorial Day, Labor Day, Thanksgiving) are dropped, as the SPY-calendar rule does automatically | NYSE closed, no SPY row; Δ ln VIX (phase 2) is then computed across the holiday, consistent with SPY returns, without leakage | §2.2 |
| 2026-12-25 | New entry point `scripts/preprocess_data.py` (quality + calendar reports, `daily.parquet`); a SPY trading day missing in another ticker stops the pipeline instead of being joined away | `build_features.py` belongs to phase 2; a silent inner join would turn SPY returns into two-day returns | §2.2, §11 |
| 2026-12-19 | Quality checks also flag missing values (NaN) in Open/High/Low/Close; threshold 0.25 for \|log return\| stored in config (`quality.max_abs_return`) | Comparisons with NaN are always False, so a missing price would pass every other check and break two returns | §2.2 |
| 2026-12-16 | Trading calendar: SPY's own dates are the reference; every other ticker's missing/extra dates are reported and resolved explicitly | No new dependency; returns must never silently span two days after the inner join | §2.2 |
| 2026-12-16 | The EDA notebook is committed with its outputs (figures visible on GitHub) | EDA is part of the documentation; figures must be readable without running the notebook | §5, §11 |
| 2026-12-16 | Raw data stored as one CSV per ticker | Human-readable; SHA-256 does not depend on the Parquet/pyarrow version. Processed data stays Parquet | §2.2 |
| 2026-12-16 | Dependency lock: `requirements-lock.txt` from `pip freeze --exclude-editable`; `pyproject.toml` keeps the version floors | Matches §11, no new tool. No hash pinning; acceptable for a research repo | §11 |
| 2026-12-16 | Workflow: one branch + PR per module; CI must be green; the owner reviews and merges | Review history and CI gating; small, reviewable steps | §12 |
| 2026-11-28 | Final test period starts 2020-01-01 and includes COVID | Tests models on a crisis they have never seen; COVID impact handled by with/without robustness check | §4 |
| 2026-11-28 | Plan v1.1 locked (13 changes from v1.0, see plan changelog) | Removes ambiguities that would block implementation | all |
