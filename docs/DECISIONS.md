# Decision log

Every change to the locked plan (`docs/PROJECT_PLAN.md`, v1.1) is recorded here, newest first.
Format: date · decision · reason · plan section affected.

| Date | Decision | Reason | Section |
| --- | --- | --- | --- |
| 2026-12-25 | New entry point `scripts/preprocess_data.py` (quality + calendar reports, `daily.parquet`); a SPY trading day missing in another ticker stops the pipeline instead of being joined away | `build_features.py` belongs to phase 2; a silent inner join would turn SPY returns into two-day returns | §2.2, §11 |
| 2026-12-19 | Quality checks also flag missing values (NaN) in Open/High/Low/Close; threshold 0.25 for \|log return\| stored in config (`quality.max_abs_return`) | Comparisons with NaN are always False, so a missing price would pass every other check and break two returns | §2.2 |
| 2026-12-16 | Trading calendar: SPY's own dates are the reference; every other ticker's missing/extra dates are reported and resolved explicitly | No new dependency; returns must never silently span two days after the inner join | §2.2 |
| 2026-12-16 | The EDA notebook is committed with its outputs (figures visible on GitHub) | EDA is part of the documentation; figures must be readable without running the notebook | §5, §11 |
| 2026-12-16 | Raw data stored as one CSV per ticker | Human-readable; SHA-256 does not depend on the Parquet/pyarrow version. Processed data stays Parquet | §2.2 |
| 2026-12-16 | Dependency lock: `requirements-lock.txt` from `pip freeze --exclude-editable`; `pyproject.toml` keeps the version floors | Matches §11, no new tool. No hash pinning; acceptable for a research repo | §11 |
| 2026-12-16 | Workflow: one branch + PR per module; CI must be green; the owner reviews and merges | Review history and CI gating; small, reviewable steps | §12 |
| 2026-11-28 | Final test period starts 2020-01-01 and includes COVID | Tests models on a crisis they have never seen; COVID impact handled by with/without robustness check | §4 |
| 2026-11-28 | Plan v1.1 locked (13 changes from v1.0, see plan changelog) | Removes ambiguities that would block implementation | all |
