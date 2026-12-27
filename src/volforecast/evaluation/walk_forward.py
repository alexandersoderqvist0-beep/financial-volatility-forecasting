"""Walk-forward evaluation: simulate real-time forecasting without look-ahead.

Role in the project
-------------------
The engine pretends to stand at the close of every trading day t in the
evaluation period and asks the model: "what will the variance of the next five
days be?" The model gets only what was known that day, is retrained at regular
intervals, and every forecast is stored next to what actually happened. All 15
configurations of the study run through this same engine, so this is where
the fairness requirements of plan section 8.3 are enforced.

    for each forecast day t in the evaluation period:
        if t is a retraining date:  model.fit(rows s with s + 5 <= t, after the burn-in)
        forecast = model.predict(all rows <= t, without the target)
        store (t, forecast, actual RV[t])

The rules (plan section 4.1, CLAUDE.md rules 3 and 4)
-----------------------------------------------------
1. The engine computes the target itself, AFTER cutting the data at the end of
   the allowed period. If RV were computed on the full series first, the last
   rows of 2019 would contain returns from 2020. Cutting first makes their RV
   NaN automatically. (Cutting features after computing them is fine: the
   truncation test guarantees they are causal.)
2. Forecast days: every trading day from the period start that has a known
   outcome inside the allowed data. In validation mode the last one is
   2019-12-23, so not even the OUTCOMES of validation forecasts use a 2020 return.
3. Retraining: on the first forecast day, then every `refit_every` (21) forecast
   days. Between retrainings the parameters are fixed, but each forecast uses
   the data of its own day (e.g. GARCH and Kalman filters update daily).
4. Training window: rows burn_in <= s <= t - purge (expanding window).
   The first `burn_in` (63) rows are skipped: rolling features, EWMA and the
   Kalman filter are still starting up there. The purge rule is the same as
   "the outcome was known": RV[s] = r[s+1]^2 + ... + r[s+5]^2 is known at the
   close of day s + 5, so it is usable at t exactly when s + 5 <= t.
5. `history` = all rows up to and including t, WITHOUT the target column
   (for s > t - 5, RV[s] contains returns after t; see models/base.py).
6. Test-period lock: by default (allow_test_period=False) everything after
   split.validation_end is cut away before anything else happens. Evaluating
   the test period requires allow_test_period=True, used only in phase 6,
   after PREREGISTRATION.md is committed and tagged.
"""

import numpy as np
import pandas as pd

from volforecast.features.targets import realized_variance
from volforecast.models.base import TARGET_COLUMN, ForecastModel


def build_table(features: pd.DataFrame, returns: pd.Series, horizon: int, end) -> pd.DataFrame:
    """Cut features and returns at `end`, then add the target column.

    Order matters: cut FIRST, compute RV[t] = r[t+1]^2 + ... + r[t+h]^2 SECOND,
    so the last h rows before `end` get NaN instead of using returns after `end`.

    Parameters
    ----------
    features : pd.DataFrame
        Causal features, indexed by trading day.
    returns : pd.Series
        Daily log returns of SPY, same index as `features`.
    horizon : int
        h, the number of days in the target (5).
    end : str or None
        Last date to keep (inclusive); None keeps everything.
    """
    if not features.index.equals(returns.index):
        raise ValueError("features and returns must have exactly the same index")
    if TARGET_COLUMN in features.columns:
        raise ValueError(f"features must not contain the target column '{TARGET_COLUMN}'")

    table = features.loc[:end].copy()  # .loc[:None] keeps all rows
    table[TARGET_COLUMN] = realized_variance(returns.loc[:end], horizon)
    return table


def inner_validation_split(
    train: pd.DataFrame, size: int, purge: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a training window into an inner training part and an inner validation part.

    - inner validation: the last `size` rows (252 = about one trading year)
    - inner training:   the rows s with s + purge <= a, where a is the first
                        inner validation row (the same purge rule, one level down)

    Used in phase 4 (early stopping for XGBoost, and the bias correction s^2
    estimated on out-of-sample residuals).

    Returns
    -------
    (inner_train, inner_validation)
    """
    if len(train) < size + purge + 1:
        raise ValueError("training window too short for the inner validation split")
    a = len(train) - size  # position of the first inner validation row
    inner_validation = train.iloc[a:]
    # Last allowed inner training position is a - purge, so the slice ends at a - purge + 1.
    inner_train = train.iloc[: a - purge + 1]
    return inner_train, inner_validation


def run_walk_forward(
    model: ForecastModel,
    features: pd.DataFrame,
    returns: pd.Series,
    cfg: dict,
    allow_test_period: bool = False,
) -> pd.DataFrame:
    """Run one model through the walk-forward scheme and collect its forecasts.

    Parameters
    ----------
    model : ForecastModel
        Any model implementing fit(train) and predict(history).
    features : pd.DataFrame
        Causal features (truncation-tested), indexed by trading day, starting
        at the beginning of the data (the burn-in is counted from row 0).
    returns : pd.Series
        Daily log returns of SPY on the same index (used for the target).
    cfg : dict
        Configuration; uses split.*, walk_forward.* and target.horizon.
    allow_test_period : bool
        False (default): evaluate the validation period on data cut at
        split.validation_end. True: evaluate the test period. Phase 6 only.

    Returns
    -------
    pd.DataFrame
        Indexed by forecast day ("origin"), columns: forecast, actual,
        refit_date, model.
    """
    split, wf = cfg["split"], cfg["walk_forward"]
    burn_in, purge, refit_every = split["burn_in_days"], wf["purge"], wf["refit_every"]

    # ---- Choose the evaluation period (rule 6: test period is locked by default).
    if allow_test_period:
        start, end = split["test_start"], None
    else:
        start, end = split["validation_start"], split["validation_end"]

    # ---- Rule 1: cut first, then compute the target.
    table = build_table(features, returns, cfg["target"]["horizon"], end)
    inputs = table.drop(columns=TARGET_COLUMN)  # what predict() may see (rule 5)

    # ---- Rule 2: forecast days = rows from `start` on that have a known outcome.
    # np.flatnonzero turns a True/False array into the positions of the True values.
    is_origin = (table.index >= pd.Timestamp(start)) & table[TARGET_COLUMN].notna().to_numpy()
    origins = np.flatnonzero(is_origin)
    if len(origins) == 0:
        raise ValueError("no forecast days in the evaluation period")

    rows = []
    for i, t in enumerate(origins):
        # ---- Rule 3: retrain on the first forecast day and every `refit_every` days.
        if i % refit_every == 0:
            # Rule 4: positions burn_in .. t - purge (slice end is exclusive, hence + 1).
            train = table.iloc[burn_in : t - purge + 1]
            if train.empty:
                raise ValueError("no training rows: burn-in and purge leave nothing before t")
            model.fit(train)
            refit_date = table.index[t]

        # ---- Rule 5: history = rows 0..t, without the target.
        forecast = model.predict(inputs.iloc[: t + 1])

        # A variance forecast must be a finite number above zero; anything else
        # would silently corrupt the evaluation, so stop instead.
        if not (np.isfinite(forecast) and forecast > 0):
            raise ValueError(
                f"{model.name} returned an invalid forecast {forecast} at {table.index[t]}"
            )

        rows.append(
            {
                "origin": table.index[t],
                "forecast": float(forecast),
                "actual": table[TARGET_COLUMN].iloc[t],
                "refit_date": refit_date,
                "model": model.name,
            }
        )

    return pd.DataFrame(rows).set_index("origin")
