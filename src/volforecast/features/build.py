"""Assemble the feature table that all models read.

Role in the project
-------------------
The data pipeline so far ends with data/processed/daily.parquet (prices and
returns). This module turns it into the FEATURE table: one row per trading day,
one column per model input. scripts/build_features.py calls it and saves the
result as data/processed/features.parquet; the walk-forward engine
(evaluation/walk_forward.py) then adds the target and runs the models.

Columns (phase 3: only what the benchmarks B0-B7 need)
------------------------------------------------------
    spy_ret   r[t], SPY daily log return            (GARCH, EWMA)
    rv_1d     r[t]**2                               (log-HAR, daily part)
    rv_5d     mean of r**2 over the last 5 days     (log-HAR, weekly part)
    rv_22d    mean of r**2 over the last 22 days    (log-HAR, monthly part; B1)
    ewma_var  EWMA variance, lambda = 0.94          (B2 = 5 * ewma_var; phase 4 feature)
    vix_var   (VIX[t]/100)**2 * 5/252               (B4, B5, B7)

The rv windows come from features.har_windows in the config. Each column is
computed by a small causal function (features/realized.py, features/ewma.py,
features/market.py) that is registered in the truncation test.

Why the table covers ALL dates, also 2020 onwards
-------------------------------------------------
Every feature uses only data up to its own day (proved by the truncation test),
so computing it on the full series gives exactly the same values as computing
it on data cut at 2019. The walk-forward engine cuts the table at the end of
the evaluation period itself and locks the test period. Building the table once
means phase 6 can use the same file. Nothing here computes or prints any metric.

The target RV is deliberately NOT a column: it looks into the future, and the
engine computes it itself after cutting the data.
"""

import pandas as pd

from volforecast.features.ewma import ewma_variance
from volforecast.features.market import vix_variance
from volforecast.features.realized import rolling_realized_variance


def build_feature_table(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build the feature table from the processed daily table.

    Parameters
    ----------
    daily : pd.DataFrame
        The processed table (daily.parquet): needs the columns SPY_ret and
        VIX_Close, indexed by trading day.
    cfg : dict
        The loaded config (uses features.har_windows, features.ewma_lambda,
        split.burn_in_days, target.horizon and target.annualization).

    Returns
    -------
    pd.DataFrame
        Same index as `daily`; columns spy_ret, rv_<w>d for every HAR window w,
        ewma_var and vix_var. Early rows are NaN where a window is not yet full; they lie
        inside the 63-day burn-in and are never used for training.
    """
    returns = daily["SPY_ret"]
    # An empty DataFrame with the same dates; columns are filled in below.
    features = pd.DataFrame(index=daily.index)
    features["spy_ret"] = returns

    # One column per HAR window, named after its length: rv_1d, rv_5d, rv_22d.
    for window in cfg["features"]["har_windows"]:
        features[f"rv_{window}d"] = rolling_realized_variance(returns, window)

    # EWMA starts at the first row after the burn-in (row 63); NaN before it.
    features["ewma_var"] = ewma_variance(
        returns,
        lam=cfg["features"]["ewma_lambda"],
        start=cfg["split"]["burn_in_days"],
    )

    features["vix_var"] = vix_variance(
        daily["VIX_Close"],
        horizon=cfg["target"]["horizon"],
        annualization=cfg["target"]["annualization"],
    )
    return features
