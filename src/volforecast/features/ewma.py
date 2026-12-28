"""EWMA variance: an exponentially weighted moving average of squared returns.

Role in the project
-------------------
EWMA (RiskMetrics, 1996) is the first signal-processing method of the study and
is used twice:
- as benchmark B2: the 5-day forecast is 5 * sigma2[t], with no fitted parameter,
- as a feature: ln sigma2[t] is in the Base group for Ridge and XGBoost (phase 4).

The recursion (plan section 6.1)
--------------------------------
    sigma2[t] = lam * sigma2[t-1] + (1 - lam) * r[t]**2,        lam = 0.94

In signal-processing terms this is a first-order low-pass (IIR) filter applied
to the signal r**2. Unrolling the recursion back to the start row t0 shows that
it is a weighted average of all past squared returns, with weights that decay
geometrically:

    sigma2[t] = (1 - lam) * sum_{k=0}^{t-t0-1} lam**k * r[t-k]**2  +  lam**(t-t0) * sigma2[t0]

Yesterday's r**2 gets weight 0.06; a weight halves about every 11 days
(ln 0.5 / ln 0.94 = 11.2). Compared with a flat 22-day window (benchmark B1),
EWMA reacts faster to shocks and has no jump when a large day leaves the window.

Timing: sigma2[t] contains r[t], known at the close of day t, so it is the
forecast for day t+1 made at t (causal).

Why the 5-day forecast is 5 * sigma2[t]: EWMA is an IGARCH(1,1) without a
constant, so E_t[sigma2[t+k]] = sigma2[t] for every k (the variance is a
martingale and does not revert to a mean). All five days get the same forecast.

Start (docs/DECISIONS.md, 2026-12-28)
-------------------------------------
With positions counted from 0 and start = 63 (the burn-in length):
- rows 0..62:  NaN,
- row 63:      sigma2[63] = (r[1]**2 + ... + r[63]**2) / 63, the mean squared
               return over the burn-in (row 0 has no return). Like RV, EWMA and
               GARCH, this assumes a zero mean return, so the mean is not
               subtracted (the difference is about 1e-7 against r**2 ~ 1e-4),
- rows 64.. :  the recursion.
Every value thus depends only on data up to its own row. Starting at row 0
with the burn-in variance would instead make the early values depend on later
data, which the truncation test would rightly catch. Row 63 is the first row
the walk-forward engine trains on, so no usable row is lost.
"""

import numpy as np
import pandas as pd


def ewma_variance(r: pd.Series, lam: float, start: int) -> pd.Series:
    """EWMA variance with a start value at row `start`.

        sigma2[start] = mean(r[1..start]**2)
        sigma2[t]     = lam * sigma2[t-1] + (1 - lam) * r[t]**2      for t > start

    Parameters
    ----------
    r : pd.Series
        Daily log returns indexed by trading day. Row 0 may be NaN (no previous
        price); no other row may be NaN.
    lam : float
        Decay factor lambda, strictly between 0 and 1 (0.94 in this project).
    start : int
        Row position of the first value (63 = the burn-in length).

    Returns
    -------
    pd.Series
        sigma2[t] on the same index; NaN before `start`, and NaN everywhere if
        the series has no row `start` yet (too short to initialize).

    Raises
    ------
    ValueError
        If lam is not in (0, 1), start < 1, or a return after row 0 is NaN
        (a NaN would otherwise silently spread through all later values).
    """
    if not 0 < lam < 1:
        raise ValueError(f"lam must be strictly between 0 and 1, got {lam}")
    if start < 1:
        raise ValueError(f"start must be at least 1, got {start}")
    if r.iloc[1:].isna().any():
        raise ValueError("returns contain NaN after the first row")

    squared = (r**2).to_numpy()  # plain numpy array: fast and simple to index
    sigma2 = np.full(len(squared), np.nan)  # NaN until the start row

    if len(squared) > start:
        # Start value: mean of r[1]^2 .. r[start]^2 (the slice 1 : start+1 stops
        # BEFORE index start+1, so it includes row `start` and nothing later).
        sigma2[start] = squared[1 : start + 1].mean()
        # The recursion, one row at a time: today's value = lam * yesterday's
        # value + (1 - lam) * today's squared return.
        for t in range(start + 1, len(squared)):
            sigma2[t] = lam * sigma2[t - 1] + (1 - lam) * squared[t]

    return pd.Series(sigma2, index=r.index)
