"""Backward-looking realized variance: the HAR building blocks.

Role in the project
-------------------
The HAR idea (Corsi 2009) is that volatility is driven by traders who look at
different horizons: a day, a week, a month. The model therefore uses the
recent variance measured over three windows as its inputs. This file computes
those inputs from daily returns; the log-HAR model (phase 3, models/har.py)
takes their logarithm and fits the regression.

The same numbers also serve other models:
- window 22 gives the historical-volatility benchmark B1 (5 * rv_22d),
- window 1 is the noisy daily component r[t]**2 of log-HAR.

The formula
-----------
For a window of w days, the mean squared return over the LAST w days:

    RV_w[t] = (r[t-w+1]**2 + ... + r[t-1]**2 + r[t]**2) / w

It includes today's return r[t] (known at the close of day t) and nothing after
it, so it is causal (CLAUDE.md rule 1) and passes the truncation test.

Why a MEAN and not a sum: all windows are then on the same scale, "variance per
day". On the log scale used by HAR the scale would not matter anyway (a constant
factor only shifts the intercept), but the mean makes B1 a one-liner and makes
the three components directly comparable.

Not done here, on purpose
-------------------------
No logarithm and no epsilon. ln(r[t]**2 + eps) needs eps = 0.01 * median(r**2)
estimated on the TRAINING window (CLAUDE.md rule 5), so it is added inside the
model at each refit. Building it in here would use the median of the whole
series, which is a leak.
"""

import pandas as pd


def rolling_realized_variance(r: pd.Series, window: int) -> pd.Series:
    """Mean squared return over the last `window` days, including day t.

        RV_w[t] = (1 / w) * sum_{i=0..w-1} r[t-i]**2

    Parameters
    ----------
    r : pd.Series
        Daily log returns indexed by trading day.
    window : int
        w, the number of days (1 = day, 5 = week, 22 = month in this project).

    Returns
    -------
    pd.Series
        RV_w[t] on the same index as `r`. With window=1 this is simply r[t]**2.
        The first w-1 rows are NaN (the window is not full yet), and any window
        containing a NaN return (e.g. the first row) is NaN as well.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    squared = r**2
    # .rolling(w).mean() at row t averages rows t-w+1 .. t: a TRAILING window.
    # (pandas' default center=False is what makes it backward-looking.)
    return squared.rolling(window).mean()
