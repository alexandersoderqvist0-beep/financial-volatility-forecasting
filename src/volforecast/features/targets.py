"""The forecast target: 5-day future realized variance of SPY.

Role in the project
-------------------
Every model in the study forecasts the same quantity, defined ONCE here:

    RV[t] = r[t+1]**2 + r[t+2]**2 + ... + r[t+h]**2        (h = 5 trading days)

where r is the daily log return (see volforecast.data.preprocessing). The
forecast is made after the close of day t, so RV[t] only contains returns
from AFTER day t: it is exactly what is unknown at the forecast origin.

Unlike a feature, the target looks into the future BY DESIGN. That is why the
purge rule exists (a training row s is usable at origin t only if s + h <= t)
and why the last h rows of any period have no target.

Why a sum of squared returns measures variance
----------------------------------------------
If daily returns have mean ~0 (true to a very good approximation for daily
data), then E[r**2] = Var(r). Summing h squared returns therefore gives an
unbiased (on average correct) estimate of the variance over the next h days.
With only five terms it is a NOISY estimate: one large day dominates the sum.
That noise sets a ceiling on how good any forecast can look, and it is why the
evaluation uses loss functions (QLIKE, MSE) that rank models correctly even
when the target is noisy (Patton 2011).

(Moved from phase 2 to phase 1, because the EDA needs the target; see
docs/DECISIONS.md.)
"""

import numpy as np
import pandas as pd


def realized_variance(r: pd.Series, horizon: int) -> pd.Series:
    """Future realized variance  RV[t] = sum_{i=1..h} r[t+i]**2.

    Parameters
    ----------
    r : pd.Series
        Daily log returns indexed by trading day.
    horizon : int
        h, the number of future trading days (5 in this project).

    Returns
    -------
    pd.Series
        RV[t] on the same index as `r`. The last `horizon` rows are NaN,
        because their future returns are not in the data.
    """
    squared = r**2
    # Step 1: .rolling(h).sum() at row j gives the sum of the h squared returns
    #         ENDING at j:  squared[j-h+1] + ... + squared[j].
    # Step 2: .shift(-h) moves every value h rows UP. So row t receives the
    #         value from row j = t+h, i.e. squared[t+1] + ... + squared[t+h].
    #         That is exactly the sum of the NEXT h squared returns.
    # A window that contains a NaN gives NaN (no silent partial sums).
    return squared.rolling(horizon).sum().shift(-horizon)


def annualized_vol(rv: pd.Series, horizon: int, annualization: int = 252) -> pd.Series:
    """Convert h-day variance into annualized volatility (for presentation only).

    Formula:  sigma = sqrt( (annualization / h) * RV )

    RV is the variance over h days. Variance grows linearly with time when
    daily returns are uncorrelated, so (252 / h) * RV is the variance over one
    year (252 trading days); the square root turns variance into volatility
    (a standard deviation, here in units of "per year").

    Example: RV = 0.0005 over 5 days -> sqrt(252/5 * 0.0005) = 0.159 = 15.9 %.
    """
    return np.sqrt(annualization / horizon * rv)


def log_target(rv: pd.Series) -> pd.Series:
    """Log of the target:  z[t] = ln RV[t].

    HAR, Ridge and XGBoost are trained on z instead of RV (plan section 3.3,
    CLAUDE.md rule 7). RV is strongly right-skewed (skewness 6.6 in the EDA)
    while ln RV is almost symmetric (-0.08), so a squared-error fit on z is not
    dominated by a few crisis weeks, and exp(z_hat) is automatically positive.

    NaN stays NaN (the last 5 rows have no target). A zero or negative RV
    raises an error, because ln 0 = -infinity would silently break a regression.
    (RV = 0 needs five consecutive days with an exactly unchanged price, which
    does not happen in practice, but it must never pass silently.)

    Parameters
    ----------
    rv : pd.Series
        Realized variance RV[t] (from `realized_variance`).

    Returns
    -------
    pd.Series
        ln RV[t] on the same index.
    """
    # NaN <= 0 is False, so missing values do not trigger the error.
    if (rv <= 0).any():
        raise ValueError("RV must be strictly positive to take its logarithm")
    return np.log(rv)
