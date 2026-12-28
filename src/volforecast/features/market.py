"""Features from market prices other than SPY's own returns. For now: the VIX variance.

Role in the project
-------------------
VIX is the market's own forecast of volatility, read from option prices. It
enters the study in three ways (plan section 2.1 and 7):
- B4, raw VIX: the variance below used directly as the forecast,
- B5, calibrated VIX: ln RV regressed on its logarithm,
- B7, HAR+VIX: its logarithm added to log-HAR (tests hypothesis H2).

From VIX to a 5-day variance
----------------------------
VIX is quoted as an annualized volatility in percent (VIX = 20 means 20 % per
year). Converting it to the same quantity as the target, variance over h days:

    VIX / 100                    annual volatility as a fraction (0.20)
    (VIX / 100)**2               annual variance                 (0.04)
    (VIX / 100)**2 * h / 252     variance over h of the 252 trading days in a year

So VIX = 20 gives 0.04 * 5 / 252 = 7.94e-4 for h = 5.

Two known caveats (documented, accepted)
----------------------------------------
- VIX looks 30 calendar days ahead, not 5 trading days, and it is on average
  ABOVE later realized variance (the variance risk premium, which investors pay
  for protection). Raw VIX is therefore expected to over-forecast; B5 calibrates
  it. The EDA found VIX above RV on 85 % of days.
- Timestamp: the official VIX close is at 16:15 ET, the ETFs close at 16:00 ET.
  VIX[t] thus contains 15 minutes of information that belongs to r[t+1]. The
  effect is judged small and accepted (plan 2.1); a robustness check with VIX
  lagged one day is planned.
"""

import pandas as pd


def vix_variance(vix: pd.Series, horizon: int, annualization: int = 252) -> pd.Series:
    """Convert VIX (annualized volatility in percent) to a variance over `horizon` days.

        vix_var[t] = (VIX[t] / 100)**2 * horizon / annualization

    Parameters
    ----------
    vix : pd.Series
        VIX closing level per trading day.
    horizon : int
        Number of trading days (5 in this project).
    annualization : int
        Trading days per year (252).

    Returns
    -------
    pd.Series
        The variance on the same index. Uses only VIX[t], so it is causal.

    Raises
    ------
    ValueError
        If any VIX value is zero or negative (impossible for a volatility; it
        would mean corrupt data, and its logarithm would be undefined).
    """
    # (vix <= 0) is False for NaN, so missing values are left to the caller.
    if (vix <= 0).any():
        raise ValueError("VIX must be positive; found a value <= 0")
    return (vix / 100) ** 2 * horizon / annualization
