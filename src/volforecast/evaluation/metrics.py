"""Loss functions and calibration for variance forecasts.

Role in the project
-------------------
Every model (phases 3-5) is judged with the functions in this file, and the
Diebold-Mariano tests in phase 6 are built on them. The loss functions return
the loss PER DAY, not just an average, because the Diebold-Mariano test needs
the whole series of daily loss differences between two models.

Notation: y = RV[t], the realized 5-day variance (the outcome), and
y_hat = the forecast of it, both on the VARIANCE scale and strictly positive.

The core problem: the outcome is noisy
--------------------------------------
The true variance sigma^2[t] is never observed. We only have RV[t], which is
right on average (E[RV] = sigma^2) but very noisy (only five squared returns).
Patton (2011) showed that many loss functions then rank models WRONGLY: they
can reward a model for fitting the noise. A loss is "robust" if ranking models
with the noisy RV gives the same order as ranking them with the true variance.
A necessary property: the expected loss is smallest exactly at y_hat = E[y].
MSE and QLIKE have it; MAE does not (it is minimized by the median).
That is why QLIKE and MSE are the primary losses (plan section 9.1).
"""

import numpy as np
import pandas as pd


def _check_inputs(y: pd.Series, y_hat: pd.Series) -> None:
    """Raise ValueError unless y and y_hat are aligned, finite and strictly positive.

    Why each check matters:
    - Same index: pandas matches rows by date in arithmetic. A date present in
      only one of the series would silently become NaN, and NaN is skipped
      silently by .mean(), so a forecast could be scored on the wrong days.
    - No NaN: same reason, a NaN would silently drop out of averages.
    - Strictly positive: QLIKE divides by y_hat and takes ln(y / y_hat);
      zero or negative values give infinity or NaN. A variance is always > 0.
    """
    if not y.index.equals(y_hat.index):
        raise ValueError("y and y_hat must have exactly the same index (same dates, same order)")
    for name, s in [("y", y), ("y_hat", y_hat)]:
        if s.isna().any():
            raise ValueError(f"{name} contains NaN")
        if (s <= 0).any():
            raise ValueError(f"{name} must be strictly positive (it is a variance)")


def qlike_loss(y: pd.Series, y_hat: pd.Series) -> pd.Series:
    """QLIKE loss per day.

    Formula:  L(y, y_hat) = y / y_hat - ln(y / y_hat) - 1

    Where it comes from: if a return is normal with variance y_hat, its negative
    log-likelihood is (up to constants) ln(y_hat) + y / y_hat. QLIKE is the same
    expression shifted so that its minimum is 0. It measures how "surprised"
    the forecast is by the outcome.

    Properties (with x = y / y_hat, so L = x - ln(x) - 1):
    - L >= 0, and L = 0 only when y_hat = y (x - ln x - 1 is convex with its
      single minimum at x = 1).
    - Scale-invariant: L depends only on the ratio x, so a 20 % miss counts the
      same in a calm week as in a crisis week.
    - Asymmetric: under-forecasting is penalized more. y_hat = y/2 gives
      L = 2 - ln 2 - 1 ~ 0.307, while y_hat = 2y gives L = 0.5 + ln 2 - 1 ~ 0.193.
    - Robust (Patton 2011): the expected loss E[y]/y_hat + ln(y_hat) has
      derivative -E[y]/y_hat^2 + 1/y_hat, which is 0 at y_hat = E[y].

    Returns
    -------
    pd.Series
        The loss for each day, on the same index as y.
    """
    _check_inputs(y, y_hat)
    x = y / y_hat
    return x - np.log(x) - 1


def squared_error(y: pd.Series, y_hat: pd.Series) -> pd.Series:
    """Squared error per day on the variance scale:  L(y, y_hat) = (y - y_hat)**2.

    Robust like QLIKE (minimized at y_hat = E[y]) but NOT scale-invariant: an
    error in a crisis week (large variance) weighs far more than the same
    relative error in a calm week. MSE therefore mainly measures performance
    in turbulent periods, which is why it is reported next to QLIKE.
    """
    _check_inputs(y, y_hat)
    return (y - y_hat) ** 2


def evaluate(y: pd.Series, y_hat: pd.Series, horizon: int, annualization: int = 252) -> dict:
    """Average losses of a forecast series: primary and secondary measures.

    Primary (variance scale): QLIKE and MSE, the averages of the daily losses.

    Secondary (annualized volatility scale, easier to read in percentage points):
    both series are converted with sigma = sqrt(annualization / horizon * variance), then
        RMSE_vol = sqrt(mean((sigma - sigma_hat)**2))
        MAE_vol  = mean(|sigma - sigma_hat|)
    These do NOT decide any conclusion: MAE is minimized by the median, and since
    RV is right-skewed (median < mean) it rewards systematic under-forecasting.

    Parameters
    ----------
    y, y_hat : pd.Series
        Realized and forecast h-day variance, same index.
    horizon : int
        h, the number of days the variance covers (5).
    annualization : int
        Trading days per year (252).

    Returns
    -------
    dict
        Keys: n, qlike, mse, rmse_vol, mae_vol.
    """
    _check_inputs(y, y_hat)
    vol = np.sqrt(annualization / horizon * y)  # realized annualized volatility
    vol_hat = np.sqrt(annualization / horizon * y_hat)  # forecast annualized volatility
    return {
        "n": len(y),
        "qlike": qlike_loss(y, y_hat).mean(),
        "mse": squared_error(y, y_hat).mean(),
        "rmse_vol": np.sqrt(((vol - vol_hat) ** 2).mean()),
        "mae_vol": (vol - vol_hat).abs().mean(),
    }


def mincer_zarnowitz(y: pd.Series, y_hat: pd.Series) -> dict:
    """Calibration regression  y[t] = a + b * y_hat[t] + e[t], estimated by OLS.

    A perfectly calibrated forecast has a = 0 and b = 1. b < 1 means the
    forecasts are too extreme (high forecasts too high, low ones too low);
    b > 1 means they are too timid. R^2 is the share of the variation in y that
    the forecast explains.

    Only point estimates are returned. Standard errors and the test of
    a = 0, b = 1 need a correction for overlapping 5-day targets (Newey-West)
    and belong to phase 6.

    Returns
    -------
    dict
        Keys: a (intercept), b (slope), r2.
    """
    _check_inputs(y, y_hat)
    # Design matrix X with a column of ones (for a) and the forecasts (for b).
    X = np.column_stack([np.ones(len(y_hat)), y_hat.to_numpy()])
    # Least squares: the (a, b) that minimize sum((y - a - b * y_hat)**2).
    (a, b), *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    residuals = y.to_numpy() - (a + b * y_hat.to_numpy())
    # R^2 = 1 - (residual sum of squares) / (total sum of squares around the mean).
    r2 = 1 - (residuals**2).sum() / ((y - y.mean()) ** 2).sum()
    return {"a": float(a), "b": float(b), "r2": float(r2)}


def metrics_table(forecasts: pd.DataFrame, horizon: int, annualization: int = 252) -> pd.DataFrame:
    """One row of evaluation measures per model, sorted by QLIKE (best first).

    Parameters
    ----------
    forecasts : pd.DataFrame
        The walk-forward output of one or more models stacked on top of each
        other: columns model, forecast, actual (as returned by run_walk_forward).
    horizon, annualization : int
        Passed on to `evaluate` (5 and 252).

    Returns
    -------
    pd.DataFrame
        Indexed by model name. Columns:
        - n, qlike, mse, rmse_vol, mae_vol   from `evaluate`
        - mz_a, mz_b, mz_r2                  from `mincer_zarnowitz`
        - mean_ratio = mean(forecast) / mean(actual): descriptive only, not used
          to rank models. Above 1 = the model over-forecasts on average, below
          1 = it under-forecasts (docs/DECISIONS.md, 2026-12-28).
    """
    rows = {}
    # groupby("model") splits the stacked table into one block per model.
    for name, block in forecasts.groupby("model", sort=False):
        y, y_hat = block["actual"], block["forecast"]
        mz = mincer_zarnowitz(y, y_hat)
        rows[name] = {
            **evaluate(y, y_hat, horizon, annualization),  # ** unpacks the dict's keys
            "mz_a": mz["a"],
            "mz_b": mz["b"],
            "mz_r2": mz["r2"],
            "mean_ratio": y_hat.mean() / y.mean(),
        }
    # orient="index": each dict key (model name) becomes one row.
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table.sort_values("qlike")
