"""B3: GARCH(1,1), the finance industry's standard volatility model.

Role in the project
-------------------
GARCH is the classic econometric benchmark (plan section 7.2). Unlike EWMA it
has a constant, which makes the variance revert to a long-run level; that
mean reversion is what separates the two, and it changes the 5-day forecast.

The model (Bollerslev 1986)
---------------------------
Returns are r[t] = sigma[t] * z[t] with z[t] ~ N(0, 1) and zero mean, and the
conditional variance (the variance of tomorrow's return, known today) follows

    sigma2[t+1] = omega + alpha * r[t]**2 + beta * sigma2[t]

with omega > 0, alpha, beta >= 0 and persistence phi = alpha + beta < 1. Then
the variance reverts to the unconditional (long-run) variance

    sigma2_bar = omega / (1 - alpha - beta).

EWMA is the special case omega = 0, alpha + beta = 1 (no reversion).

The 5-day forecast in closed form
---------------------------------
Taking expectations of the recursion (E_t[r[t+k]**2] = E_t[sigma2[t+k]]):

    E_t[sigma2[t+k]] = sigma2_bar + phi**(k-1) * (sigma2[t+1] - sigma2_bar)

The gap to the long-run level shrinks by the factor phi every day. Summing
k = 1..h (a geometric series) gives the forecast of RV[t]:

    RV_hat[t] = h * sigma2_bar + (sigma2[t+1] - sigma2_bar) * (1 - phi**h) / (1 - phi)

So it is NOT h * sigma2[t+1]: after a turbulent day the forecast is pulled down
towards the long-run level, after a calm spell it is pulled up.

How the work is split (docs/DECISIONS.md, 2026-12-28)
-----------------------------------------------------
fit(train), every 21 days: omega, alpha, beta are estimated by maximum
    likelihood with the `arch` package, on the purged training returns
    multiplied by 100 (numerical stability; omega is converted back by
    dividing by 100**2, alpha and beta have no unit). Zero mean, normal
    innovations, as in the plan.
predict(history), every day: OUR OWN code runs the recursion above with the
    fixed parameters over all returns up to day t, then applies the closed-form
    5-day formula. Starting value: sigma2_bar (its weight after n days is
    beta**n, negligible after the burn-in). Test 10.6 checks both against `arch`.
"""

import numpy as np
import pandas as pd
from arch import arch_model

from volforecast.models.base import ForecastModel

SCALE = 100.0  # returns are estimated in percent: r * 100


def unconditional_variance(omega: float, alpha: float, beta: float) -> float:
    """Long-run variance sigma2_bar = omega / (1 - alpha - beta).

    Raises ValueError if alpha + beta >= 1 (no long-run level exists then).
    """
    if alpha + beta >= 1:
        raise ValueError(f"GARCH is not stationary: alpha + beta = {alpha + beta:.4f} >= 1")
    return omega / (1 - alpha - beta)


def garch_filter(r: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """Run the GARCH recursion over the returns with fixed parameters.

        sigma2[s+1] = omega + alpha * r[s]**2 + beta * sigma2[s],   start sigma2 = sigma2_bar

    Parameters
    ----------
    r : np.ndarray
        Daily log returns (decimal, not percent), oldest first, no NaN.
    omega, alpha, beta : float
        GARCH parameters on the decimal scale.

    Returns
    -------
    np.ndarray
        Same length as `r`. Element s is sigma2[s+1]: the variance forecast for
        the NEXT day, computed after observing r[s]. The last element is
        therefore the one-day-ahead forecast made at the last day.
    """
    sigma2 = unconditional_variance(omega, alpha, beta)  # variance of the first return
    out = np.empty(len(r))
    for s in range(len(r)):
        # Update with today's squared return: this gives tomorrow's variance.
        sigma2 = omega + alpha * r[s] ** 2 + beta * sigma2
        out[s] = sigma2
    return out


def multi_step_forecast(
    sigma2_next: float, omega: float, alpha: float, beta: float, horizon: int
) -> float:
    """Sum of the 1..h-step variance forecasts, in closed form.

        sum_{k=1..h} E_t[sigma2[t+k]]
            = h * sigma2_bar + (sigma2_next - sigma2_bar) * (1 - phi**h) / (1 - phi)

    where sigma2_next = sigma2[t+1] and phi = alpha + beta.
    """
    sigma2_bar = unconditional_variance(omega, alpha, beta)
    phi = alpha + beta
    # (1 - phi**h) / (1 - phi) = 1 + phi + ... + phi**(h-1), the geometric sum
    # of the factors by which the gap (sigma2_next - sigma2_bar) shrinks.
    return horizon * sigma2_bar + (sigma2_next - sigma2_bar) * (1 - phi**horizon) / (1 - phi)


def _returns_without_first_nan(history: pd.DataFrame) -> np.ndarray:
    """SPY returns as an array. Row 0 may be NaN (no previous price); no other row may."""
    r = history["spy_ret"].to_numpy()
    if np.isnan(r[0]):
        r = r[1:]  # drop the missing first return
    if np.isnan(r).any():
        raise ValueError("returns contain NaN after the first row")
    return r


class GARCHModel(ForecastModel):
    """B3: GARCH(1,1), estimated with `arch`, filtered and forecast with our own code."""

    name = "B3 GARCH(1,1)"

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon
        self.params: dict[str, float] | None = None  # set by fit

    def fit(self, train: pd.DataFrame) -> None:
        r = _returns_without_first_nan(train)
        # Maximum likelihood: choose omega, alpha, beta that make the observed
        # returns most probable under r = sigma * z, z ~ N(0, 1).
        spec = arch_model(SCALE * r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
        result = spec.fit(disp="off")  # disp="off": no optimizer printout
        if result.convergence_flag != 0:
            raise RuntimeError(
                f"GARCH estimation did not converge (flag {result.convergence_flag})"
            )

        omega = float(result.params["omega"]) / SCALE**2  # percent^2 -> decimal^2
        alpha = float(result.params["alpha[1]"])
        beta = float(result.params["beta[1]"])
        unconditional_variance(omega, alpha, beta)  # raises if alpha + beta >= 1
        self.params = {"omega": omega, "alpha": alpha, "beta": beta}

    def predict(self, history: pd.DataFrame) -> float:
        if self.params is None:
            raise RuntimeError("GARCHModel.predict called before fit")
        r = _returns_without_first_nan(history)
        sigma2_next = garch_filter(r, **self.params)[-1]  # sigma2[t+1], made at day t
        return multi_step_forecast(sigma2_next, horizon=self.horizon, **self.params)
