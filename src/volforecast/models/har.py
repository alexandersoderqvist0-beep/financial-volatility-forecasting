"""Regression benchmarks: B5 calibrated VIX, B6 log-HAR, B7 HAR+VIX, and level HAR.

Role in the project
-------------------
B5, B6 and B7 are the same model with different inputs: a linear regression on
z = ln RV, estimated by ordinary least squares (OLS) and transformed back to
the variance scale with a bias correction (plan sections 3.3, 7.3; CLAUDE.md
rule 7). One class, LogLinearRegression, does the work; three small subclasses
only choose the columns:

    B5  ln RV[t] = a + b * ln vix_var[t]
    B6  ln RV[t] = b0 + b_d * ln(rv_1d[t] + eps) + b_w * ln rv_5d[t] + b_m * ln rv_22d[t]
    B7  B6 + b_v * ln vix_var[t]

B7 against B6 tests hypothesis H2 (does VIX add information beyond past
volatility?). B5 tests whether VIX becomes a good forecast once its
over-statement (the variance risk premium) is calibrated away. Level HAR, the
same HAR on RV itself, is a secondary variant (plan 7.3), not one of the 15
main configurations.

Step 1: OLS on the log scale
----------------------------
With the design matrix X (a column of ones for the intercept, then the logged
inputs) and z = ln RV, OLS picks the coefficients b that minimize
sum_s (z[s] - x[s]' b)**2. The solution is b = (X'X)^-1 X'z; numpy's lstsq
computes it in a numerically stabler way than inverting X'X.

The log scale makes RV nearly normal (skewness 6.6 -> -0.08 in the EDA), keeps
forecasts positive, and stops a few crisis weeks from dominating the fit.

Step 2: the bias correction
---------------------------
The regression estimates the mean of ln RV, but exp is convex, so by Jensen's
inequality exp(E[z]) < E[exp(z)]: exp(z_hat) forecasts too LOW on average. If
the residual e is N(0, s**2), RV is lognormal and

    E[RV | x] = exp(x'b + s**2 / 2),   so   RV_hat[t] = exp(z_hat[t] + s**2 / 2).

With s ~ 0.6 the factor is exp(0.18) ~ 1.2: without it the forecast would be
about 20 % too low, which QLIKE punishes hard. Only this lognormal correction
is used, fixed in advance (docs/DECISIONS.md, 2026-12-28).

Where s**2 comes from (rule 7): residuals of the data the model was fitted on
understate the spread, so at every refit
  1. split the purged training window: inner training rows and the last 252
     rows as inner validation (inner_validation_split, with the purge rule),
  2. fit OLS on the inner training rows and compute the residuals
     e = z - z_hat on the 252 inner validation rows (out of sample),
  3. s**2 = mean(e**2)  (spread around zero, so a systematic level shift out
     of sample is captured too),
  4. refit OLS on the WHOLE purged training window, so the coefficients use
     all data; s**2 from step 3 is kept.

Epsilon in the daily HAR part
-----------------------------
rv_1d = r[t]**2 is exactly 0 on a day with an unchanged price, and ln 0 = -inf.
So the daily part is ln(rv_1d + eps) with eps = kappa * median(rv_1d), kappa =
0.01 (features.har_epsilon_kappa), computed on exactly the rows each OLS fit
uses (rule 5: never on the whole series) and reused in predict.
"""

import numpy as np
import pandas as pd

from volforecast.evaluation.walk_forward import inner_validation_split
from volforecast.features.targets import log_target
from volforecast.models.base import TARGET_COLUMN, ForecastModel

EPSILON_COLUMN = "rv_1d"  # the only input that can be exactly zero


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares: the b that minimizes sum((y - X b)**2), i.e. (X'X)^-1 X'y."""
    # rcond=None: numpy's default cut-off for tiny singular values.
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coefficients


def with_intercept(values: np.ndarray) -> np.ndarray:
    """Prepend a column of ones, so the first coefficient is the intercept."""
    return np.column_stack([np.ones(len(values)), values])


class LogLinearRegression(ForecastModel):
    """OLS on ln RV with logged inputs and the lognormal bias correction.

    Subclasses set `name` and `columns`. Fitted state (after fit):
    coefficients (intercept first), epsilon, s2.
    """

    name = "log-linear regression"
    columns: list[str] = []

    def __init__(self, epsilon_kappa: float = 0.01, inner_size: int = 252, purge: int = 5) -> None:
        self.epsilon_kappa = epsilon_kappa
        self.inner_size = inner_size  # rows in the inner validation (about one year)
        self.purge = purge
        self.coefficients: np.ndarray | None = None
        self.epsilon = 0.0
        self.s2 = 0.0

    # --- building blocks -------------------------------------------------

    def _epsilon_for(self, rows: pd.DataFrame) -> float:
        """eps = kappa * median(rv_1d) on these rows; 0 if the model has no daily part."""
        if EPSILON_COLUMN not in self.columns:
            return 0.0
        return self.epsilon_kappa * float(rows[EPSILON_COLUMN].median())

    def _design(self, rows: pd.DataFrame, epsilon: float) -> np.ndarray:
        """Design matrix X: ones, then ln(column) (ln(rv_1d + eps) for the daily part)."""
        logged = []
        for column in self.columns:
            values = rows[column].to_numpy()
            if column == EPSILON_COLUMN:
                values = values + epsilon
            if (values <= 0).any() or np.isnan(values).any():
                raise ValueError(f"column {column} must be positive and present to take its log")
            logged.append(np.log(values))
        return with_intercept(np.column_stack(logged))

    def _fit_ols(self, rows: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Fit OLS of ln RV on the logged inputs; return (coefficients, epsilon used)."""
        epsilon = self._epsilon_for(rows)
        z = log_target(rows[TARGET_COLUMN]).to_numpy()  # raises if RV <= 0
        return ols(self._design(rows, epsilon), z), epsilon

    # --- the ForecastModel contract --------------------------------------

    def fit(self, train: pd.DataFrame) -> None:
        # Steps 1-3: s^2 from out-of-sample residuals on the inner validation.
        inner_train, inner_validation = inner_validation_split(train, self.inner_size, self.purge)
        inner_coefficients, inner_epsilon = self._fit_ols(inner_train)
        z_hat = self._design(inner_validation, inner_epsilon) @ inner_coefficients
        residuals = log_target(inner_validation[TARGET_COLUMN]).to_numpy() - z_hat
        self.s2 = float(np.mean(residuals**2))

        # Step 4: final coefficients (and epsilon) from the whole training window.
        self.coefficients, self.epsilon = self._fit_ols(train)

    def predict(self, history: pd.DataFrame) -> float:
        if self.coefficients is None:
            raise RuntimeError(f"{self.name}: predict called before fit")
        x = self._design(history.iloc[[-1]], self.epsilon)  # one row: the forecast day t
        z_hat = float((x @ self.coefficients)[0])  # [0]: the single row's value
        return float(np.exp(z_hat + self.s2 / 2))  # lognormal bias correction


class CalibratedVIX(LogLinearRegression):
    """B5: ln RV = a + b * ln vix_var."""

    name = "B5 VIX calibrated"
    columns = ["vix_var"]


class LogHAR(LogLinearRegression):
    """B6: ln RV = b0 + b_d ln(rv_1d + eps) + b_w ln rv_5d + b_m ln rv_22d."""

    name = "B6 log-HAR"
    columns = ["rv_1d", "rv_5d", "rv_22d"]


class HARVIX(LogLinearRegression):
    """B7: log-HAR plus b_v * ln vix_var."""

    name = "B7 HAR+VIX"
    columns = ["rv_1d", "rv_5d", "rv_22d", "vix_var"]


class LevelHAR(ForecastModel):
    """Secondary variant: HAR on the variance scale, no logs and no back-transform.

        RV[t] = b0 + b_d * rv_1d[t] + b_w * rv_5d[t] + b_m * rv_22d[t]

    A linear model on levels can forecast a negative variance. The forecast is
    therefore floored at the smallest RV in the training window
    (docs/DECISIONS.md, 2026-12-28); `n_floored` counts how often that happens,
    so it can be reported.
    """

    name = "level HAR"
    columns = ["rv_1d", "rv_5d", "rv_22d"]

    def __init__(self) -> None:
        self.coefficients: np.ndarray | None = None
        self.floor = 0.0
        self.n_floored = 0  # number of forecasts raised to the floor

    def fit(self, train: pd.DataFrame) -> None:
        X = with_intercept(train[self.columns].to_numpy())
        self.coefficients = ols(X, train[TARGET_COLUMN].to_numpy())
        self.floor = float(train[TARGET_COLUMN].min())

    def predict(self, history: pd.DataFrame) -> float:
        if self.coefficients is None:
            raise RuntimeError(f"{self.name}: predict called before fit")
        x = with_intercept(history[self.columns].iloc[[-1]].to_numpy())
        forecast = float((x @ self.coefficients)[0])  # [0]: the single row's value
        if forecast < self.floor:
            self.n_floored += 1
            forecast = self.floor
        return forecast
