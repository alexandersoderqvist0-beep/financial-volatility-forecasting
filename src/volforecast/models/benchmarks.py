"""The simple benchmarks: B0 naive constant, B1 historical vol, B2 EWMA, B4 raw VIX.

Role in the project
-------------------
These four models set the floor of the study (plan section 7 and 7.1):
- B0 exists so that hypothesis H1 can be tested: a model that does not beat a
  constant has no forecasting skill at all.
- B1, B2 and B4 are the classic "no estimation" forecasts. They have no fitted
  parameters, so they cannot overfit; every more complex model must beat them
  to justify its complexity.

All four follow the contract in models/base.py, so the walk-forward engine
(evaluation/walk_forward.py) runs them exactly like every other model.

How they work
-------------
B1, B2 and B4 read ONE ready-made feature column on the LAST row of `history`
(the forecast day t). The formulas live in the feature functions, which are
already tested and checked by the truncation test; computing them again here
could silently drift apart from the features.

    B0  RV_hat[t] = mean of RV[s] over the purged training rows   (refit every 21 days)
    B1  RV_hat[t] = h * rv_22d[t]  = h * mean(r[t-21..t]**2)
    B2  RV_hat[t] = h * ewma_var[t] = h * sigma2[t]
    B4  RV_hat[t] = vix_var[t]     = (VIX[t]/100)**2 * h/252      (already h days)

with h = 5, the forecast horizon. Multiplying a one-day variance by h assumes
the same variance on each of the next h days: exact for EWMA (its forecast does
not revert to a mean, see features/ewma.py), and the standard simple choice for
the historical average.

B4 is expected to over-forecast: VIX is on average above later realized
variance (the variance risk premium; in the EDA on 85 % of days). That is not a
bug; the calibrated VIX model B5 (models/har.py) corrects for it.
"""

import pandas as pd

from volforecast.models.base import TARGET_COLUMN, ForecastModel


def _last_value(history: pd.DataFrame, column: str) -> float:
    """The value of `column` on the last row of `history`, i.e. on the forecast day t."""
    # .iloc[-1] = the last row. float() turns the numpy number into a plain float.
    return float(history[column].iloc[-1])


class NaiveConstant(ForecastModel):
    """B0: forecast the mean RV of the training window, the same number every day.

    fit:      c = (1/N) * sum of RV[s] over the N purged training rows
    predict:  c
    The mean is taken on the variance (level) scale, as in the plan. The engine
    refits every 21 days on an expanding window, so c changes slowly over time.
    """

    name = "B0 naive constant"

    def __init__(self) -> None:
        self.constant: float | None = None  # None until fit has been called

    def fit(self, train: pd.DataFrame) -> None:
        self.constant = float(train[TARGET_COLUMN].mean())

    def predict(self, history: pd.DataFrame) -> float:
        if self.constant is None:
            raise RuntimeError("NaiveConstant.predict called before fit")
        return self.constant


class HistoricalVolatility(ForecastModel):
    """B1: h times the mean squared return of the last 22 days.

    predict:  h * rv_22d[t]      (no parameters; fit does nothing)
    """

    name = "B1 historical vol"

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon

    def fit(self, train: pd.DataFrame) -> None:
        pass  # nothing to estimate

    def predict(self, history: pd.DataFrame) -> float:
        return self.horizon * _last_value(history, "rv_22d")


class EWMAModel(ForecastModel):
    """B2: h times the EWMA variance (lambda = 0.94, computed in features/ewma.py).

    predict:  h * ewma_var[t]    (no parameters; fit does nothing)
    """

    name = "B2 EWMA"

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon

    def fit(self, train: pd.DataFrame) -> None:
        pass  # nothing to estimate; lambda is fixed by the plan

    def predict(self, history: pd.DataFrame) -> float:
        return self.horizon * _last_value(history, "ewma_var")


class RawVIX(ForecastModel):
    """B4: the VIX variance used directly as the forecast.

    predict:  vix_var[t] = (VIX[t]/100)**2 * 5/252   (no parameters; fit does nothing)
    The column is already a 5-day variance (features/market.py), so no factor h.
    """

    name = "B4 VIX raw"

    def fit(self, train: pd.DataFrame) -> None:
        pass  # nothing to estimate

    def predict(self, history: pd.DataFrame) -> float:
        return _last_value(history, "vix_var")
