"""The common interface ("contract") that every forecasting model implements.

Role in the project
-------------------
The study compares 15 configurations, from a naive constant to XGBoost with
Kalman and FFT features. The comparison is only fair if every model is run in
EXACTLY the same way: same forecast days, same retraining dates, same
information (plan section 8.3). So every model follows one contract with two
methods, and the walk-forward engine (evaluation/walk_forward.py) only ever
calls these two methods. It does not need to know whether it runs GARCH or
XGBoost, and the protection against look-ahead bias lives in the engine, once,
instead of in every model.

The contract
------------
fit(train)
    Called every 21 trading days (at each retraining date t). `train` contains
    only rows s that satisfy the purge rule s + 5 <= t, i.e. rows whose target
    RV[s] = r[s+1]**2 + ... + r[s+5]**2 was fully known at t. It has all feature
    columns plus the target column TARGET_COLUMN. The model estimates its
    parameters here (e.g. HAR coefficients, GARCH omega/alpha/beta).

predict(history) -> float
    Called on every forecast day t. `history` contains ALL rows up to and
    including day t and nothing after it, so the model physically cannot see
    the future. It returns one number: the forecast of RV[t] on the VARIANCE
    scale, strictly positive.

Why `history` never contains the target column
----------------------------------------------
For the most recent rows s = t-4, ..., t, the target RV[s] contains returns
from AFTER the forecast day t (RV[t] itself consists only of future returns).
If the target were in `history`, a model could read the answer directly.
The engine therefore removes TARGET_COLUMN from `history`. Past outcomes are
available only through fit(train), where the purge rule has already removed
the rows whose outcomes were not yet known.
"""

# ABC = "abstract base class": a class that only describes which methods a
# model must have. It cannot be used on its own.
from abc import ABC, abstractmethod

import pandas as pd

# Name of the target column (RV[t], the 5-day future realized variance) in the
# tables the engine builds. Defined once here; the engine and the models import it.
TARGET_COLUMN = "rv"


class ForecastModel(ABC):
    """Base class for all models. Subclasses must implement `fit` and `predict`.

    A subclass that forgets one of the two methods cannot even be created:
    Python raises TypeError immediately, so a missing step is caught at once
    instead of in the middle of a long run.
    """

    # Short label used in the results, e.g. "B6 log-HAR". Set by each subclass.
    name: str = "unnamed model"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Estimate the model's parameters on purged training rows.

        Parameters
        ----------
        train : pd.DataFrame
            Rows s with s + 5 <= t (t = retraining date): features plus
            TARGET_COLUMN, indexed by trading day.
        """

    @abstractmethod
    def predict(self, history: pd.DataFrame) -> float:
        """Forecast RV[t] for the last day t in `history`.

        Parameters
        ----------
        history : pd.DataFrame
            All rows up to and including the forecast day t, WITHOUT
            TARGET_COLUMN.

        Returns
        -------
        float
            Forecast of the 5-day variance RV[t]; strictly positive.
        """
