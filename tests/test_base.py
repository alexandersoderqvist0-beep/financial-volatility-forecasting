"""Tests for volforecast.models.base (the model interface).

Role in the project
-------------------
The walk-forward engine relies on every model having `fit` and `predict`.
These tests check that the contract is enforced: the base class cannot be used
on its own, a model missing a method cannot be created, and a complete model
works.
"""

import pandas as pd
import pytest

from volforecast.models.base import TARGET_COLUMN, ForecastModel


def test_base_class_cannot_be_instantiated() -> None:
    # ForecastModel only describes the contract; it has no implementation.
    with pytest.raises(TypeError):
        ForecastModel()


def test_model_missing_predict_cannot_be_instantiated() -> None:
    class IncompleteModel(ForecastModel):
        def fit(self, train):
            pass

        # predict() is missing

    with pytest.raises(TypeError):
        IncompleteModel()


def test_complete_model_fits_and_predicts() -> None:
    # A minimal model: forecast = average target in the training rows.
    class TrainingMean(ForecastModel):
        name = "training mean"

        def fit(self, train):
            self.mean_ = train[TARGET_COLUMN].mean()

        def predict(self, history):
            return float(self.mean_)

    train = pd.DataFrame({TARGET_COLUMN: [0.001, 0.003]})
    model = TrainingMean()
    model.fit(train)
    assert model.predict(pd.DataFrame(index=[0])) == pytest.approx(0.002)
    assert model.name == "training mean"
