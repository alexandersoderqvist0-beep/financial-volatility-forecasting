"""Tests for volforecast.models.benchmarks (B0, B1, B2, B4).

Checks:
1. Hand-calculated forecasts for each model.
2. B1, B2, B4 use only the last row of `history` (the forecast day).
3. B0: error before fit; a new fit updates the constant.
4. Integration: all four run through the real walk-forward engine on synthetic
   data built with the real feature table; B0 changes only on refit dates and
   B1 equals 5 * rv_22d on every forecast day.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data.preprocessing import log_returns
from volforecast.evaluation.walk_forward import run_walk_forward
from volforecast.features.build import build_feature_table
from volforecast.models.base import TARGET_COLUMN
from volforecast.models.benchmarks import (
    EWMAModel,
    HistoricalVolatility,
    NaiveConstant,
    RawVIX,
)
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
INDEX = pd.bdate_range("2015-01-05", periods=3)

# A tiny `history`: the last row (day t) holds the values the models must use.
HISTORY = pd.DataFrame(
    {
        "rv_22d": [9.0e-4, 9.0e-4, 2.0e-4],
        "ewma_var": [9.0e-4, 9.0e-4, 1.5e-4],
        "vix_var": [9.0e-4, 9.0e-4, 8.0e-4],
    },
    index=INDEX,
)


# ---------------------------------------------------------------------------
# Hand calculations
# ---------------------------------------------------------------------------


def test_naive_constant_is_training_mean() -> None:
    model = NaiveConstant()
    model.fit(pd.DataFrame({TARGET_COLUMN: [1e-4, 2e-4, 3e-4]}, index=INDEX))
    # (1 + 2 + 3) / 3 * 1e-4 = 2e-4, whatever the history
    assert model.predict(HISTORY) == pytest.approx(2e-4)


def test_historical_vol_is_five_times_rv22() -> None:
    assert HistoricalVolatility().predict(HISTORY) == pytest.approx(5 * 2.0e-4)


def test_ewma_is_five_times_ewma_var() -> None:
    assert EWMAModel().predict(HISTORY) == pytest.approx(5 * 1.5e-4)


def test_raw_vix_is_vix_var_without_factor() -> None:
    assert RawVIX().predict(HISTORY) == pytest.approx(8.0e-4)


def test_horizon_argument_is_used() -> None:
    assert HistoricalVolatility(horizon=10).predict(HISTORY) == pytest.approx(10 * 2.0e-4)
    assert EWMAModel(horizon=1).predict(HISTORY) == pytest.approx(1.5e-4)


# ---------------------------------------------------------------------------
# Only the last row matters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [HistoricalVolatility(), EWMAModel(), RawVIX()])
def test_only_last_row_is_used(model) -> None:
    changed = HISTORY.copy()
    changed.iloc[:-1] = 123.0  # absurd values on every earlier row
    assert model.predict(changed) == model.predict(HISTORY)


# ---------------------------------------------------------------------------
# B0 state handling
# ---------------------------------------------------------------------------


def test_naive_constant_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        NaiveConstant().predict(HISTORY)


def test_naive_constant_refit_updates() -> None:
    model = NaiveConstant()
    model.fit(pd.DataFrame({TARGET_COLUMN: [1e-4, 1e-4, 1e-4]}, index=INDEX))
    model.fit(pd.DataFrame({TARGET_COLUMN: [4e-4, 4e-4, 4e-4]}, index=INDEX))
    assert model.predict(HISTORY) == pytest.approx(4e-4)


# ---------------------------------------------------------------------------
# Integration with the walk-forward engine
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    """Synthetic 2010-2021 feature table built with the real build_feature_table."""
    rng = np.random.default_rng(CFG["seed"])
    index = pd.bdate_range("2010-01-04", "2021-12-31", name="Date")
    n = len(index)
    daily = pd.DataFrame(
        {"SPY_Close": 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))}, index=index
    )
    daily["SPY_ret"] = log_returns(daily["SPY_Close"])
    daily["VIX_Close"] = 20 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n)))
    return build_feature_table(daily, CFG)


@pytest.mark.parametrize("model", [NaiveConstant(), HistoricalVolatility(), EWMAModel(), RawVIX()])
def test_runs_through_walk_forward_engine(model, features: pd.DataFrame) -> None:
    # The engine raises if any forecast is not finite and > 0.
    result = run_walk_forward(model, features, features["spy_ret"], CFG)
    assert len(result) > 1000
    assert (result["model"] == model.name).all()


def test_naive_constant_changes_only_on_refit_dates(features: pd.DataFrame) -> None:
    result = run_walk_forward(NaiveConstant(), features, features["spy_ret"], CFG)
    # Within each refit block the forecast is one single number ...
    assert (result.groupby("refit_date")["forecast"].nunique() == 1).all()
    # ... and it differs between blocks (the expanding window adds data).
    assert result["forecast"].nunique() == result["refit_date"].nunique()


def test_historical_vol_matches_feature_on_every_day(features: pd.DataFrame) -> None:
    result = run_walk_forward(HistoricalVolatility(), features, features["spy_ret"], CFG)
    expected = 5 * features.loc[result.index, "rv_22d"]
    np.testing.assert_allclose(result["forecast"].to_numpy(), expected.to_numpy(), rtol=1e-12)
