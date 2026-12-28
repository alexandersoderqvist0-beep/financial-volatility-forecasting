"""Tests for volforecast.features.build (the feature table).

Checks:
1. The expected columns, in order, on the same index as the daily table.
2. The target column `rv` is never in the feature table.
3. spy_ret is SPY_ret unchanged, and the other columns match their functions.
4. No missing values after the burn-in period (row 63 onwards).
Uses the real config and a small synthetic daily table (no downloaded data).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data.preprocessing import log_returns
from volforecast.features.build import build_feature_table
from volforecast.features.ewma import ewma_variance
from volforecast.features.market import vix_variance
from volforecast.features.realized import rolling_realized_variance
from volforecast.models.base import TARGET_COLUMN
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


@pytest.fixture
def daily() -> pd.DataFrame:
    """200 synthetic days with the two columns the feature table needs."""
    rng = np.random.default_rng(CFG["seed"])
    index = pd.bdate_range("2010-01-04", periods=200, name="Date")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=200)))
    df = pd.DataFrame({"SPY_Close": close}, index=index)
    df["SPY_ret"] = log_returns(df["SPY_Close"])  # first row NaN, as in real data
    df["VIX_Close"] = rng.uniform(10.0, 40.0, size=200)
    return df


def test_columns_and_index(daily: pd.DataFrame) -> None:
    features = build_feature_table(daily, CFG)
    assert list(features.columns) == ["spy_ret", "rv_1d", "rv_5d", "rv_22d", "ewma_var", "vix_var"]
    assert features.index.equals(daily.index)


def test_target_is_not_a_feature(daily: pd.DataFrame) -> None:
    assert TARGET_COLUMN not in build_feature_table(daily, CFG).columns


def test_columns_match_their_functions(daily: pd.DataFrame) -> None:
    features = build_feature_table(daily, CFG)
    pd.testing.assert_series_equal(features["spy_ret"], daily["SPY_ret"], check_names=False)
    pd.testing.assert_series_equal(
        features["rv_22d"],
        rolling_realized_variance(daily["SPY_ret"], 22),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        features["ewma_var"], ewma_variance(daily["SPY_ret"], 0.94, 63), check_names=False
    )
    pd.testing.assert_series_equal(
        features["vix_var"], vix_variance(daily["VIX_Close"], 5), check_names=False
    )


def test_no_missing_values_after_burn_in(daily: pd.DataFrame) -> None:
    features = build_feature_table(daily, CFG)
    burn_in = CFG["split"]["burn_in_days"]  # 63
    assert features.iloc[burn_in:].notna().all().all()
    # EWMA starts exactly at the burn-in row.
    assert features["ewma_var"].iloc[:burn_in].isna().all()
    # The longest window (22 days) plus the NaN first return: first full row is 22.
    assert features["rv_22d"].iloc[:22].isna().all()
    assert features["rv_22d"].notna().iloc[22]
