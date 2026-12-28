"""Tests for volforecast.features.market (the VIX variance).

Checks:
1. VIX = 20 gives (0.20)**2 * 5/252, and the formula scales as VIX squared.
2. Missing values stay missing.
3. Zero or negative VIX raises.
"""

import numpy as np
import pandas as pd
import pytest

from volforecast.features.market import vix_variance

INDEX = pd.bdate_range("2015-01-05", periods=3)


def test_vix_20_hand_calculation() -> None:
    v = vix_variance(pd.Series([20.0], index=INDEX[:1]), horizon=5)
    # (20/100)^2 = 0.04 per year;  0.04 * 5 / 252 = 0.000793650...
    assert v.iloc[0] == pytest.approx(0.04 * 5 / 252)
    assert v.iloc[0] == pytest.approx(7.9365e-4, rel=1e-4)


def test_doubling_vix_quadruples_variance() -> None:
    v = vix_variance(pd.Series([10.0, 20.0, 40.0], index=INDEX), horizon=5)
    assert v.iloc[1] / v.iloc[0] == pytest.approx(4.0)
    assert v.iloc[2] / v.iloc[1] == pytest.approx(4.0)


def test_horizon_and_annualization_are_used() -> None:
    v = vix_variance(pd.Series([20.0], index=INDEX[:1]), horizon=1, annualization=250)
    assert v.iloc[0] == pytest.approx(0.04 / 250)


def test_missing_value_stays_missing() -> None:
    v = vix_variance(pd.Series([20.0, np.nan, 15.0], index=INDEX), horizon=5)
    assert np.isnan(v.iloc[1])
    assert v.notna().sum() == 2


@pytest.mark.parametrize("bad", [0.0, -5.0])
def test_non_positive_vix_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        vix_variance(pd.Series([20.0, bad, 15.0], index=INDEX), horizon=5)
