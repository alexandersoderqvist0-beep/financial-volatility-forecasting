"""Tests for volforecast.features.realized (the HAR building blocks).

Checks:
1. The rolling mean of r**2 matches a hand calculation.
2. window=1 gives r**2 itself (the daily HAR component).
3. Leading NaN: a window is NaN until it is full and while it contains a NaN.
4. An invalid window raises.
(Look-ahead is checked separately, in tests/test_truncation.py.)
"""

import numpy as np
import pandas as pd
import pytest

from volforecast.features.realized import rolling_realized_variance

# Five made-up daily returns.
RETURNS = pd.Series(
    [0.01, -0.02, 0.03, 0.00, 0.01],
    index=pd.bdate_range("2015-01-05", periods=5),
)


def test_weekly_window_matches_hand_calculation() -> None:
    rv = rolling_realized_variance(RETURNS, window=5)
    # Last row: (0.01^2 + 0.02^2 + 0.03^2 + 0^2 + 0.01^2) / 5
    #         = (0.0001 + 0.0004 + 0.0009 + 0 + 0.0001) / 5 = 0.0015 / 5 = 0.0003
    assert rv.iloc[-1] == pytest.approx(0.0003)


def test_three_day_window_is_trailing() -> None:
    rv = rolling_realized_variance(RETURNS, window=3)
    # Row 3 averages rows 1, 2, 3 (never row 4):
    # (0.0004 + 0.0009 + 0) / 3 = 0.0013 / 3
    assert rv.iloc[3] == pytest.approx(0.0013 / 3)


def test_window_one_is_squared_return() -> None:
    rv = rolling_realized_variance(RETURNS, window=1)
    np.testing.assert_allclose(rv.to_numpy(), RETURNS.to_numpy() ** 2)


def test_leading_nan_until_window_is_full() -> None:
    rv = rolling_realized_variance(RETURNS, window=5)
    assert rv.iloc[:4].isna().all()  # rows 0..3: fewer than 5 values
    assert rv.notna().iloc[4]


def test_nan_return_makes_its_windows_nan() -> None:
    # The first return of a real series is NaN (no previous price).
    r = RETURNS.copy()
    r.iloc[0] = np.nan
    rv = rolling_realized_variance(r, window=2)
    assert rv.iloc[:2].isna().all()  # rows 0 and 1 both contain row 0
    assert rv.iloc[2] == pytest.approx((0.0004 + 0.0009) / 2)


def test_invalid_window_raises() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        rolling_realized_variance(RETURNS, window=0)
