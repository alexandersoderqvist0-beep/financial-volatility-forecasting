"""Tests for volforecast.features.ewma (test 10.5 in the project plan).

Checks:
1. Test 10.5: the recursion equals the explicit weighted sum
       (1 - lam) * sum_k lam**k * r[t-k]**2 + lam**(t-start) * sigma2[start].
2. A small hand-calculated example.
3. Fixed point: constant r**2 = c gives sigma2 = c everywhere.
4. NaN before the start; a too-short series; invalid input raises.
(Look-ahead is checked separately, in tests/test_truncation.py.)
"""

import numpy as np
import pandas as pd
import pytest

from volforecast.features.ewma import ewma_variance

LAM = 0.94
START = 63


def make_returns(n: int = 200, seed: int = 42) -> pd.Series:
    """Seeded N(0, 0.01^2) returns with a NaN first row, as in real data."""
    rng = np.random.default_rng(seed)
    r = pd.Series(rng.normal(0.0, 0.01, size=n), index=pd.bdate_range("2010-01-04", periods=n))
    r.iloc[0] = np.nan
    return r


@pytest.mark.parametrize("t", [START, START + 1, START + 2, 100, 199])
def test_recursion_equals_explicit_weighted_sum(t: int) -> None:
    r = make_returns()
    squared = (r**2).to_numpy()
    sigma2_start = squared[1 : START + 1].mean()

    # Explicit form, no loop over the recursion:
    # k = 0 .. t-START-1 are the returns after the start row, newest first.
    k = np.arange(t - START)
    weighted_sum = (1 - LAM) * np.sum(LAM**k * squared[t - k])
    explicit = weighted_sum + LAM ** (t - START) * sigma2_start

    assert ewma_variance(r, LAM, START).iloc[t] == pytest.approx(explicit, rel=1e-12)


def test_small_hand_example() -> None:
    r = pd.Series([np.nan, 0.1, 0.3, 0.2], index=pd.bdate_range("2015-01-05", periods=4))
    s = ewma_variance(r, lam=0.5, start=2)
    assert s.iloc[:2].isna().all()
    # Start: (0.1^2 + 0.3^2) / 2 = (0.01 + 0.09) / 2 = 0.05
    assert s.iloc[2] == pytest.approx(0.05)
    # Recursion: 0.5 * 0.05 + 0.5 * 0.2^2 = 0.025 + 0.02 = 0.045
    assert s.iloc[3] == pytest.approx(0.045)


def test_constant_squared_return_is_a_fixed_point() -> None:
    # If r^2 = c every day: start value c, then lam*c + (1-lam)*c = c.
    r = pd.Series(0.02, index=pd.bdate_range("2015-01-05", periods=100))
    s = ewma_variance(r, LAM, start=10)
    np.testing.assert_allclose(s.iloc[10:].to_numpy(), 0.02**2, rtol=1e-12)


def test_nan_before_start_and_short_series() -> None:
    r = make_returns()
    s = ewma_variance(r, LAM, START)
    assert s.iloc[:START].isna().all()
    assert s.iloc[START:].notna().all()
    # A series that ends before the start row cannot be initialized: all NaN.
    assert ewma_variance(r.iloc[:START], LAM, START).isna().all()


def test_nan_after_first_row_raises() -> None:
    r = make_returns()
    r.iloc[100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ewma_variance(r, LAM, START)


@pytest.mark.parametrize("bad_lam", [0.0, 1.0, -0.1, 1.5])
def test_invalid_lambda_raises(bad_lam: float) -> None:
    with pytest.raises(ValueError, match="lam"):
        ewma_variance(make_returns(), bad_lam, START)


def test_invalid_start_raises() -> None:
    with pytest.raises(ValueError, match="start"):
        ewma_variance(make_returns(), LAM, 0)
