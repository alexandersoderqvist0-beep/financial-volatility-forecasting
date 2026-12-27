"""Tests for volforecast.features.targets (test 10.1 in the project plan).

Role in the project
-------------------
Every model is trained and evaluated against this target, so an error here
would silently invalidate every result. The tests check:

1. RV matches a hand calculation.
2. The last h rows have no target (their future is not in the data).
3. RV[t] uses only FUTURE returns: changing r[t] or earlier never changes RV[t].
4. The annualization formula.
5. The log target: ln RV, NaN kept, error for non-positive values.
"""

import numpy as np
import pandas as pd
import pytest

from volforecast.features.targets import annualized_vol, log_target, realized_variance

# Seven made-up daily returns.
RETURNS = pd.Series(
    [0.01, -0.02, 0.03, 0.00, 0.01, -0.01, 0.04],
    index=pd.bdate_range("2015-01-05", periods=7),
)


def test_realized_variance_matches_hand_calculation() -> None:
    rv = realized_variance(RETURNS, horizon=5)
    # RV[0] = r[1]^2 + ... + r[5]^2 = 0.02^2 + 0.03^2 + 0 + 0.01^2 + 0.01^2
    #       = 0.0004 + 0.0009 + 0 + 0.0001 + 0.0001 = 0.0015
    assert rv.iloc[0] == pytest.approx(0.0015)
    # RV[1] = r[2]^2 + ... + r[6]^2 = 0.0009 + 0 + 0.0001 + 0.0001 + 0.0016 = 0.0027
    assert rv.iloc[1] == pytest.approx(0.0027)


def test_last_horizon_rows_have_no_target() -> None:
    rv = realized_variance(RETURNS, horizon=5)
    # Rows 2..6 would need returns beyond the end of the data.
    assert rv.iloc[2:].isna().all()
    assert rv.index.equals(RETURNS.index)  # same dates as the input


def test_target_uses_only_future_returns() -> None:
    # Change r[t] and everything before it. If RV[t] truly is
    # r[t+1]^2 + ... + r[t+5]^2, RV[t] must not change.
    t = 1
    changed = RETURNS.copy()
    changed.iloc[: t + 1] = 0.5  # huge values on days 0..t
    assert realized_variance(changed, 5).iloc[t] == realized_variance(RETURNS, 5).iloc[t]


def test_annualized_vol() -> None:
    # sqrt(252 / 5 * 0.0005) = sqrt(0.0252) = 0.15875 (about 15.9 % per year)
    vol = annualized_vol(pd.Series([0.0005]), horizon=5)
    assert vol.iloc[0] == pytest.approx(np.sqrt(252 / 5 * 0.0005))


def test_log_target_is_ln_and_keeps_nan() -> None:
    rv = realized_variance(RETURNS, horizon=5)  # last 5 rows are NaN
    z = log_target(rv)
    assert z.iloc[0] == pytest.approx(np.log(0.0015))
    assert z.iloc[2:].isna().all()  # missing targets stay missing


@pytest.mark.parametrize("bad_value", [0.0, -0.001])
def test_log_target_rejects_non_positive_values(bad_value: float) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        log_target(pd.Series([0.001, bad_value]))
