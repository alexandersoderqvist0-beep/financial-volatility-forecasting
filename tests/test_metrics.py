"""Tests for volforecast.evaluation.metrics (test 10.4 in the project plan, and more).

Role in the project
-------------------
Every comparison between models rests on these loss functions, so the tests
check the mathematical properties the project relies on:

- QLIKE is 0 for a perfect forecast and positive otherwise.
- QLIKE is scale-invariant and asymmetric (hand-computed values).
- QLIKE is "robust": the best constant forecast is the MEAN of the outcomes.
- MSE / RMSE / MAE match a direct calculation.
- Mincer-Zarnowitz recovers a known line.
- Bad inputs (zero, negative, NaN, misaligned dates) raise an error instead of
  silently producing a wrong number.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from volforecast.evaluation.metrics import (
    evaluate,
    metrics_table,
    mincer_zarnowitz,
    qlike_loss,
    squared_error,
)

DATES = pd.bdate_range("2015-01-05", periods=3)


def series(values) -> pd.Series:
    """A small Series on fixed business days."""
    return pd.Series(values, index=DATES[: len(values)], dtype=float)


def test_qlike_is_zero_for_perfect_forecast() -> None:
    y = series([0.0004, 0.001, 0.002])
    assert np.allclose(qlike_loss(y, y), 0.0)


def test_qlike_is_positive_for_wrong_forecast() -> None:
    y = series([0.0004, 0.001, 0.002])
    for factor in [0.5, 0.9, 1.1, 3.0]:  # forecasts too low and too high
        assert (qlike_loss(y, y * factor) > 0).all()


def test_qlike_is_scale_invariant() -> None:
    # Multiplying outcome AND forecast by the same constant c leaves the ratio
    # y / y_hat, and hence the loss, unchanged.
    y = series([0.0004, 0.001, 0.002])
    y_hat = series([0.0005, 0.0008, 0.003])
    base = qlike_loss(y, y_hat)
    for c in [1e-3, 10.0, 1e4]:
        assert np.allclose(qlike_loss(c * y, c * y_hat), base)


def test_qlike_penalizes_under_forecasting_more() -> None:
    y = series([0.001])
    under = qlike_loss(y, y / 2).iloc[0]  # x = 2:   2 - ln 2 - 1   ~ 0.307
    over = qlike_loss(y, y * 2).iloc[0]  # x = 0.5: 0.5 + ln 2 - 1 ~ 0.193
    assert under == pytest.approx(1 - np.log(2))
    assert over == pytest.approx(np.log(2) - 0.5)
    assert under > over


def test_best_constant_qlike_forecast_is_the_mean() -> None:
    # Robustness (Patton 2011): for a fixed sample of outcomes, the constant
    # forecast c that minimizes the average QLIKE must be the sample MEAN.
    rng = np.random.default_rng(0)
    y = pd.Series(np.exp(rng.normal(-8, 1, size=500)))  # right-skewed, like RV

    def mean_qlike(c: float) -> float:
        return qlike_loss(y, pd.Series(c, index=y.index)).mean()

    # xatol: the optimizer's stopping tolerance on c. The default (1e-5) is far too
    # coarse for variances of order 1e-4, so it is set much smaller.
    result = minimize_scalar(
        mean_qlike, bounds=(y.min(), y.max()), method="bounded", options={"xatol": 1e-12}
    )
    assert result.x == pytest.approx(y.mean(), rel=1e-4)
    # For comparison: the median is clearly below the mean for skewed data,
    # which is why MAE (minimized by the median) would favour under-forecasts.
    assert y.median() < 0.8 * y.mean()


def test_squared_error_and_evaluate_match_direct_calculation() -> None:
    y = series([0.0005, 0.001])
    y_hat = series([0.0004, 0.002])
    assert list(squared_error(y, y_hat)) == pytest.approx([0.0001**2, 0.001**2])

    result = evaluate(y, y_hat, horizon=5, annualization=252)
    vol = np.sqrt(252 / 5 * y.to_numpy())  # annualized volatility of the outcome
    vol_hat = np.sqrt(252 / 5 * y_hat.to_numpy())
    assert result["n"] == 2
    assert result["mse"] == pytest.approx((0.0001**2 + 0.001**2) / 2)
    assert result["qlike"] == pytest.approx(qlike_loss(y, y_hat).mean())
    assert result["rmse_vol"] == pytest.approx(np.sqrt(np.mean((vol - vol_hat) ** 2)))
    assert result["mae_vol"] == pytest.approx(np.mean(np.abs(vol - vol_hat)))


def test_mincer_zarnowitz_recovers_known_line() -> None:
    # If y = 2 + 3 * y_hat exactly, OLS must return a = 2, b = 3 and R^2 = 1.
    y_hat = series([1.0, 2.0, 4.0])
    y = 2 + 3 * y_hat
    result = mincer_zarnowitz(y, y_hat)
    assert result["a"] == pytest.approx(2.0)
    assert result["b"] == pytest.approx(3.0)
    assert result["r2"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "y_values, y_hat_values",
    [
        ([0.001, 0.0], [0.001, 0.001]),  # zero outcome
        ([0.001, 0.001], [0.001, -0.001]),  # negative forecast
        ([0.001, np.nan], [0.001, 0.001]),  # missing outcome
    ],
)
def test_invalid_values_raise(y_values, y_hat_values) -> None:
    with pytest.raises(ValueError):
        qlike_loss(series(y_values), series(y_hat_values))


def test_misaligned_dates_raise() -> None:
    # Same values, but the forecast is shifted by one day: must not be scored.
    y = pd.Series([0.001, 0.002], index=DATES[:2])
    y_hat = pd.Series([0.001, 0.002], index=DATES[1:3])
    with pytest.raises(ValueError, match="same index"):
        evaluate(y, y_hat, horizon=5)


# ---------------------------------------------------------------------------
# metrics_table: one row per model
# ---------------------------------------------------------------------------


def stacked_forecasts() -> pd.DataFrame:
    """Two models' walk-forward output stacked, as run_experiments builds it."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-05", periods=100, name="origin")
    actual = pd.Series(np.exp(rng.normal(-7.5, 0.5, size=100)), index=idx)
    good = pd.DataFrame({"forecast": actual * 1.1, "actual": actual, "model": "good"})
    bad = pd.DataFrame({"forecast": actual.mean(), "actual": actual, "model": "bad"})
    return pd.concat([bad, good])


def test_metrics_table_matches_per_model_functions() -> None:
    forecasts = stacked_forecasts()
    table = metrics_table(forecasts, horizon=5)
    for name in ["good", "bad"]:
        block = forecasts[forecasts["model"] == name]
        expected = evaluate(block["actual"], block["forecast"], horizon=5)
        mz = mincer_zarnowitz(block["actual"], block["forecast"])
        for key, value in expected.items():
            assert table.loc[name, key] == pytest.approx(value)
        assert table.loc[name, "mz_b"] == pytest.approx(mz["b"])


def test_metrics_table_sorted_by_qlike_and_ratio() -> None:
    table = metrics_table(stacked_forecasts(), horizon=5)
    assert list(table.index) == ["good", "bad"]  # good has the lower QLIKE
    # good forecasts 1.1 * actual every day: mean(forecast) / mean(actual) = 1.1
    assert table.loc["good", "mean_ratio"] == pytest.approx(1.1)
    # bad forecasts the sample mean every day: ratio exactly 1, yet a worse QLIKE
    assert table.loc["bad", "mean_ratio"] == pytest.approx(1.0)
