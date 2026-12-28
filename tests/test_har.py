"""Tests for volforecast.models.har (B5, B6, B7, level HAR; plan test 10.7).

Checks:
1. OLS recovers exact coefficients on noise-free data and equals (X'X)^-1 X'y.
2. Test 10.7: on simulated lognormal data the corrected forecast has the right
   mean, s^2 is close to the true residual variance, and the uncorrected
   forecast is too low by the factor exp(-sigma^2/2).
3. s^2 comes from out-of-sample residuals on the inner validation rows.
4. Epsilon depends only on the rows each fit uses.
5. Each subclass uses its columns; B5 recovers a and b of an exact relation.
6. Level HAR floors negative forecasts and counts them.
7. Error cases, and a run of every model through the walk-forward engine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data.preprocessing import log_returns
from volforecast.evaluation.walk_forward import inner_validation_split, run_walk_forward
from volforecast.features.build import build_feature_table
from volforecast.models.base import TARGET_COLUMN
from volforecast.models.har import (
    HARVIX,
    CalibratedVIX,
    LevelHAR,
    LogHAR,
    ols,
    with_intercept,
)
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


def index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2010-01-04", periods=n, name="Date")


def lognormal_table(n: int, a: float, b: float, sigma: float, seed: int) -> pd.DataFrame:
    """Simulated data where ln RV = a + b * ln vix_var + e, e ~ N(0, sigma^2)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(-7.5, 0.5, size=n)  # ln vix_var, around exp(-7.5) ~ 5.5e-4
    z = a + b * x + rng.normal(0.0, sigma, size=n)
    return pd.DataFrame({"vix_var": np.exp(x), TARGET_COLUMN: np.exp(z)}, index=index(n))


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------


def test_ols_recovers_exact_coefficients() -> None:
    rng = np.random.default_rng(0)
    X = with_intercept(rng.normal(size=(50, 2)))
    y = X @ np.array([1.0, 2.0, -0.5])  # no noise
    np.testing.assert_allclose(ols(X, y), [1.0, 2.0, -0.5], atol=1e-12)


def test_ols_equals_normal_equations() -> None:
    rng = np.random.default_rng(1)
    X = with_intercept(rng.normal(size=(200, 3)))
    y = X @ np.array([0.5, 1.0, -1.0, 0.3]) + rng.normal(size=200)
    normal_equations = np.linalg.inv(X.T @ X) @ X.T @ y  # (X'X)^-1 X'y
    np.testing.assert_allclose(ols(X, y), normal_equations, rtol=1e-10)


# ---------------------------------------------------------------------------
# Test 10.7: the bias correction
# ---------------------------------------------------------------------------


def test_bias_correction_gives_right_mean() -> None:
    a, b, sigma = -1.0, 0.9, 0.6
    model = CalibratedVIX()
    model.fit(lognormal_table(3000, a, b, sigma, seed=CFG["seed"]))

    # s^2 is estimated from 252 out-of-sample residuals: close to sigma^2 = 0.36.
    assert model.s2 == pytest.approx(sigma**2, rel=0.15)

    # Fresh data from the same process. The true conditional mean of RV is
    # exp(a + b x + sigma^2 / 2) (mean of a lognormal variable).
    fresh = lognormal_table(3000, a, b, sigma, seed=CFG["seed"] + 1)
    forecasts = np.array([model.predict(fresh.iloc[[i]]) for i in range(len(fresh))])
    true_mean = np.exp(a + b * np.log(fresh["vix_var"]) + sigma**2 / 2).to_numpy()

    ratio = forecasts / true_mean
    assert ratio.mean() == pytest.approx(1.0, abs=0.05)
    # The forecasts also match the average realized RV on the fresh data.
    assert forecasts.mean() / fresh[TARGET_COLUMN].mean() == pytest.approx(1.0, abs=0.05)
    # Without the correction (divide by exp(s^2 / 2)) the forecast is too low.
    uncorrected = forecasts / np.exp(model.s2 / 2)
    assert (uncorrected / true_mean).mean() == pytest.approx(np.exp(-(sigma**2) / 2), abs=0.05)


def test_s2_comes_from_inner_validation_residuals() -> None:
    train = lognormal_table(1500, -1.0, 0.9, 0.6, seed=3)
    model = CalibratedVIX()
    model.fit(train)

    # Recompute by hand: fit on the inner training rows only, residuals on the
    # last 252 rows, mean of the squared residuals.
    inner_train, inner_val = inner_validation_split(train, 252, 5)
    X_in = with_intercept(np.log(inner_train["vix_var"].to_numpy()))
    beta_in = ols(X_in, np.log(inner_train[TARGET_COLUMN].to_numpy()))
    X_val = with_intercept(np.log(inner_val["vix_var"].to_numpy()))
    e = np.log(inner_val[TARGET_COLUMN].to_numpy()) - X_val @ beta_in
    assert model.s2 == pytest.approx(np.mean(e**2), rel=1e-12)

    # The final coefficients use the WHOLE window, not just the inner training part.
    X_all = with_intercept(np.log(train["vix_var"].to_numpy()))
    beta_all = ols(X_all, np.log(train[TARGET_COLUMN].to_numpy()))
    np.testing.assert_allclose(model.coefficients, beta_all, rtol=1e-12)


# ---------------------------------------------------------------------------
# Epsilon
# ---------------------------------------------------------------------------


def har_table(n: int, seed: int) -> pd.DataFrame:
    """HAR inputs from a seeded random walk, plus a positive synthetic target."""
    rng = np.random.default_rng(seed)
    daily = pd.DataFrame(
        {"SPY_Close": 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))}, index=index(n)
    )
    daily["SPY_ret"] = log_returns(daily["SPY_Close"])
    daily["VIX_Close"] = 20 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n)))
    table = build_feature_table(daily, CFG).iloc[63:].copy()  # after burn-in: no NaN
    table[TARGET_COLUMN] = 5 * table["rv_22d"] * np.exp(rng.normal(0.0, 0.5, size=len(table)))
    return table


def test_epsilon_is_kappa_times_training_median() -> None:
    train = har_table(1000, seed=4)
    model = LogHAR(epsilon_kappa=0.01)
    model.fit(train)
    assert model.epsilon == pytest.approx(0.01 * train["rv_1d"].median(), rel=1e-12)


def test_daily_zero_return_is_handled_by_epsilon() -> None:
    train = har_table(1000, seed=5)
    train.iloc[500, train.columns.get_loc("rv_1d")] = 0.0  # an unchanged price
    model = LogHAR()
    model.fit(train)  # ln(0 + eps) is finite
    assert np.isfinite(model.coefficients).all()


def test_models_without_daily_part_have_no_epsilon() -> None:
    model = CalibratedVIX()
    model.fit(lognormal_table(1000, -1.0, 0.9, 0.6, seed=6))
    assert model.epsilon == 0.0


# ---------------------------------------------------------------------------
# Subclasses
# ---------------------------------------------------------------------------


def test_subclass_columns_and_coefficient_counts() -> None:
    train = har_table(1000, seed=7)
    for model, n_inputs in [(CalibratedVIX(), 1), (LogHAR(), 3), (HARVIX(), 4)]:
        model.fit(train)
        assert len(model.coefficients) == n_inputs + 1  # plus the intercept


def test_calibrated_vix_recovers_exact_relation() -> None:
    # No noise: ln RV = -1 + 0.9 ln vix_var exactly, so s^2 = 0 and RV_hat = RV.
    train = lognormal_table(1000, -1.0, 0.9, 0.0, seed=8)
    model = CalibratedVIX()
    model.fit(train)
    np.testing.assert_allclose(model.coefficients, [-1.0, 0.9], atol=1e-10)
    assert model.s2 == pytest.approx(0.0, abs=1e-20)
    assert model.predict(train.iloc[[-1]]) == pytest.approx(train[TARGET_COLUMN].iloc[-1])


# ---------------------------------------------------------------------------
# Level HAR
# ---------------------------------------------------------------------------


def test_level_har_recovers_exact_relation_and_floors() -> None:
    train = har_table(1000, seed=9)
    train[TARGET_COLUMN] = 1e-5 + 1.0 * train["rv_1d"] + 2.0 * train["rv_5d"] + train["rv_22d"]
    model = LevelHAR()
    model.fit(train)
    np.testing.assert_allclose(model.coefficients, [1e-5, 1.0, 2.0, 1.0], rtol=1e-6)

    # Force a negative raw forecast: it is raised to the smallest training RV.
    model.coefficients = np.array([-1.0, 0.0, 0.0, 0.0])
    assert model.predict(train.iloc[[-1]]) == pytest.approx(train[TARGET_COLUMN].min())
    assert model.n_floored == 1


# ---------------------------------------------------------------------------
# Error cases and walk-forward integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [CalibratedVIX(), LogHAR(), HARVIX(), LevelHAR()])
def test_predict_before_fit_raises(model) -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        model.predict(har_table(300, seed=10))


def test_non_positive_input_raises() -> None:
    train = lognormal_table(1000, -1.0, 0.9, 0.6, seed=11)
    train.iloc[10, train.columns.get_loc("vix_var")] = 0.0
    with pytest.raises(ValueError, match="positive"):
        CalibratedVIX().fit(train)


def test_too_short_window_raises() -> None:
    with pytest.raises(ValueError, match="too short"):
        CalibratedVIX().fit(lognormal_table(200, -1.0, 0.9, 0.6, seed=12))


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    """Synthetic 2010-2021 feature table built with the real build_feature_table."""
    rng = np.random.default_rng(CFG["seed"])
    idx = pd.bdate_range("2010-01-04", "2021-12-31", name="Date")
    daily = pd.DataFrame(
        {"SPY_Close": 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=len(idx))))}, index=idx
    )
    daily["SPY_ret"] = log_returns(daily["SPY_Close"])
    daily["VIX_Close"] = 20 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(idx))))
    return build_feature_table(daily, CFG)


@pytest.mark.parametrize("model", [CalibratedVIX(), LogHAR(), HARVIX(), LevelHAR()])
def test_runs_through_walk_forward_engine(model, features: pd.DataFrame) -> None:
    result = run_walk_forward(model, features, features["spy_ret"], CFG)
    assert len(result) > 1000  # every forecast accepted (finite, > 0)
    assert (result["model"] == model.name).all()
