"""Tests for volforecast.models.garch (test 10.6 in the project plan).

Checks:
1. Test 10.6a: the closed-form 5-step sum equals the iterated expectation
       E[sigma2[k+1]] = omega + phi * E[sigma2[k]].
2. Test 10.6b: the forecast converges to the unconditional variance, from
   above and from below.
3. Our filter and forecast equal `arch`'s own conditional variance and
   forecast for the same data and parameters (timing and the 100**2 scale).
4. Estimation recovers known parameters on simulated GARCH data.
5. Error cases, and a run through the walk-forward engine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from volforecast.evaluation.walk_forward import run_walk_forward
from volforecast.models.garch import (
    SCALE,
    GARCHModel,
    garch_filter,
    multi_step_forecast,
    unconditional_variance,
)
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")

# Typical daily SPY-like parameters: sigma2_bar = 2e-6 / (1 - 0.98) = 1e-4 (1 % per day).
OMEGA, ALPHA, BETA = 2e-6, 0.08, 0.90
PARAMS = {"omega": OMEGA, "alpha": ALPHA, "beta": BETA}


def simulate_garch(n: int, seed: int) -> np.ndarray:
    """Simulate r[t] = sigma[t] * z[t] with the GARCH(1,1) recursion and PARAMS."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    r = np.empty(n)
    sigma2 = OMEGA / (1 - ALPHA - BETA)  # start at the long-run level
    for t in range(n):
        r[t] = np.sqrt(sigma2) * z[t]
        sigma2 = OMEGA + ALPHA * r[t] ** 2 + BETA * sigma2
    return r


# ---------------------------------------------------------------------------
# Test 10.6: closed form and convergence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigma2_next", [0.5e-4, 1e-4, 4e-4])
def test_closed_form_equals_iterated_expectation(sigma2_next: float) -> None:
    # Iterate the expectation one day at a time and add up five days.
    expected_k = sigma2_next  # E[sigma2[t+1]] is known at t
    total = 0.0
    for _ in range(5):
        total += expected_k
        expected_k = OMEGA + (ALPHA + BETA) * expected_k  # E[sigma2[t+k+1]]
    assert multi_step_forecast(sigma2_next, horizon=5, **PARAMS) == pytest.approx(total, rel=1e-12)


def test_forecast_converges_to_unconditional_variance() -> None:
    sigma2_bar = unconditional_variance(**PARAMS)
    assert sigma2_bar == pytest.approx(1e-4)
    for start in [0.25e-4, 9e-4]:  # below and above the long-run level
        # The k-step forecast E[sigma2[t+k]] is the difference between the sums
        # over k and k-1 days. Far ahead (k = 1000, phi**999 ~ 1e-9) it must
        # equal sigma2_bar: the forecast forgets today's level.
        k_step = multi_step_forecast(start, horizon=1000, **PARAMS) - multi_step_forecast(
            start, horizon=999, **PARAMS
        )
        assert k_step == pytest.approx(sigma2_bar, rel=1e-6)
    # Over 5 days the forecast lies between 5 * sigma2_next and 5 * sigma2_bar.
    high = multi_step_forecast(9e-4, horizon=5, **PARAMS)
    assert 5 * sigma2_bar < high < 5 * 9e-4
    low = multi_step_forecast(0.25e-4, horizon=5, **PARAMS)
    assert 5 * 0.25e-4 < low < 5 * sigma2_bar


def test_forecast_at_long_run_level_is_flat() -> None:
    sigma2_bar = unconditional_variance(**PARAMS)
    assert multi_step_forecast(sigma2_bar, horizon=5, **PARAMS) == pytest.approx(5 * sigma2_bar)


# ---------------------------------------------------------------------------
# Our filter against arch
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def arch_fit():
    """Simulated returns and arch's fit on them (in percent, as in the model)."""
    r = simulate_garch(3000, seed=CFG["seed"])
    result = arch_model(SCALE * r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal").fit(
        disp="off"
    )
    params = {
        "omega": float(result.params["omega"]) / SCALE**2,
        "alpha": float(result.params["alpha[1]"]),
        "beta": float(result.params["beta[1]"]),
    }
    return r, result, params


def test_filter_equals_arch_conditional_variance(arch_fit) -> None:
    r, result, params = arch_fit
    ours = garch_filter(r, **params)  # ours[s] = sigma2[s+1]
    # arch's conditional_volatility[s] is sigma[s], the volatility OF r[s].
    arch_sigma2 = (result.conditional_volatility / SCALE) ** 2
    # So ours[s-1] and arch_sigma2[s] are the same quantity. The starting values
    # differ (sigma2_bar vs arch's backcast), so compare after 500 days, when the
    # start has weight beta**500 ~ 1e-23.
    np.testing.assert_allclose(ours[499:-1], arch_sigma2[500:], rtol=1e-8)


def test_five_step_forecast_equals_arch_forecast(arch_fit) -> None:
    r, result, params = arch_fit
    ours = multi_step_forecast(garch_filter(r, **params)[-1], horizon=5, **params)
    arch_sum = result.forecast(horizon=5, reindex=False).variance.iloc[-1].sum() / SCALE**2
    assert ours == pytest.approx(arch_sum, rel=1e-8)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def test_fit_recovers_known_parameters() -> None:
    r = simulate_garch(3000, seed=CFG["seed"])
    train = pd.DataFrame({"spy_ret": r}, index=pd.bdate_range("2010-01-04", periods=3000))
    model = GARCHModel()
    model.fit(train)
    # Standard errors with 3000 days are about 0.01-0.02 for alpha and beta.
    assert model.params["alpha"] == pytest.approx(ALPHA, abs=0.04)
    assert model.params["beta"] == pytest.approx(BETA, abs=0.05)
    sigma2_bar = unconditional_variance(**model.params)
    assert sigma2_bar == pytest.approx(1e-4, rel=0.3)


def test_fit_skips_nan_first_return() -> None:
    r = simulate_garch(1000, seed=1)
    r[0] = np.nan  # as in real data
    train = pd.DataFrame({"spy_ret": r}, index=pd.bdate_range("2010-01-04", periods=1000))
    model = GARCHModel()
    model.fit(train)
    assert model.predict(train) > 0


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_non_stationary_parameters_raise() -> None:
    with pytest.raises(ValueError, match="not stationary"):
        unconditional_variance(omega=1e-6, alpha=0.1, beta=0.9)


def test_predict_before_fit_raises() -> None:
    history = pd.DataFrame({"spy_ret": [0.01, 0.02]})
    with pytest.raises(RuntimeError, match="before fit"):
        GARCHModel().predict(history)


def test_nan_inside_returns_raises() -> None:
    model = GARCHModel()
    model.params = dict(PARAMS)
    with pytest.raises(ValueError, match="NaN"):
        model.predict(pd.DataFrame({"spy_ret": [np.nan, 0.01, np.nan, 0.02]}))


# ---------------------------------------------------------------------------
# Walk-forward integration
# ---------------------------------------------------------------------------


def test_runs_through_walk_forward_engine() -> None:
    index = pd.bdate_range("2010-01-04", "2021-12-31", name="Date")
    r = pd.Series(simulate_garch(len(index), seed=CFG["seed"]), index=index)
    r.iloc[0] = np.nan  # as in real data
    features = pd.DataFrame({"spy_ret": r})

    result = run_walk_forward(GARCHModel(), features, r, CFG)

    assert len(result) > 1000  # the engine accepted every forecast (finite, > 0)
    # On data simulated from the model, the average 5-day forecast should be
    # close to 5 * sigma2_bar = 5e-4.
    assert result["forecast"].mean() == pytest.approx(5e-4, rel=0.3)
