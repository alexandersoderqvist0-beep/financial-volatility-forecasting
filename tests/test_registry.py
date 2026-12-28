"""Tests for volforecast.models.registry (the benchmark suite).

Checks:
1. Nine models with unique names, all following the ForecastModel contract.
2. Settings are read from the config.
3. Reproducibility: running the whole suite twice on the same synthetic data
   gives identical metrics tables (everything is deterministic).
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.data.preprocessing import log_returns
from volforecast.evaluation.metrics import metrics_table
from volforecast.evaluation.walk_forward import run_walk_forward
from volforecast.features.build import build_feature_table
from volforecast.models.base import ForecastModel
from volforecast.models.registry import benchmark_suite
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


def test_nine_models_with_unique_names() -> None:
    suite = benchmark_suite(CFG)
    names = [m.name for m in suite]
    assert len(suite) == 9
    assert len(set(names)) == 9
    assert all(isinstance(m, ForecastModel) for m in suite)
    assert names[:8] == [
        "B0 naive constant",
        "B1 historical vol",
        "B2 EWMA",
        "B3 GARCH(1,1)",
        "B4 VIX raw",
        "B5 VIX calibrated",
        "B6 log-HAR",
        "B7 HAR+VIX",
    ]


def test_settings_come_from_config() -> None:
    cfg = copy.deepcopy(CFG)
    cfg["target"]["horizon"] = 10
    cfg["features"]["har_epsilon_kappa"] = 0.05
    cfg["walk_forward"]["inner_validation_size"] = 100
    suite = {m.name: m for m in benchmark_suite(cfg)}
    assert suite["B1 historical vol"].horizon == 10
    assert suite["B3 GARCH(1,1)"].horizon == 10
    assert suite["B6 log-HAR"].epsilon_kappa == 0.05
    assert suite["B7 HAR+VIX"].inner_size == 100


def test_fresh_instances_every_call() -> None:
    # Fitted state must never leak from one run into the next.
    first, second = benchmark_suite(CFG), benchmark_suite(CFG)
    assert all(a is not b for a, b in zip(first, second, strict=True))


def simulate_garch_returns(n: int, rng: np.random.Generator) -> np.ndarray:
    """Daily returns with volatility clustering: r[t] = sigma[t] * z[t] and
    sigma2[t+1] = omega + alpha * r[t]**2 + beta * sigma2[t] (SPY-like parameters).

    GARCH needs data with clustering to be estimated reliably. With constant
    variance the true alpha is 0, on the edge of the allowed region, where the
    likelihood is almost flat and the optimizer's result can differ between
    machines (this made the test fail once on CI, PR #19).
    """
    omega, alpha, beta = 2e-6, 0.08, 0.90  # long-run variance 1e-4 (1 % per day)
    r = np.empty(n)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(sigma2) * rng.standard_normal()
        sigma2 = omega + alpha * r[t] ** 2 + beta * sigma2
    return r


def synthetic_features() -> pd.DataFrame:
    rng = np.random.default_rng(CFG["seed"])
    idx = pd.bdate_range("2010-01-04", "2021-12-31", name="Date")
    returns = simulate_garch_returns(len(idx), rng)
    daily = pd.DataFrame({"SPY_Close": 100 * np.exp(np.cumsum(returns))}, index=idx)
    daily["SPY_ret"] = log_returns(daily["SPY_Close"])
    daily["VIX_Close"] = 20 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(idx))))
    return build_feature_table(daily, CFG)


def run_suite(features: pd.DataFrame) -> pd.DataFrame:
    results = [
        run_walk_forward(model, features, features["spy_ret"], CFG)
        for model in benchmark_suite(CFG)
    ]
    return metrics_table(pd.concat(results), horizon=5)


def test_suite_is_reproducible() -> None:
    features = synthetic_features()
    first = run_suite(features)
    second = run_suite(features)
    assert len(first) == 9
    pd.testing.assert_frame_equal(first, second)
