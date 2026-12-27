"""Tests for volforecast.evaluation.walk_forward (test 10.3 in the project plan).

Role in the project
-------------------
Every result of the study comes out of the walk-forward engine, so these tests
check the rules that make the results honest: the purge, the burn-in, the
expanding window, the retraining schedule, that `history` never reaches past
the forecast day or contains the target, and that the test period is locked.

The main tool is a SPY MODEL: it makes no real forecasts, it only records what
the engine shows it (the dates in every training set, the last date and the
columns of every history). The tests then inspect those records.

Data is synthetic (a seeded random walk over 2010-2021, so the test-period
lock can be tried) and the dates of the split come from the real config.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.evaluation.walk_forward import inner_validation_split, run_walk_forward
from volforecast.models.base import TARGET_COLUMN, ForecastModel
from volforecast.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
BURN_IN = CFG["split"]["burn_in_days"]  # 63
PURGE = CFG["walk_forward"]["purge"]  # 5
REFIT_EVERY = CFG["walk_forward"]["refit_every"]  # 21
VALIDATION_END = pd.Timestamp(CFG["split"]["validation_end"])  # 2019-12-31
TEST_START = pd.Timestamp(CFG["split"]["test_start"])  # 2020-01-01


def make_data() -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic features and SPY returns on business days 2010-2021."""
    index = pd.bdate_range("2010-01-04", "2021-12-31", name="Date")
    rng = np.random.default_rng(CFG["seed"])
    returns = pd.Series(rng.normal(0.0, 0.01, size=len(index)), index=index, name="SPY_ret")
    features = pd.DataFrame({"SPY_ret": returns, "other": rng.normal(size=len(index))}, index=index)
    return features, returns


class SpyModel(ForecastModel):
    """Records what the engine shows it; always forecasts the same small variance."""

    name = "spy"

    def __init__(self):
        self.train_sets = []  # the DatetimeIndex of every training set, in order
        self.histories = []  # (last date, column names) of every history, in order

    def fit(self, train):
        self.train_sets.append(train.index)

    def predict(self, history):
        self.histories.append((history.index[-1], list(history.columns)))
        return 1e-4


class TrailingVarianceModel(ForecastModel):
    """A causal model whose forecast depends on the data:
    half the training-mean RV + half of 5 x the mean r^2 of the last 22 days."""

    name = "trailing variance"

    def fit(self, train):
        self.mean_rv = train[TARGET_COLUMN].mean()

    def predict(self, history):
        recent = 5 * (history["SPY_ret"].iloc[-22:] ** 2).mean()
        return float(0.5 * self.mean_rv + 0.5 * recent)


@pytest.fixture(scope="module")
def spy_run():
    """Run the spy model once through the validation period (shared by several tests)."""
    features, returns = make_data()
    spy = SpyModel()
    result = run_walk_forward(spy, features, returns, CFG)
    return spy, result, features.index


def test_purge_every_training_row_was_known_at_refit(spy_run) -> None:
    spy, result, index = spy_run
    refit_dates = result["refit_date"].unique()
    assert len(refit_dates) == len(spy.train_sets)
    for refit_date, train_dates in zip(refit_dates, spy.train_sets, strict=True):
        t = index.get_loc(refit_date)
        last = index.get_loc(train_dates[-1])
        # s + 5 <= t for every training row, and the last one is exactly t - 5.
        assert last + PURGE == t


def test_burn_in_and_expanding_window(spy_run) -> None:
    spy, _, index = spy_run
    starts = [index.get_loc(dates[0]) for dates in spy.train_sets]
    ends = [index.get_loc(dates[-1]) for dates in spy.train_sets]
    assert all(s == BURN_IN for s in starts)  # always starts after the burn-in
    assert all(b > a for a, b in zip(ends, ends[1:], strict=False))  # the window only grows


def test_history_ends_at_forecast_day_and_has_no_target(spy_run) -> None:
    spy, result, _ = spy_run
    last_dates = [last for last, _ in spy.histories]
    assert last_dates == list(result.index)  # history for day t ends exactly at t
    assert all(TARGET_COLUMN not in columns for _, columns in spy.histories)


def test_refit_schedule(spy_run) -> None:
    _, result, _ = spy_run
    origins = list(result.index)
    expected_refits = origins[::REFIT_EVERY]  # first forecast day, then every 21st
    assert list(result["refit_date"].unique()) == expected_refits


def test_forecast_days_are_unique_in_validation_and_have_outcomes(spy_run) -> None:
    _, result, index = spy_run
    assert result.index.is_unique
    assert result.index[0] == index[index >= pd.Timestamp(CFG["split"]["validation_start"])][0]
    # The last forecast day is 5 trading days before validation_end: its outcome
    # r[t+1..t+5] still lies inside the development period.
    last_dev_position = index.get_loc(index[index <= VALIDATION_END][-1])
    assert index.get_loc(result.index[-1]) == last_dev_position - PURGE
    assert result["actual"].notna().all()


def test_model_never_sees_the_test_period(spy_run) -> None:
    spy, _, _ = spy_run
    assert max(dates[-1] for dates in spy.train_sets) <= VALIDATION_END
    assert max(last for last, _ in spy.histories) <= VALIDATION_END


def test_changing_test_period_data_changes_nothing() -> None:
    # The strongest check: replace every return and feature after 2019 with
    # absurd values. If nothing from the test period reaches the validation run
    # (neither inputs nor outcomes), the results must be IDENTICAL.
    features, returns = make_data()
    original = run_walk_forward(TrailingVarianceModel(), features, returns, CFG)

    after = returns.index > VALIDATION_END
    returns_changed = returns.copy()
    returns_changed[after] = 0.5
    features_changed = features.copy()
    features_changed.loc[after, :] = 99.0
    changed = run_walk_forward(TrailingVarianceModel(), features_changed, returns_changed, CFG)

    pd.testing.assert_frame_equal(original, changed)


def test_test_period_needs_explicit_flag() -> None:
    features, returns = make_data()
    result = run_walk_forward(SpyModel(), features, returns, CFG, allow_test_period=True)
    assert result.index[0] == features.index[features.index >= TEST_START][0]


@pytest.mark.parametrize("bad_forecast", [np.nan, -1e-4, 0.0])
def test_invalid_forecast_raises(bad_forecast: float) -> None:
    class BadModel(ForecastModel):
        name = "bad"

        def fit(self, train):
            pass

        def predict(self, history):
            return bad_forecast

    features, returns = make_data()
    with pytest.raises(ValueError, match="invalid forecast"):
        run_walk_forward(BadModel(), features, returns, CFG)


def test_inner_validation_split_sizes_and_gap() -> None:
    train = pd.DataFrame({"x": range(1000)})
    inner_train, inner_val = inner_validation_split(train, size=252, purge=PURGE)
    assert len(inner_val) == 252
    assert inner_val.index[0] == 1000 - 252  # the last 252 rows
    # Same purge rule one level down: last inner-train row + 5 = first inner-validation row.
    assert inner_train.index[-1] + PURGE == inner_val.index[0]
