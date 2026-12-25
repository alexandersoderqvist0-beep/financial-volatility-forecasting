"""Tests for volforecast.data.preprocessing.

Role in the project
-------------------
Preprocessing produces the table every later step is computed from, so these
tests check the properties the rest of the project relies on:

1. Log returns match a hand calculation.
2. Extra dates in another ticker are reported and dropped.
3. A missing reference date is reported and stops the pipeline (no silent
   two-day returns).
4. Nothing is filled in: NaN stays NaN and the rows are exactly SPY's days.
5. Saving to Parquet and reading back gives the identical table.

All data is small, made up and deterministic.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data.preprocessing import (
    build_daily_table,
    calendar_report,
    development_period,
    log_returns,
)


def make_prices(dates: list[str], closes: list[float]) -> pd.DataFrame:
    """A small OHLCV table. Only Close matters for these tests; the other
    columns are filled with simple values derived from it."""
    close = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1000,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


# Three trading days used as SPY's calendar in most tests.
SPY_DATES = ["2015-01-05", "2015-01-06", "2015-01-07"]


def test_log_returns_match_hand_calculation() -> None:
    close = pd.Series([100.0, 110.0, 99.0])
    r = log_returns(close)
    # Day 1: no previous price -> NaN. Day 2: ln(110/100). Day 3: ln(99/110) = ln(0.9).
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(np.log(1.1))
    assert r.iloc[2] == pytest.approx(np.log(0.9))


def test_extra_date_is_reported_and_dropped() -> None:
    prices = {
        "SPY": make_prices(SPY_DATES, [100, 101, 102]),
        # VIX has a value on 2015-01-08, a day SPY does not have (like a holiday).
        "VIX": make_prices([*SPY_DATES, "2015-01-08"], [15, 16, 17, 18]),
    }
    report = calendar_report(prices, reference="SPY")
    assert report.to_dict("records") == [
        {"ticker": "VIX", "date": pd.Timestamp("2015-01-08"), "issue": "extra"}
    ]

    table = build_daily_table(prices, reference="SPY", return_tickers=["SPY"])
    assert list(table.index) == list(pd.DatetimeIndex(SPY_DATES))  # extra day gone


def test_missing_date_is_reported_and_raises() -> None:
    prices = {
        "SPY": make_prices(SPY_DATES, [100, 101, 102]),
        # QQQ lacks 2015-01-06, a SPY trading day.
        "QQQ": make_prices(["2015-01-05", "2015-01-07"], [50, 52]),
    }
    report = calendar_report(prices, reference="SPY")
    assert report.to_dict("records") == [
        {"ticker": "QQQ", "date": pd.Timestamp("2015-01-06"), "issue": "missing"}
    ]

    # Joining anyway would turn SPY's 2015-01-07 return into a two-day return,
    # so the pipeline must stop instead.
    with pytest.raises(ValueError, match="missing"):
        build_daily_table(prices, reference="SPY", return_tickers=["SPY", "QQQ"])


def test_nothing_is_filled_in() -> None:
    spy = make_prices(SPY_DATES, [100, 101, 102])
    qqq = make_prices(SPY_DATES, [50, np.nan, 52])  # a missing Close on day 2
    table = build_daily_table({"SPY": spy, "QQQ": qqq}, "SPY", return_tickers=["SPY", "QQQ"])

    # The NaN stays NaN (no forward fill with the previous day's 50) ...
    assert np.isnan(table.loc["2015-01-06", "QQQ_Close"])
    # ... so both returns that need it are NaN too, instead of a fake 0 return.
    assert np.isnan(table.loc["2015-01-06", "QQQ_ret"])
    assert np.isnan(table.loc["2015-01-07", "QQQ_ret"])
    # The rows are exactly SPY's trading days, and SPY's prices are untouched.
    assert list(table.index) == list(pd.DatetimeIndex(SPY_DATES))
    assert list(table["SPY_Close"]) == [100, 101, 102]


def test_column_layout() -> None:
    prices = {
        "SPY": make_prices(SPY_DATES, [100, 101, 102]),
        "VIX": make_prices(SPY_DATES, [15, 16, 17]),
    }
    table = build_daily_table(prices, "SPY", return_tickers=["SPY"])
    # Prices for every ticker, a return only for the listed ETF (not VIX).
    assert list(table.columns) == [
        "SPY_Open", "SPY_High", "SPY_Low", "SPY_Close", "SPY_Volume",
        "VIX_Open", "VIX_High", "VIX_Low", "VIX_Close", "VIX_Volume",
        "SPY_ret",
    ]  # fmt: skip


def test_parquet_round_trip(tmp_path: Path) -> None:
    prices = {"SPY": make_prices(SPY_DATES, [100, 101, 102])}
    table = build_daily_table(prices, "SPY", return_tickers=["SPY"])
    path = tmp_path / "daily.parquet"
    table.to_parquet(path)
    # check_freq=False: a "frequency" label on the date index is not stored in
    # Parquet and is irrelevant here; dates and values must be identical.
    pd.testing.assert_frame_equal(pd.read_parquet(path), table, check_freq=False)


def test_development_period_stops_at_validation_end() -> None:
    dates = ["2019-12-30", "2019-12-31", "2020-01-02", "2020-01-03"]
    df = make_prices(dates, [100, 101, 102, 103])
    cfg = {"split": {"validation_end": "2019-12-31"}}
    dev = development_period(df, cfg)
    # 2019-12-31 itself is kept; nothing from 2020 (the test period) remains.
    assert list(dev.index) == list(pd.DatetimeIndex(["2019-12-30", "2019-12-31"]))
