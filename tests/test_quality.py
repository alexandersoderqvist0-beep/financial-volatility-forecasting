"""Tests for volforecast.data.quality (test 10.11 in the project plan).

Role in the project
-------------------
The quality checks are only useful if they (a) stay silent on correct data and
(b) catch each kind of error. The strategy:

1. Build a small, perfectly valid price table.
2. Check that it produces an EMPTY report.
3. For each check, plant exactly ONE error in a copy of the table and verify
   that exactly that check flags exactly the expected row(s), and nothing else.

All data is made up and deterministic (no randomness, no network).
"""

import numpy as np
import pandas as pd

from volforecast.data.quality import quality_report

THRESHOLD = 0.25  # same value as quality.max_abs_return in the config


def make_clean_prices(n: int = 10) -> pd.DataFrame:
    """A valid price table with n business days.

    Construction (chosen so every rule holds with a clear margin):
    - Close rises 1 % per day:   C_t = 100 * 1.01**t
    - Open slightly below Close: O_t = 0.999 * C_t       -> max(O, C) = C, min(O, C) = O
    - High 1 % above Close:      H_t = 1.01 * C_t        -> H > max(O, C)
    - Low 1 % below Open:        L_t = 0.99 * O_t        -> L < min(O, C)
    Daily log return = ln(1.01) ~ 0.01, far below the 0.25 threshold.
    """
    dates = pd.bdate_range("2015-01-05", periods=n, name="Date")  # business days
    close = 100 * 1.01 ** np.arange(n)
    open_ = 0.999 * close
    return pd.DataFrame(
        {
            "Open": open_,
            "High": 1.01 * close,
            "Low": 0.99 * open_,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=dates,
    )


def report_for(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full quality report on a single made-up ticker."""
    return quality_report({"TEST": df}, max_abs_return=THRESHOLD)


def test_clean_data_gives_empty_report() -> None:
    assert report_for(make_clean_prices()).empty


def test_missing_value_is_flagged() -> None:
    df = make_clean_prices()
    df.iloc[7, df.columns.get_loc("Close")] = np.nan  # row 7: Close missing
    report = report_for(df)
    assert list(report["check"]) == ["missing_value"]
    assert report["date"].iloc[0] == df.index[7]


def test_duplicate_date_is_flagged() -> None:
    df = make_clean_prices()
    # Insert a second copy of row 3 right after it (same date twice).
    df = pd.concat([df.iloc[:4], df.iloc[[3]], df.iloc[4:]])
    report = report_for(df)
    # keep=False -> both copies are reported, and no other check fires.
    assert list(report["check"]) == ["duplicate_date", "duplicate_date"]
    assert (report["date"] == df.index[3]).all()


def test_unsorted_date_is_flagged() -> None:
    df = make_clean_prices()
    # Swap the dates of rows 4 and 5, so row 5's date is earlier than row 4's.
    dates = df.index.to_list()
    dates[4], dates[5] = dates[5], dates[4]
    df.index = pd.DatetimeIndex(dates, name="Date")
    report = report_for(df)
    assert list(report["check"]) == ["unsorted_date"]
    assert report["date"].iloc[0] == df.index[5]


def test_high_below_close_is_flagged() -> None:
    df = make_clean_prices()
    df.iloc[6, df.columns.get_loc("High")] = 0.98 * df["Close"].iloc[6]  # H < C
    report = report_for(df)
    assert list(report["check"]) == ["high_below_open_close"]
    assert report["date"].iloc[0] == df.index[6]


def test_low_above_open_is_flagged() -> None:
    df = make_clean_prices()
    df.iloc[2, df.columns.get_loc("Low")] = 1.0001 * df["Open"].iloc[2]  # L > O = min(O, C)
    report = report_for(df)
    assert list(report["check"]) == ["low_above_open_close"]
    assert report["date"].iloc[0] == df.index[2]


def test_nonpositive_price_is_flagged() -> None:
    df = make_clean_prices()
    df.iloc[5, df.columns.get_loc("Low")] = -1.0  # negative price
    report = report_for(df)
    assert list(report["check"]) == ["nonpositive_price"]
    assert report["date"].iloc[0] == df.index[5]


def test_large_return_is_flagged_once() -> None:
    df = make_clean_prices()
    # Multiply ALL prices from row 8 onwards by 1.30: a level shift, like a
    # wrongly adjusted split. Only the return INTO row 8 is large
    # (ln(1.01 * 1.30) ~ 0.27 > 0.25); the rows after it move 1 % as before.
    df.iloc[8:, :4] *= 1.30
    report = report_for(df)
    assert list(report["check"]) == ["large_return"]
    assert report["date"].iloc[0] == df.index[8]


def test_float_rounding_in_high_is_not_flagged() -> None:
    df = make_clean_prices()
    # Make High one floating-point step below Close on row 4 (as rounding in
    # the price adjustment can do when the Close was the day's high).
    # np.nextafter(x, 0) = the closest float to x in the direction of 0.
    df.iloc[4, df.columns.get_loc("High")] = np.nextafter(df["Close"].iloc[4], 0)
    assert report_for(df).empty


def test_large_return_threshold_boundary() -> None:
    # Level shifts chosen so the log return into row 5 is ln(1.01) + jump,
    # just below and just above the 0.25 threshold.
    below = make_clean_prices()
    below.iloc[5:, :4] *= np.exp(0.235)  # return ~ 0.010 + 0.235 = 0.245
    assert report_for(below).empty

    above = make_clean_prices()
    above.iloc[5:, :4] *= np.exp(0.245)  # return ~ 0.010 + 0.245 = 0.255
    assert list(report_for(above)["check"]) == ["large_return"]
