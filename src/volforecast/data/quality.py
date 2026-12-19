"""Data quality checks for raw daily price data.

Role in the project
-------------------
Second step of the data pipeline:

    download -> quality checks (this file) -> preprocessing -> EDA -> features -> models

Each check looks for rows that are physically impossible or suspicious, for
example a daily High below the Close. Errors like these would flow straight
into the returns, and from there into our target (realized variance = a sum of
squared returns) and every feature.

The checks NEVER change the data. They only REPORT what they find, as a table
with one row per finding. A human then decides what to do with each finding,
and the decision is logged in docs/DECISIONS.md. Silent automatic "cleaning"
would hide problems: deleting a row also deletes a return from the target,
which is a change to the data nobody decided on.

How the checks are built
------------------------
Every check is a small function that takes one ticker's price table and
returns a True/False marker per row (a boolean Series): True = "this row
fails the check". `quality_report` runs all checks on all tickers and collects
the flagged rows.
"""

import numpy as np
import pandas as pd

# The price columns the checks look at (Volume is not a price).
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

# Relative tolerance for the High/Low checks. Adjusted prices are raw prices
# multiplied by an adjustment factor (e.g. 0.987654...). If the Close was the
# day's high (H == C), rounding in that multiplication can make H a hair
# smaller than C, e.g. 101.99999999999999 vs 102.0. That is not a data error.
# 1e-9 is a billion times smaller than any real price discrepancy, so no real
# error can hide inside it.
REL_TOL = 1e-9


def check_missing(df: pd.DataFrame) -> pd.Series:
    """Flag rows where any of Open, High, Low, Close is missing (NaN).

    Why this check is needed: any comparison with NaN is False in Python, so a
    missing price would slip through every other check. A missing Close also
    makes two returns undefined (the day itself and the day after).
    """
    # .isna() marks each missing cell; .any(axis=1) asks "is ANY cell in this row missing?"
    return df[PRICE_COLUMNS].isna().any(axis=1)


def check_duplicate_dates(df: pd.DataFrame) -> pd.Series:
    """Flag every row whose date appears more than once.

    A duplicated day would either give a fake zero return or count the same
    day twice in the realized variance.
    """
    # keep=False marks ALL copies of a duplicated date, not just the second one,
    # so a human sees every version of the row.
    return pd.Series(df.index.duplicated(keep=False), index=df.index)


def check_unsorted(df: pd.DataFrame) -> pd.Series:
    """Flag rows whose date is EARLIER than the date of the row above it.

    Returns are computed from consecutive rows, r_t = ln(C_t / C_{t-1}), which
    assumes row t-1 is the previous trading day. Equal dates are not flagged
    here; `check_duplicate_dates` handles those.
    """
    dates = df.index.to_series()
    # .diff() = date in this row minus date in the row above (first row: NaT,
    # "not a time", which compares as False). A negative difference means the
    # date went backwards.
    return dates.diff() < pd.Timedelta(0)


def check_high(df: pd.DataFrame) -> pd.Series:
    """Flag rows that break  High >= max(Open, Close).

    The day's highest price cannot be below the opening or closing price.
    Tolerance: High is allowed to be below max(Open, Close) by REL_TOL in
    relative terms (floating-point rounding, see REL_TOL).
    """
    top = df[["Open", "Close"]].max(axis=1)  # max(Open, Close) per row
    return df["High"] < top * (1 - REL_TOL)


def check_low(df: pd.DataFrame) -> pd.Series:
    """Flag rows that break  Low <= min(Open, Close).

    The day's lowest price cannot be above the opening or closing price.
    Together with `check_high` this also guarantees High >= Low.
    """
    bottom = df[["Open", "Close"]].min(axis=1)  # min(Open, Close) per row
    return df["Low"] > bottom * (1 + REL_TOL)


def check_nonpositive(df: pd.DataFrame) -> pd.Series:
    """Flag rows where any price is zero or negative.

    The log return ln(P_t / P_{t-1}) is undefined unless both prices are > 0.
    """
    return (df[PRICE_COLUMNS] <= 0).any(axis=1)


def check_large_return(df: pd.DataFrame, max_abs_return: float) -> pd.Series:
    """Flag rows where the daily log return of the Close exceeds a threshold.

    Formula:  r_t = ln(C_t / C_{t-1}),  flag if |r_t| > max_abs_return.

    A move of more than 25 % in one day is extremely rare for broad ETFs and
    often signals a data error (e.g. a wrongly adjusted split). It can be real,
    though (and for VIX, which is an index of expected volatility rather than a
    price, large daily moves happen), so flagged rows are reviewed by hand.

    Parameters
    ----------
    df : pd.DataFrame
        One ticker's price table.
    max_abs_return : float
        Threshold for |r_t|, from the config (quality.max_abs_return).
    """
    close = df["Close"]
    # np.errstate silences NumPy's warnings for log of zero/negative numbers;
    # those rows get NaN here and are already caught by `check_nonpositive`.
    with np.errstate(divide="ignore", invalid="ignore"):
        # close.shift(1) moves the Close column one row down, so on row t it
        # holds C_{t-1}. The first row has no previous day and gets NaN.
        r = np.log(close / close.shift(1))
    # NaN > threshold is False, so the first row (and rows next to missing
    # prices) are never flagged by this check.
    return r.abs() > max_abs_return


def quality_report(prices: dict[str, pd.DataFrame], max_abs_return: float) -> pd.DataFrame:
    """Run every check on every ticker and collect the flagged rows in one table.

    Parameters
    ----------
    prices : dict[str, pd.DataFrame]
        Maps ticker -> raw price table (as returned by `read_raw`).
    max_abs_return : float
        Threshold for `check_large_return`.

    Returns
    -------
    pd.DataFrame
        One row per (ticker, date, failed check), with the row's prices so a
        human can judge it. Columns: ticker, date, check, Open, High, Low, Close.
        An empty table means no problems were found.
    """
    findings = []
    for ticker, df in prices.items():
        # Name of each check -> its True/False marker for this ticker.
        checks = {
            "missing_value": check_missing(df),
            "duplicate_date": check_duplicate_dates(df),
            "unsorted_date": check_unsorted(df),
            "high_below_open_close": check_high(df),
            "low_above_open_close": check_low(df),
            "nonpositive_price": check_nonpositive(df),
            "large_return": check_large_return(df, max_abs_return),
        }
        for name, flagged in checks.items():
            # .to_numpy() selects rows by POSITION. (Selecting with the Series
            # itself would match by date, which is ambiguous when a date is
            # duplicated.)
            bad_rows = df[flagged.to_numpy()]
            for date, row in bad_rows.iterrows():
                findings.append(
                    {"ticker": ticker, "date": date, "check": name}
                    | {col: row[col] for col in PRICE_COLUMNS}  # add the prices
                )

    columns = ["ticker", "date", "check", *PRICE_COLUMNS]
    # Passing `columns` makes an empty report still have the right columns.
    return pd.DataFrame(findings, columns=columns)
