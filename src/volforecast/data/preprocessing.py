"""Put all tickers on one common trading calendar and compute daily log returns.

Role in the project
-------------------
Third step of the data pipeline:

    download -> quality checks -> preprocessing (this file) -> EDA -> features -> models

Input: one raw price table per ticker (SPY, QQQ, IWM, TLT, GLD, VIX).
Output: ONE wide table, indexed by SPY's trading days, with every ticker's
prices and the daily log returns of the ETFs. The EDA (phase 1) and all
features (phase 2) are computed from this table.

Why SPY's calendar is the reference
-----------------------------------
SPY is what we forecast: the target RV[t] = r[t+1]**2 + ... + r[t+5]**2 is a
sum over SPY's trading days. Every other ticker must therefore be put onto
exactly those days.

- EXTRA dates (in a ticker but not in SPY), e.g. VIX values on US market
  holidays: SPY does not trade then, so these rows are dropped (and reported).
- MISSING dates (in SPY but not in a ticker): we STOP with an error.
  Reason: suppose QQQ lacked day d. A plain inner join would drop day d for
  ALL tickers, including SPY. SPY's return on day d+1 would then be computed
  across the gap,  ln(C[d+1] / C[d-1]) = r[d] + r[d+1],  a TWO-day return
  posing as a one-day return. Its square would enter the target with roughly
  double the variance it should have, and nothing would show it. A human must
  decide what to do instead (decision logged in docs/DECISIONS.md).

No forward filling
------------------
Missing values stay missing (NaN). Filling a gap with the previous day's price
would create a fake zero return, i.e. a fake calm day.
"""

import numpy as np
import pandas as pd


def calendar_report(prices: dict[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """List every date where a ticker's calendar differs from the reference ticker's.

    Parameters
    ----------
    prices : dict[str, pd.DataFrame]
        Maps ticker name -> raw price table indexed by date.
    reference : str
        Name of the reference ticker (SPY).

    Returns
    -------
    pd.DataFrame
        Columns: ticker, date, issue. issue is "extra" (date only in the ticker)
        or "missing" (date in the reference but not in the ticker).
        An empty table means all calendars match.
    """
    ref_dates = prices[reference].index
    rows = []
    for ticker, df in prices.items():
        # Index.difference(other) = dates in the first index that are not in `other`.
        for date in df.index.difference(ref_dates):
            rows.append({"ticker": ticker, "date": date, "issue": "extra"})
        for date in ref_dates.difference(df.index):
            rows.append({"ticker": ticker, "date": date, "issue": "missing"})
    return pd.DataFrame(rows, columns=["ticker", "date", "issue"])


def align_to_reference(prices: dict[str, pd.DataFrame], reference: str) -> dict[str, pd.DataFrame]:
    """Put every ticker on the reference ticker's dates.

    Extra dates are dropped. A missing date raises an error (see module
    docstring for why a missing date must never be joined away silently).

    Returns
    -------
    dict[str, pd.DataFrame]
        Same tickers, each now indexed by exactly the reference dates, in order.
    """
    report = calendar_report(prices, reference)
    missing = report[report["issue"] == "missing"]
    if not missing.empty:
        raise ValueError(
            f"{len(missing)} reference trading day(s) are missing in other tickers; "
            f"resolve them before joining:\n{missing.to_string(index=False)}"
        )

    ref_dates = prices[reference].index
    # .reindex(ref_dates) returns the rows for exactly these dates, in this
    # order. Extra dates are thereby dropped. reindex does NOT fill anything:
    # a date without data would become NaN, never a copied value (and we
    # already know no date is missing).
    return {ticker: df.reindex(ref_dates) for ticker, df in prices.items()}


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns of a price series.

    Formula:  r_t = ln(C_t / C_{t-1})

    Log returns add up over time: r[t+1] + ... + r[t+5] = ln(C[t+5] / C[t]).
    That is why a 5-day variance can be written as a sum of daily squared
    returns. For small moves r is almost the percentage return R:
    ln(1 + R) ~ R - R**2 / 2, e.g. +1 % gives r = 0.00995.

    The first row has no previous day and gets NaN.
    """
    # close.shift(1) moves the series one row down, so row t holds C_{t-1}.
    return np.log(close / close.shift(1))


def build_daily_table(
    prices: dict[str, pd.DataFrame], reference: str, return_tickers: list[str]
) -> pd.DataFrame:
    """Build the wide daily table used by the EDA and all later features.

    Steps: align every ticker to the reference calendar, prefix the columns
    with the ticker name, put everything side by side, and add log returns.

    Parameters
    ----------
    prices : dict[str, pd.DataFrame]
        Maps ticker name (e.g. "SPY", "VIX") -> raw price table.
    reference : str
        Reference ticker whose trading days define the rows (SPY).
    return_tickers : list[str]
        Tickers to compute log returns for: the ETFs. VIX is an index of
        expected volatility, not a traded price; its change (Delta ln VIX) is a
        phase-2 feature and is not computed here.

    Returns
    -------
    pd.DataFrame
        Index: the reference trading days, named "Date".
        Columns: "<TICKER>_Open", ..., "<TICKER>_Volume" for every ticker, then
        "<TICKER>_ret" for every ticker in `return_tickers`.
    """
    aligned = align_to_reference(prices, reference)

    # add_prefix turns "Close" into "SPY_Close" etc.; concat(axis=1) places
    # the tables side by side (they share exactly the same dates).
    table = pd.concat([df.add_prefix(f"{t}_") for t, df in aligned.items()], axis=1)

    for t in return_tickers:
        table[f"{t}_ret"] = log_returns(table[f"{t}_Close"])

    table.index.name = "Date"
    return table


def development_period(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep only the development period (2010-2019): rows up to split.validation_end.

    The final test period (2020 onwards) must not influence any modelling
    decision before the preregistration is committed. Analyses such as the EDA
    therefore call this function right after loading the data, so the cut-off
    date comes from the config and is never typed by hand.

    Note on the target: compute RV AFTER calling this function. Then
    RV[t] = r[t+1]**2 + ... + r[t+5]**2 is NaN for the last 5 development
    days (their future returns were cut away), so no return from the test
    period can leak in through the target either.

    Parameters
    ----------
    df : pd.DataFrame
        Table indexed by trading day (e.g. daily.parquet).
    cfg : dict
        Configuration from `load_config`; uses cfg["split"]["validation_end"].
    """
    end = cfg["split"]["validation_end"]  # "2019-12-31"
    # .loc[:end] on a DatetimeIndex keeps every row up to AND including `end`.
    return df.loc[:end]
