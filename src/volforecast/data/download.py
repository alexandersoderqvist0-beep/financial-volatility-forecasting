"""Download raw daily market data from Yahoo Finance and record how it was obtained.

Role in the project
-------------------
This is the FIRST step of the data pipeline:

    download (this file) -> quality checks -> preprocessing -> EDA -> features -> models

It fetches daily prices (Open, High, Low, Close) and trading volume for every
ticker in the config (SPY, QQQ, IWM, TLT, GLD and the VIX index) and saves:

- data/raw/<TICKER>.csv  one file per ticker, exactly as downloaded
- data/raw/metadata.json how, when and with which software versions the data
                         was downloaded, plus a fingerprint (SHA-256) of each file

Nothing is cleaned or changed here. The raw files are the "source of truth"
that every later step is computed from; cleaning happens in later modules.
data/ is git-ignored (Yahoo's terms + repo size), so this module plus the
metadata is what makes the data recreatable.

Adjusted prices (auto_adjust=True)
----------------------------------
ETFs pay dividends. On the day a dividend D is paid out ("ex-dividend day"),
the price drops by roughly D, but an investor holding the ETF has lost nothing:
the money arrives as cash instead. If we used raw prices, the daily log return

    r_t = ln(P_t / P_{t-1})

would show a fake drop of about D / P (0.3-0.5 % for SPY) four times a year.
Squared returns r_t**2 are the building block of our target (realized variance),
so these fake drops would add fake volatility.

With auto_adjust=True, Yahoo multiplies all prices BEFORE each dividend by a
factor slightly below 1, roughly (1 - D / P_{t-1}). The fake drop disappears
and r_t becomes the TOTAL return (price change + dividend). Open, High, Low
and Close are all scaled by the same factor, so ratios such as High/Low are
unchanged.

Side effect: every new dividend rescales the whole history a tiny bit, so a
download made next year can differ slightly from one made today. The SHA-256
fingerprints in metadata.json make such differences visible.
"""

import hashlib  # standard-library module that implements SHA-256
import json  # to write metadata.json
import platform  # to record the Python version
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

# The five columns we keep, in a fixed order. (With auto_adjust=True, yfinance
# returns exactly these; "Close" is then the adjusted close.)
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def ticker_to_filename(ticker: str) -> str:
    """Return the CSV file name for a ticker, e.g. "SPY" -> "SPY.csv".

    Index tickers on Yahoo start with "^" (e.g. "^VIX"). The "^" is removed
    because it is awkward in file names on some systems and in shells.
    """
    return ticker.lstrip("^") + ".csv"


def fetch_ticker(ticker: str, start: str, end: str, auto_adjust: bool) -> pd.DataFrame:
    """Download daily OHLCV data for one ticker from Yahoo Finance.

    This is the ONLY function in the project that talks to the internet.
    Tests replace it with a fake function, so they never need a network.

    Parameters
    ----------
    ticker : str
        Yahoo ticker symbol, e.g. "SPY" or "^VIX".
    start, end : str
        Dates "YYYY-MM-DD". Yahoo includes `start` but EXCLUDES `end`.
    auto_adjust : bool
        If True, prices are adjusted for dividends and splits (see module docstring).

    Returns
    -------
    pd.DataFrame
        Columns Open, High, Low, Close, Volume; one row per trading day; index
        is a DatetimeIndex of dates without timezone, named "Date".
    """
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,  # no progress bar in the terminal
        multi_level_index=False,  # plain column names ("Close"), not ("Close", "SPY")
    )

    # yfinance sometimes returns an empty table instead of raising an error
    # (e.g. a misspelled ticker or a network problem). Fail loudly instead.
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Keep only the five columns we need, in a fixed order.
    df = df[PRICE_COLUMNS]

    # Yahoo's dates are trading days in the exchange's local time (New York).
    # If the index carries a timezone, drop it: we only care about the
    # calendar date, and the project convention is a timezone-free index.
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df


def save_raw(df: pd.DataFrame, path: Path) -> None:
    """Write a raw price table to CSV (one row per date, the date as first column)."""
    df.to_csv(path, index_label="Date")


def read_raw(path: Path) -> pd.DataFrame:
    """Read a raw CSV written by `save_raw` back into a DataFrame.

    Reading is lossless: pandas writes each float with enough digits to
    identify it exactly, and (since pandas 3) parses it back to the very same
    float. tests/test_download.py checks this with many-decimal prices.
    parse_dates=True turns the "Date" column into real dates, not text.
    """
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 fingerprint ("hash") of a file as 64 hex characters.

    SHA-256 maps a file of any size to a 256-bit number. Two properties make
    it useful as a fingerprint:
    - Changing even one byte of the file gives a completely different hash.
    - It is practically impossible to find two different files with the same hash.
    So: same hash => same file contents; different hash => the data changed.
    """
    sha = hashlib.sha256()
    with open(path, "rb") as f:  # "rb" = read raw bytes, not text
        # Read the file in 1 MB pieces instead of all at once, so memory use
        # stays small however large the file is. iter(f.read..., b"") keeps
        # calling f.read until it returns b"" (end of file).
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)  # feed each piece into the running hash
    return sha.hexdigest()  # the final hash as a hex string


def download_all(cfg: dict, force: bool = False, fetch=fetch_ticker) -> dict:
    """Download every ticker in the config, save one CSV each, and write metadata.json.

    Parameters
    ----------
    cfg : dict
        Configuration from `load_config`. Uses the `data` section:
        tickers, vix_ticker, start, end, auto_adjust, source, raw_dir.
    force : bool
        If False (default), refuse to overwrite existing raw data. This
        "freezes" the dataset: all analysis is based on one download, and a new
        download only happens when we deliberately ask for it.
    fetch : callable
        Function with the same signature as `fetch_ticker`. Tests pass a fake
        function here that returns synthetic data instead of calling Yahoo.

    Returns
    -------
    dict
        The metadata that was written to metadata.json.
    """
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    tickers = data_cfg["tickers"] + [data_cfg["vix_ticker"]]

    # ---- Freeze check: done BEFORE downloading anything, so we can never
    # end up with half old and half new files.
    metadata_path = raw_dir / "metadata.json"
    targets = [raw_dir / ticker_to_filename(t) for t in tickers] + [metadata_path]
    existing = [p for p in targets if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Raw data already exists ({len(existing)} files in {raw_dir}). "
            "Use force=True (script: --force) to download again and overwrite."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)  # create the folder if missing

    # ---- End date. `end: null` in the config means "up to the latest data".
    # We then pass end = today. Because Yahoo EXCLUDES the end date, today is
    # never included. That matters: while the US market is open, Yahoo returns
    # a row for today whose "Close" is just the latest intraday price, not a
    # real closing price. The last row is therefore always the last COMPLETE day.
    end = data_cfg["end"] or date.today().isoformat()

    # ---- Download and save each ticker, recording facts about each file.
    files = {}
    for ticker in tickers:
        df = fetch(ticker, data_cfg["start"], end, data_cfg["auto_adjust"])
        path = raw_dir / ticker_to_filename(ticker)
        save_raw(df, path)
        files[path.name] = {
            "ticker": ticker,
            "rows": len(df),
            "first_date": df.index[0].date().isoformat(),
            "last_date": df.index[-1].date().isoformat(),
            "sha256": sha256_file(path),  # fingerprint of the file just written
        }

    # ---- Metadata: everything needed to understand and recreate the download.
    metadata = {
        "source": data_cfg["source"],
        # Time of download in UTC, so it is unambiguous wherever it is read.
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "requested_start": data_cfg["start"],
        "requested_end_exclusive": end,
        "auto_adjust": data_cfg["auto_adjust"],
        "versions": {
            "python": platform.python_version(),
            "yfinance": yf.__version__,
            "pandas": pd.__version__,
        },
        "files": files,
    }
    # indent=2 makes the JSON file readable for humans.
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
