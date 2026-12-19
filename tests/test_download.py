"""Tests for volforecast.data.download.

Role in the project
-------------------
The download module must (1) save exactly what it received, (2) fingerprint
each file correctly, (3) never include today's unfinished trading day and
(4) never silently overwrite a frozen dataset. These tests check all four.

No test touches the internet: instead of the real `fetch_ticker` (which calls
Yahoo), we pass `download_all` a fake fetch function that returns a small,
made-up price table. That keeps the tests fast and deterministic, and lets
them run in CI.
"""

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from volforecast.data.download import (
    download_all,
    read_raw,
    sha256_file,
    ticker_to_filename,
)


def make_prices() -> pd.DataFrame:
    """A tiny made-up OHLCV table: three trading days.

    The prices have many decimals on purpose, to check that writing to CSV and
    reading back loses no precision.
    """
    index = pd.DatetimeIndex(["2010-01-04", "2010-01-05", "2010-01-06"], name="Date")
    return pd.DataFrame(
        {
            "Open": [100.123456789012, 101.0, 102.5],
            "High": [101.987654321098, 102.0, 103.25],
            "Low": [99.111111111111, 100.5, 101.75],
            "Close": [100.555555555555, 101.5, 102.875],
            "Volume": [1_000_000, 2_000_000, 1_500_000],
        },
        index=index,
    )


class FakeFetch:
    """Stands in for `fetch_ticker`: returns `make_prices()` and remembers every call.

    Remembering the calls lets a test check which arguments download_all used
    (e.g. which end date it asked for).
    """

    def __init__(self):
        self.calls = []  # list of (ticker, start, end, auto_adjust) tuples

    def __call__(self, ticker, start, end, auto_adjust):
        self.calls.append((ticker, start, end, auto_adjust))
        return make_prices()


def make_config(raw_dir: Path) -> dict:
    """Minimal config with only the `data` section that download_all reads."""
    return {
        "data": {
            "source": "yfinance",
            "start": "2010-01-01",
            "end": None,  # None = "up to the latest data"
            "auto_adjust": True,
            "tickers": ["SPY", "QQQ"],
            "vix_ticker": "^VIX",
            "raw_dir": str(raw_dir),
        }
    }


def test_sha256_matches_official_test_vector(tmp_path: Path) -> None:
    # The SHA-256 standard (FIPS 180-2) publishes the hash of the three bytes
    # "abc". If our function reproduces it, it hashes the file bytes correctly.
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_file(path) == expected


def test_ticker_to_filename() -> None:
    assert ticker_to_filename("SPY") == "SPY.csv"
    assert ticker_to_filename("^VIX") == "VIX.csv"  # "^" removed


def test_download_all_saves_files_and_correct_metadata(tmp_path: Path) -> None:
    metadata = download_all(make_config(tmp_path), fetch=FakeFetch())

    # One CSV per ticker plus the metadata file.
    for name in ["SPY.csv", "QQQ.csv", "VIX.csv", "metadata.json"]:
        assert (tmp_path / name).exists()

    # Reading a saved file back gives exactly the table that was "downloaded".
    # (check_freq=False: the made-up index has no frequency label either way.)
    pd.testing.assert_frame_equal(read_raw(tmp_path / "SPY.csv"), make_prices(), check_freq=False)

    # The metadata describes each file correctly, and the stored fingerprint
    # matches a hash computed independently with hashlib.
    info = metadata["files"]["SPY.csv"]
    assert info["ticker"] == "SPY"
    assert info["rows"] == 3
    assert info["first_date"] == "2010-01-04"
    assert info["last_date"] == "2010-01-06"
    assert info["sha256"] == hashlib.sha256((tmp_path / "SPY.csv").read_bytes()).hexdigest()


def test_end_none_excludes_today(tmp_path: Path) -> None:
    # With end = None, download_all must ask for end = today. Yahoo excludes
    # the end date, so today's unfinished trading day is never downloaded.
    fake = FakeFetch()
    download_all(make_config(tmp_path), fetch=fake)
    today = date.today().isoformat()
    # Each recorded call is (ticker, start, end, auto_adjust); index 2 is `end`.
    assert all(call[2] == today for call in fake.calls)


def test_refuses_to_overwrite_unless_forced(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    download_all(cfg, fetch=FakeFetch())  # first download

    # A second download without force must fail: the dataset is frozen.
    with pytest.raises(FileExistsError):
        download_all(cfg, fetch=FakeFetch())

    # With force=True the user deliberately replaces the data.
    download_all(cfg, force=True, fetch=FakeFetch())
