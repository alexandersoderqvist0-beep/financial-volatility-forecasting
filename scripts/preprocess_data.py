"""Command-line entry point: check the raw data and build the processed daily table.

Role in the project
-------------------
Runs steps 2 and 3 of the data pipeline on the downloaded raw files:

    data/raw/*.csv  ->  quality report + calendar report  ->  data/processed/daily.parquet

Outputs (all in data/processed/, git-ignored):
- quality_report.csv   suspicious rows found by volforecast.data.quality
- calendar_report.csv  dates where a ticker's calendar differs from SPY's
- daily.parquet        one row per SPY trading day: all prices + ETF log returns

The reports are for manual review; this script does not act on them. It does
stop with an error if a SPY trading day is missing in another ticker.

Usage (from the repository root, inside the project .venv):

    python scripts/preprocess_data.py
"""

import argparse
from pathlib import Path

from volforecast.data.download import read_raw, ticker_to_filename
from volforecast.data.preprocessing import build_daily_table, calendar_report
from volforecast.data.quality import quality_report
from volforecast.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Check raw data and build daily.parquet.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    out_dir = Path(data_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read every raw file. Ticker names are used without "^" ("^VIX" -> "VIX"),
    # so they can be used directly in column names such as "VIX_Close".
    tickers = data_cfg["tickers"] + [data_cfg["vix_ticker"]]
    prices = {t.lstrip("^"): read_raw(raw_dir / ticker_to_filename(t)) for t in tickers}
    reference = data_cfg["target_ticker"]  # SPY

    # 1) Reports for manual review.
    quality = quality_report(prices, cfg["quality"]["max_abs_return"])
    quality.to_csv(out_dir / "quality_report.csv", index=False)
    calendar = calendar_report(prices, reference)
    calendar.to_csv(out_dir / "calendar_report.csv", index=False)

    # 2) The processed table (raises if a SPY trading day is missing elsewhere).
    table = build_daily_table(prices, reference, return_tickers=data_cfg["tickers"])
    table.to_parquet(out_dir / "daily.parquet")

    # Short summary for the terminal.
    print(f"quality_report.csv : {len(quality)} finding(s)")
    print(f"calendar_report.csv: {len(calendar)} date difference(s)")
    print(
        f"daily.parquet      : {len(table)} rows x {table.shape[1]} columns, "
        f"{table.index[0].date()} .. {table.index[-1].date()}"
    )


if __name__ == "__main__":
    main()
