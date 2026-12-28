"""Command-line entry point: build the feature table from the processed daily table.

Role in the project
-------------------
Step 4 of the data pipeline:

    data/processed/daily.parquet  ->  data/processed/features.parquet

The computation itself is in volforecast.features.build (so that it is tested);
this script only reads, calls and writes. The output is git-ignored, like all
of data/, and can always be recreated with this command.

It prints only the shape and date range of the table: no statistics, and in
particular nothing about the test period (CLAUDE.md rule 4).

Usage (from the repository root, inside the project .venv):

    python scripts/build_features.py
"""

import argparse
from pathlib import Path

import pandas as pd

from volforecast.features.build import build_feature_table
from volforecast.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features.parquet from daily.parquet.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_dir = Path(cfg["data"]["processed_dir"])

    daily = pd.read_parquet(processed_dir / "daily.parquet")
    features = build_feature_table(daily, cfg)
    features.to_parquet(processed_dir / "features.parquet")

    print(
        f"features.parquet: {len(features)} rows x {features.shape[1]} columns "
        f"({', '.join(features.columns)}), "
        f"{features.index[0].date()} .. {features.index[-1].date()}"
    )


if __name__ == "__main__":
    main()
