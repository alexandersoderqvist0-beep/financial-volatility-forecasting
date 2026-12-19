"""Command-line entry point: download the raw market data.

Role in the project
-------------------
Scripts are the "buttons" that run the pipeline; the actual logic lives in
src/volforecast/. This script only reads the config and calls `download_all`.

Usage (from the repository root, inside the project .venv):

    python scripts/download_data.py            # first download
    python scripts/download_data.py --force    # deliberately replace existing raw data
"""

import argparse

from volforecast.data.download import download_all
from volforecast.utils.config import load_config


def main() -> None:
    # argparse turns command-line options (e.g. --force) into Python values.
    parser = argparse.ArgumentParser(description="Download raw daily data from Yahoo Finance.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the config")
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing raw data (unfreezes the dataset)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    metadata = download_all(cfg, force=args.force)

    # Print a short summary so the user can check the result at a glance.
    print(f"Downloaded at {metadata['downloaded_at']} (UTC)")
    for name, info in metadata["files"].items():
        print(
            f"  {name:10s} {info['rows']:5d} rows  "
            f"{info['first_date']} .. {info['last_date']}  sha256 {info['sha256'][:12]}..."
        )


# This block runs only when the file is executed as a script,
# not when it is imported from another module.
if __name__ == "__main__":
    main()
