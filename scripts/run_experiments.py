"""Command-line entry point: run the benchmark suite on the validation period.

Role in the project
-------------------
The last step of the pipeline, where models meet real data:

    data/processed/features.parquet
        -> run_walk_forward for every model in benchmark_suite (validation only)
        -> results/forecasts/validation/<model>.parquet   (every forecast; git-ignored)
        -> results/metrics/validation_benchmarks.csv      (one row per model; committed)

Forecast days are 2015-01-02 .. 2019-12-23; outcomes never use a 2020 return.
The test period stays locked: run_walk_forward is called with its default
allow_test_period=False (CLAUDE.md rule 4), so this script cannot compute
anything on data after 2019.

All forecasts are saved, not just the averages (plan section 11): the
notebooks and the statistical tests are computed from the saved forecasts.

Usage (from the repository root, inside the project .venv):

    python scripts/run_experiments.py
"""

import argparse
from pathlib import Path

import pandas as pd

from volforecast.evaluation.metrics import metrics_table
from volforecast.evaluation.walk_forward import run_walk_forward
from volforecast.models.har import LevelHAR
from volforecast.models.registry import benchmark_suite
from volforecast.utils.config import load_config


def file_name(model_name: str) -> str:
    """'B6 log-HAR' -> 'b6_log-har', 'B3 GARCH(1,1)' -> 'b3_garch11': safe file names."""
    cleaned = "".join(c for c in model_name.lower() if c.isalnum() or c in " -+")
    return cleaned.replace(" ", "_").replace("+", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the benchmarks on the validation period.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    features = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "features.parquet")
    forecast_dir = Path("results/forecasts/validation")
    metrics_dir = Path("results/metrics")
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for model in benchmark_suite(cfg):
        print(f"running {model.name} ...", flush=True)
        # Validation mode (the default): the engine cuts all data at 2019-12-31.
        forecasts = run_walk_forward(model, features, features["spy_ret"], cfg)
        forecasts.to_parquet(forecast_dir / f"{file_name(model.name)}.parquet")
        results.append(forecasts)
        if isinstance(model, LevelHAR):
            print(f"  level HAR: {model.n_floored} of {len(forecasts)} forecasts floored")

    # pd.concat stacks the per-model tables on top of each other.
    table = metrics_table(pd.concat(results), horizon=cfg["target"]["horizon"])
    table.to_csv(metrics_dir / "validation_benchmarks.csv", float_format="%.6g")

    with pd.option_context("display.width", 140, "display.float_format", "{:.4g}".format):
        print("\nValidation period 2015-01-02 .. 2019-12-23 (sorted by QLIKE):")
        print(table)


if __name__ == "__main__":
    main()
