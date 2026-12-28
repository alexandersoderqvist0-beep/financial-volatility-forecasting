"""The benchmark suite: one place that lists every phase 3 model and its settings.

Role in the project
-------------------
scripts/run_experiments.py runs the benchmarks on the validation period now,
and the final run in phase 6 runs them on the test period. Both get the models
from `benchmark_suite`, so the set of models and their settings cannot differ
between validation and test by accident (plan section 8.3, fairness). All
settings come from the config; nothing is tuned here.

    B0 naive constant      B4 VIX raw
    B1 historical vol      B5 VIX calibrated
    B2 EWMA                B6 log-HAR
    B3 GARCH(1,1)          B7 HAR+VIX
    level HAR (secondary variant, plan 7.3; not one of the 15 main configurations)
"""

from volforecast.models.base import ForecastModel
from volforecast.models.benchmarks import EWMAModel, HistoricalVolatility, NaiveConstant, RawVIX
from volforecast.models.garch import GARCHModel
from volforecast.models.har import HARVIX, CalibratedVIX, LevelHAR, LogHAR


def benchmark_suite(cfg: dict) -> list[ForecastModel]:
    """Fresh, unfitted instances of the nine benchmark models, configured from `cfg`."""
    horizon = cfg["target"]["horizon"]
    # Settings shared by the three log-scale regressions (models/har.py).
    log_scale = {
        "epsilon_kappa": cfg["features"]["har_epsilon_kappa"],
        "inner_size": cfg["walk_forward"]["inner_validation_size"],
        "purge": cfg["walk_forward"]["purge"],
    }
    return [
        NaiveConstant(),
        HistoricalVolatility(horizon=horizon),
        EWMAModel(horizon=horizon),
        GARCHModel(horizon=horizon),
        RawVIX(),
        CalibratedVIX(**log_scale),  # ** passes the dict entries as keyword arguments
        LogHAR(**log_scale),
        HARVIX(**log_scale),
        LevelHAR(),
    ]
