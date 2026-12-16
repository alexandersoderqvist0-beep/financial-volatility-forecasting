"""Load and validate the experiment configuration (configs/default.yaml).

The config is the single source of truth for dates, tickers, windows and seeds.
Validation only checks the rules where a typo would cause data leakage without
any error being raised (see `validate_config`).
"""

from datetime import date
from pathlib import Path

import yaml

# Sections the pipeline cannot run without.
REQUIRED_SECTIONS = ("data", "target", "split", "walk_forward")


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    """Read a YAML config file, validate it and return it as a plain dict.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file. The default is relative to the repository root,
        which is where scripts are run from.

    Returns
    -------
    dict
        The parsed and validated configuration.
    """
    with open(path, encoding="utf-8") as f:
        # safe_load only builds plain Python objects (dict, list, str, ...);
        # it never executes code embedded in the file.
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Raise ValueError if the config breaks a rule that would cause leakage.

    Rules
    -----
    1. Required sections exist: data, target, split, walk_forward.
    2. Time split is ordered:
       initial_train_end < validation_start <= validation_end < test_start.
       Otherwise validation could silently use test-period data.
    3. purge == horizon. The target at row s is RV[s] = sum(r[s+1..s+h]**2),
       so its label is only known at the close of day s + h. When retraining
       at origin t, row s may be used only if s + h <= t. A smaller purge leaks
       future returns into training; a larger one discards data for no reason.

    Parameters
    ----------
    cfg : dict
        Parsed configuration.
    """
    # Rule 1: required sections.
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"Config is missing required sections: {missing}")

    # Rule 2: chronological order of the split dates.
    split = cfg["split"]
    train_end = date.fromisoformat(split["initial_train_end"])
    val_start = date.fromisoformat(split["validation_start"])
    val_end = date.fromisoformat(split["validation_end"])
    test_start = date.fromisoformat(split["test_start"])
    if not (train_end < val_start <= val_end < test_start):
        raise ValueError(
            "Split dates must satisfy initial_train_end < validation_start "
            f"<= validation_end < test_start, got {train_end}, {val_start}, "
            f"{val_end}, {test_start}"
        )

    # Rule 3: the purge must equal the forecast horizon.
    horizon = cfg["target"]["horizon"]
    purge = cfg["walk_forward"]["purge"]
    if purge != horizon:
        raise ValueError(f"walk_forward.purge ({purge}) must equal target.horizon ({horizon})")
