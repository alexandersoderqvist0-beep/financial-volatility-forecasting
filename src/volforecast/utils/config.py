"""Load and validate the experiment configuration (configs/default.yaml).

Role in the project
-------------------
Every number that defines an experiment (dates of the time split, tickers,
forecast horizon, window lengths, seeds, ...) lives in ONE file:
configs/default.yaml. Scripts and modules never hard-code these values; they
call `load_config()` and read them from the returned dict. This gives:

- Reproducibility: the config file + the code fully determine a result.
- Consistency: e.g. the forecast horizon (5 days) is defined once, so the
  target, the purge and the walk-forward scheme can never disagree.

Why validate?
-------------
Some typos in the config would NOT crash anything; they would silently leak
information from the future into model training, and the results would look
better than they really are. `validate_config` checks exactly those rules, so
a bad config fails loudly the moment it is loaded.
"""

# `date` is a calendar date without time or timezone (year, month, day).
# We use it to compare the split dates in the config chronologically.
from datetime import date

# `Path` represents a file-system path in an OS-independent way.
from pathlib import Path

# PyYAML parses YAML text into Python dicts/lists/strings/numbers.
import yaml

# Top-level sections of the config that the pipeline cannot run without.
#   data         -> tickers, date range, where files are stored
#   target       -> forecast horizon h (5 trading days) and annualization (252)
#   split        -> development / validation / test dates
#   walk_forward -> retraining frequency, purge, inner validation size
REQUIRED_SECTIONS = ("data", "target", "split", "walk_forward")


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    """Read a YAML config file, validate it and return it as a plain dict.

    This is the only function the rest of the project needs to call, e.g.
    ``cfg = load_config(); horizon = cfg["target"]["horizon"]``.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file. The default is relative to the repository root,
        which is where scripts are run from.

    Returns
    -------
    dict
        The parsed and validated configuration. Nested sections are nested
        dicts, e.g. ``cfg["split"]["test_start"] == "2020-01-01"``.

    Raises
    ------
    ValueError
        If the config breaks one of the rules in `validate_config`.
    """
    # Open the file as text. `with` guarantees the file is closed again,
    # even if parsing fails. utf-8 makes the result independent of the OS.
    with open(path, encoding="utf-8") as f:
        # safe_load only builds plain Python objects (dict, list, str, int,
        # float, bool, None). Unlike yaml.load it never executes code that
        # might be embedded in the file, so it is the safe default.
        cfg = yaml.safe_load(f)

    # Fail immediately if the config is inconsistent, before any data is
    # downloaded or any model is trained with it.
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Raise ValueError if the config breaks a rule that would cause leakage.

    The function returns nothing when the config is valid; it only raises.

    Rules
    -----
    1. Required sections exist: data, target, split, walk_forward.

    2. The time split is in chronological order:

           initial_train_end < validation_start <= validation_end < test_start

       The project's credibility rests on the final test period (2020 onwards)
       being untouched during development. If, say, validation_end were
       mistyped as 2021-12-31, model selection would silently be based on
       test-period data.

    3. purge == horizon.

       The target at row s is the realized variance over the NEXT h days:

           RV[s] = r[s+1]**2 + r[s+2]**2 + ... + r[s+h]**2

       so the label of row s is only known at the close of day s + h.
       When a model is (re)trained at forecast origin t, it may only use
       rows whose labels are already known at t:

           s + h <= t     <=>     s <= t - h

       i.e. exactly the last h rows before t must be removed ("purged").
       - purge < h: some training labels contain returns AFTER t, which is
         look-ahead bias (the model trains on the future it will forecast).
       - purge > h: valid but throws away usable data for no reason.
       Hence the purge must equal the horizon exactly.

    Parameters
    ----------
    cfg : dict
        Parsed configuration, as returned by yaml.safe_load.
    """
    # ---- Rule 1: required sections -------------------------------------
    # List comprehension: collect every required section name not in cfg.
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    # An empty list is "falsy" in Python, so this only triggers if something
    # is missing.
    if missing:
        raise ValueError(f"Config is missing required sections: {missing}")

    # ---- Rule 2: chronological order of the split dates ----------------
    split = cfg["split"]
    # The dates are stored as strings "YYYY-MM-DD" in the YAML file.
    # date.fromisoformat converts them to date objects so they can be
    # compared with < and <=. (Comparing the raw strings would happen to
    # work for this format, but converting also rejects invalid dates such
    # as "2019-13-01".)
    train_end = date.fromisoformat(split["initial_train_end"])
    val_start = date.fromisoformat(split["validation_start"])
    val_end = date.fromisoformat(split["validation_end"])
    test_start = date.fromisoformat(split["test_start"])

    # Python allows chained comparisons: a < b <= c < d means
    # (a < b) and (b <= c) and (c < d).
    if not (train_end < val_start <= val_end < test_start):
        raise ValueError(
            "Split dates must satisfy initial_train_end < validation_start "
            f"<= validation_end < test_start, got {train_end}, {val_start}, "
            f"{val_end}, {test_start}"
        )

    # ---- Rule 3: the purge must equal the forecast horizon -------------
    horizon = cfg["target"]["horizon"]  # h = 5 trading days
    purge = cfg["walk_forward"]["purge"]  # rows dropped before each origin
    if purge != horizon:
        raise ValueError(f"walk_forward.purge ({purge}) must equal target.horizon ({horizon})")
