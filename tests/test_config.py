"""Tests for volforecast.utils.config.

Role in the project
-------------------
The config validation exists to stop leakage caused by config typos. These
tests check that it really does: the real config must pass, and each kind of
broken config must be rejected with a ValueError.

How the tests work
------------------
pytest automatically finds files named test_*.py and runs every function
whose name starts with test_. A test passes if it finishes without an
exception (and every `assert` holds).

To test broken configs we never edit configs/default.yaml. Instead we read
it, change one value in memory, and write the result to a temporary folder
that pytest provides (`tmp_path`) and deletes afterwards.
"""

from pathlib import Path

import pytest
import yaml

from volforecast.utils.config import load_config

# Absolute path to the real config file, built relative to THIS test file:
#   __file__        -> .../tests/test_config.py
#   .resolve()      -> make it an absolute path
#   .parents[1]     -> go up two levels: tests/ -> repository root
# This way the tests work no matter which directory pytest is started from.
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def write_modified_config(tmp_path: Path, modify) -> Path:
    """Copy the default config, apply `modify(cfg)` and write it to a temporary file.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest (unique per test).
    modify : callable
        Function that changes the config dict in place, e.g. sets a bad date.

    Returns
    -------
    Path
        Path to the modified YAML file.
    """
    # Parse the real config into a dict.
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    # Let the calling test break exactly one thing.
    modify(cfg)
    # Write the modified dict back to YAML in the temporary folder.
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_default_config_loads_and_is_valid() -> None:
    # The real config must pass validation (load_config would raise otherwise).
    cfg = load_config(DEFAULT_CONFIG)
    # Spot-check two values the whole project depends on.
    assert cfg["data"]["target_ticker"] == "SPY"
    assert cfg["split"]["test_start"] == "2020-01-01"


def test_validation_overlapping_test_period_raises(tmp_path: Path) -> None:
    # Validation running into the test period would leak test data into
    # model selection, so it must be rejected.
    def modify(cfg):
        cfg["split"]["validation_end"] = "2021-12-31"

    # pytest.raises passes only if the code inside the `with` block raises a
    # ValueError whose message matches the given text (a regular expression).
    with pytest.raises(ValueError, match="Split dates"):
        load_config(write_modified_config(tmp_path, modify))


def test_purge_not_equal_to_horizon_raises(tmp_path: Path) -> None:
    # purge = 4 < horizon = 5: the last training label would contain one
    # return from after the forecast origin (look-ahead bias).
    def modify(cfg):
        cfg["walk_forward"]["purge"] = 4

    with pytest.raises(ValueError, match="purge"):
        load_config(write_modified_config(tmp_path, modify))


def test_missing_section_raises(tmp_path: Path) -> None:
    # Remove a whole section; the pipeline could not run without it.
    def modify(cfg):
        del cfg["walk_forward"]

    with pytest.raises(ValueError, match="missing required sections"):
        load_config(write_modified_config(tmp_path, modify))
