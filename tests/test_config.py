"""Tests for volforecast.utils.config."""

from pathlib import Path

import pytest
import yaml

from volforecast.utils.config import load_config

# The real config, located relative to this test file (works from any working directory).
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def write_modified_config(tmp_path: Path, modify) -> Path:
    """Copy the default config, apply `modify(cfg)` and write it to a temporary file."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    modify(cfg)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_default_config_loads_and_is_valid() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg["data"]["target_ticker"] == "SPY"
    assert cfg["split"]["test_start"] == "2020-01-01"


def test_validation_overlapping_test_period_raises(tmp_path: Path) -> None:
    # Validation running into the test period would leak test data into model selection.
    def modify(cfg):
        cfg["split"]["validation_end"] = "2021-12-31"

    with pytest.raises(ValueError, match="Split dates"):
        load_config(write_modified_config(tmp_path, modify))


def test_purge_not_equal_to_horizon_raises(tmp_path: Path) -> None:
    def modify(cfg):
        cfg["walk_forward"]["purge"] = 4

    with pytest.raises(ValueError, match="purge"):
        load_config(write_modified_config(tmp_path, modify))


def test_missing_section_raises(tmp_path: Path) -> None:
    def modify(cfg):
        del cfg["walk_forward"]

    with pytest.raises(ValueError, match="missing required sections"):
        load_config(write_modified_config(tmp_path, modify))
