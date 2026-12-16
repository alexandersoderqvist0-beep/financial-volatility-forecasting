"""Smoke test: the package and its subpackages import. Replaced by real tests from Phase 1."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "volforecast",
        "volforecast.data",
        "volforecast.features",
        "volforecast.models",
        "volforecast.evaluation",
        "volforecast.utils",
    ],
)
def test_import(module: str) -> None:
    importlib.import_module(module)
