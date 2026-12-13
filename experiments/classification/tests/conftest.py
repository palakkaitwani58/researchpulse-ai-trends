"""Refuse to run the suite unless bytecode writing is disabled.

The tests import src.emergence_scoring and src.temporal_features; with bytecode writing on,
that would add .pyc files to the existing src/__pycache__ folder. This hook only checks the
interpreter flag (set by `python -B` or PYTHONDONTWRITEBYTECODE=1); it never changes it.
"""
import sys

import pytest


def pytest_configure(config):
    if not sys.flags.dont_write_bytecode:
        pytest.exit("Run with bytecode writing disabled: PYTHONDONTWRITEBYTECODE=1 "
                    "python -B -m pytest experiments/classification/tests -p no:cacheprovider",
                    returncode=4)
