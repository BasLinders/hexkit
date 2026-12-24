"""Checks shared by the export modes."""

from __future__ import annotations

from utility.sql_builder import ExperimentConfig


def experiments_valid(experiments: list[ExperimentConfig]) -> bool:
    """True if every experiment has at least two non-empty variant strings."""
    if not experiments:
        return False
    for exp in experiments:
        filled = [v for v in exp.variants if v.string and v.string.strip()]
        if len(filled) < 2:
            return False
    return True
