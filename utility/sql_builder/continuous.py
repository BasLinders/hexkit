"""Continuous (revenue) experiment export SQL (reads events_* directly)."""
from __future__ import annotations

from ._foe import _foe_experiments, _foe_continuous_params, _readable_errors
from .params import ContinuousParams


def build_continuous(p: ContinuousParams, limit: int = 0) -> str:
    with _readable_errors():
        return _foe_experiments.build_continuous(_foe_continuous_params(p), limit=limit)
