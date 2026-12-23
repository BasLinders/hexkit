"""Binomial experiment export SQL (reads events_* directly)."""
from __future__ import annotations

from ._foe import _foe_experiments, _foe_binomial_params, _readable_errors
from .params import BinomialParams


def build_binomial(p: BinomialParams, limit: int = 0) -> str:
    with _readable_errors():
        return _foe_experiments.build_binomial(_foe_binomial_params(p), limit=limit)
