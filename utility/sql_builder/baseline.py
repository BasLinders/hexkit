"""Baseline export SQL (pre-test sample-size preparation)."""
from __future__ import annotations

from ._foe import (
    _foe_experiments,
    _FoeBaselineExtractionParams,
    _foe_connection,
    _foe_date_range,
    _readable_errors,
)
from .params import BaselineParams


def build_baseline(p: BaselineParams, limit: int = 0) -> str:
    with _readable_errors():
        fp = _FoeBaselineExtractionParams(
            connection=_foe_connection(p.project, p.dataset),
            date_range=_foe_date_range(p.start_date, p.end_date),
            output_type=p.output_type,
            output_shape=p.output_shape,
            kpi_add_to_cart=p.kpi_add_to_cart,
            filter_type=p.filter_type,
            filter_value=p.filter_value,
        )
        return _foe_experiments.build_baseline(fp, limit=limit)
