"""Interaction export SQL (several concurrent A/B experiments)."""
from __future__ import annotations

from ._foe import (
    _foe_experiments,
    _FoeInteractionExtractionParams,
    _foe_connection,
    _foe_date_range,
    _foe_experiment_list,
    _readable_errors,
)
from .params import InteractionParams


def build_interaction(p: InteractionParams, limit: int = 0) -> str:
    with _readable_errors():
        fp = _FoeInteractionExtractionParams(
            connection=_foe_connection(p.project, p.dataset),
            date_range=_foe_date_range(p.start_date, p.end_date),
            param_key=p.param_key,
            experiments=_foe_experiment_list(p.experiments),
            kpi_transactions=p.kpi_transactions,
            kpi_add_to_cart=p.kpi_add_to_cart,
        )
        return _foe_experiments.build_interaction(fp, limit=limit)
