"""Sequential test export SQL (with optional cumulative persistence table)."""
from __future__ import annotations

from ._foe import (
    _foe_experiments,
    _FoeSequentialExtractionParams,
    _foe_connection,
    _foe_date_range,
    _foe_experiment_list,
    _readable_errors,
)
from .params import SequentialParams


def build_sequential(p: SequentialParams, limit: int = 0) -> str:
    with _readable_errors():
        fp = _FoeSequentialExtractionParams(
            connection=_foe_connection(p.project, p.dataset),
            date_range=_foe_date_range(p.start_date, p.end_date),
            param_key=p.param_key,
            experiments=_foe_experiment_list(p.experiments),
            use_persistence=p.use_persistence,
            reset_cumulative_data=p.reset_cumulative_data,
            cumulative_table=p.cumulative_table,
            kpi_transactions=p.kpi_transactions,
            kpi_add_to_cart=p.kpi_add_to_cart,
            kpi_aov=p.kpi_aov,
            kpi_ideal=p.kpi_ideal,
            kpi_device_split=p.kpi_device_split,
            kpi_login=p.kpi_login,
            kpi_create_account=p.kpi_create_account,
        )
        return _foe_experiments.build_sequential(fp, limit=limit)
