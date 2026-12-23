"""Small helper queries that auto-detect variants, KPIs and event names."""
from __future__ import annotations

from ._foe import _foe_experiments, _readable_errors


def build_autodetect_variants_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    prefix: str,
) -> str:
    with _readable_errors():
        return _foe_experiments.build_autodetect_variants_query(
            project, dataset, start_date, end_date, param_key, prefix
        )


def build_autodetect_event_names_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    limit: int = 100,
) -> str:
    """
    Distinct event_name values in the date range, most frequent first — used
    to let the user pick an event to filter users on, rather than guessing a
    name blind. event_name is a flat top-level column (not a nested
    event_params entry), so this is a cheap scan regardless of range length —
    unlike autodetect_variants, no need to sample just the last day.
    """
    with _readable_errors():
        return _foe_experiments.build_autodetect_event_names_query(
            project, dataset, start_date, end_date, limit
        )


def build_autodetect_kpi_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> str:
    with _readable_errors():
        return _foe_experiments.build_autodetect_kpi_query(project, dataset, start_date, end_date)
