"""Small helper queries that auto-detect variants, KPIs and event names."""
from __future__ import annotations

from . import _foe
from ._foe import _foe_experiments, _warn_foe_fallback
from ._common import _table_ref, _suffix_filter


def build_autodetect_variants_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    prefix: str,
) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_autodetect_variants_query(
                project, dataset, start_date, end_date, param_key, prefix
            )
        except Exception as e:
            _warn_foe_fallback("build_autodetect_variants_query", e)
    return _native_build_autodetect_variants_query(project, dataset, start_date, end_date, param_key, prefix)


def _native_build_autodetect_variants_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    prefix: str,
) -> str:
    table = _table_ref(project, dataset)
    suffix = _suffix_filter(start_date, end_date)
    return f"""
SELECT DISTINCT params.value.string_value AS variant_string
FROM {table}, UNNEST(event_params) AS params
WHERE {suffix}
  AND params.key = '{param_key}'
  AND params.value.string_value LIKE '%{prefix}%'
  AND params.value.string_value IS NOT NULL
ORDER BY variant_string
LIMIT 500;
"""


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
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_autodetect_event_names_query(project, dataset, start_date, end_date, limit)
        except Exception as e:
            _warn_foe_fallback("build_autodetect_event_names_query", e)
    return _native_build_autodetect_event_names_query(project, dataset, start_date, end_date, limit)


def _native_build_autodetect_event_names_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    limit: int = 100,
) -> str:
    table = _table_ref(project, dataset)
    suffix = _suffix_filter(start_date, end_date)
    return f"""
SELECT event_name, COUNT(*) AS event_count
FROM {table}
WHERE {suffix}
GROUP BY event_name
ORDER BY event_count DESC
LIMIT {limit};
"""


def build_autodetect_kpi_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_autodetect_kpi_query(project, dataset, start_date, end_date)
        except Exception as e:
            _warn_foe_fallback("build_autodetect_kpi_query", e)
    return _native_build_autodetect_kpi_query(project, dataset, start_date, end_date)


def _native_build_autodetect_kpi_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> str:
    table = _table_ref(project, dataset)
    suffix = _suffix_filter(start_date, end_date)
    return f"""
SELECT DISTINCT event_name
FROM {table}
WHERE {suffix}
  AND event_name IN ('purchase', 'add_to_cart', 'add_payment_info', 'page_view')
ORDER BY event_name
LIMIT 50;
"""
