"""
Shared scan -- one-pass read of events_* backing both binomial and continuous.

When a user wants binomial AND continuous output for the same experiment,
both would otherwise independently re-scan events_* (and, internally,
build_binomial itself already re-scans it once per KPI CTE). These
functions factor that scan out once; build_*_from_shared_scan then read
from a `shared_scan` relation instead of the raw table. The caller decides
whether `shared_scan` is a CTE (single output, one ordinary query) or a
session-scoped TEMP TABLE (both outputs, two queries against one scan) —
these functions don't know or care which.
"""
from __future__ import annotations
from typing import Optional

from ._foe import (
    _foe_experiments,
    _foe_binomial_params,
    _foe_continuous_params,
    _readable_errors,
)
from .params import BinomialParams, ContinuousParams


def experiment_shared_scan_flags(
    bp: Optional[BinomialParams], cp: Optional[ContinuousParams] = None,
) -> tuple[bool, bool]:
    """
    Returns (need_page_location, need_payment_type) — the extra columns
    build_binomial_from_shared_scan / build_continuous_from_shared_scan need
    for binomial's cost-warning KPIs (login/create-account use page_location,
    iDEAL uses payment_type) and/or a "contains"/"regex" user filter on
    either params (an "event" filter needs no extra column — event_name is
    already always selected in shared_scan).
    """
    need_page_location = False
    need_payment_type = False
    if bp is not None:
        need_page_location = need_page_location or bp.kpi_login or bp.kpi_create_account or bp.filter_type in ("contains", "regex")
        need_payment_type = need_payment_type or bp.kpi_ideal
    if cp is not None:
        need_page_location = need_page_location or cp.filter_type in ("contains", "regex")
    return need_page_location, need_payment_type


def build_shared_scan_select(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    need_page_location: bool = False,
    need_payment_type: bool = False,
) -> str:
    """
    Bare SELECT — no CREATE TABLE / WITH wrapper — over events_* for the date
    range, no event_name filter (matches the union of what every downstream
    CTE in build_binomial/build_continuous already scans independently).
    Used three ways by callers: as-is for a dry-run cost probe, wrapped in
    `WITH shared_scan AS (...)` for the single-output case, or wrapped in
    `CREATE TEMP TABLE shared_scan AS ...` for the two-output session case.
    """
    with _readable_errors():
        return _foe_experiments.build_shared_scan_select(
            project, dataset, start_date, end_date, param_key,
            need_page_location=need_page_location,
            need_payment_type=need_payment_type,
        )


def build_binomial_from_shared_scan(p: BinomialParams) -> str:
    """
    Same output as build_binomial, but every CTE reads FROM shared_scan
    instead of independently re-scanning the raw table. Returns the CTE
    chain body WITHOUT a leading `WITH` keyword or trailing semicolon —
    the caller prepends `WITH shared_scan AS (...),` (single output) or
    `WITH ` (shared_scan already a temp table, two-output session case).
    """
    with _readable_errors():
        return _foe_experiments.build_binomial_from_shared_scan(_foe_binomial_params(p))


def build_continuous_from_shared_scan(p: ContinuousParams) -> str:
    """
    Same output as build_continuous, but sourced from shared_scan instead of
    independently scanning the raw table twice (single_scan + device_data).
    Returns the CTE chain body WITHOUT a leading `WITH` keyword or trailing
    semicolon — see build_binomial_from_shared_scan for the wrapping contract.
    """
    with _readable_errors():
        return _foe_experiments.build_continuous_from_shared_scan(_foe_continuous_params(p))


def build_experiment_single_output_sql(shared_scan_select: str, cte_chain: str, limit: int = 0) -> str:
    """Wraps a from-shared-scan CTE chain for the one-output case: shared_scan
    as an ordinary CTE, one query, no BigQuery session required."""
    limit_clause = f"\nLIMIT {limit}" if limit else ""
    return f"""-- Experiment export (shared scan, single output)
WITH shared_scan AS (
{shared_scan_select}
),
{cte_chain}{limit_clause};
"""


def build_experiment_shared_scan_temp_table_sql(shared_scan_select: str) -> str:
    """Wraps the shared-scan SELECT as a session-scoped TEMP TABLE, for the
    two-output case — materialized once, read by two separate queries."""
    return f"""-- Experiment export (shared scan, materialized for two outputs)
CREATE TEMP TABLE shared_scan AS
{shared_scan_select};
"""


def build_experiment_session_output_sql(cte_chain: str, limit: int = 0) -> str:
    """Wraps a from-shared-scan CTE chain to run as its own query against an
    already-materialized `shared_scan` temp table within a BigQuery session."""
    limit_clause = f"\nLIMIT {limit}" if limit else ""
    return f"""WITH {cte_chain}{limit_clause};
"""
