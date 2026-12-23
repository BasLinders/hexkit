"""Baseline export SQL (pre-test sample-size preparation)."""
from __future__ import annotations

from . import _foe
from ._foe import (
    _foe_experiments,
    _FoeBaselineExtractionParams,
    _foe_connection,
    _foe_date_range,
    _warn_foe_fallback,
)
from ._common import _table_ref, _suffix_filter
from .params import BaselineParams


def _baseline_user_filter(p: BaselineParams, table: str, suffix: str) -> tuple[str, str]:
    """
    Builds the optional user-filter CTE + join clause shared by all baseline
    shapes. "contains"/"regex" scope to users who visited a matching
    page_view URL; "event" scopes to users who fired a specific event at
    least once during the date range — more robust than a URL match whenever
    the URL itself can't differentiate page types.
    """
    if not (p.filter_type and p.filter_value):
        return "", ""
    if p.filter_type == "event":
        cte = f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = '{p.filter_value}'
),"""
    else:
        if p.filter_type == "regex":
            page_condition = f"AND REGEXP_CONTAINS(params.value.string_value, r'{p.filter_value}')"
        else:
            page_condition = f"AND params.value.string_value LIKE '%{p.filter_value}%'"
        cte = f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND event_name = 'page_view'
    AND params.key = 'page_location'
    {page_condition}
),"""
    join = "INNER JOIN filtered_users ON main.user_pseudo_id = filtered_users.user_pseudo_id"
    return cte, join


def build_baseline(p: BaselineParams, limit: int = 0) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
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
        except Exception as e:
            _warn_foe_fallback("build_baseline", e)
    return _native_build_baseline(p, limit)


def _native_build_baseline(p: BaselineParams, limit: int = 0) -> str:
    if p.output_shape == "daily":
        return _build_baseline_daily(p, limit)
    if p.output_shape == "per_user":
        return _build_baseline_per_user(p, limit)
    return _build_baseline_aggregate(p, limit)


def _build_baseline_aggregate(p: BaselineParams, limit: int = 0) -> str:
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    if p.output_type == "revenue":
        select_cols = """
  -- All devices
  COUNT(DISTINCT main.user_pseudo_id) AS total_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.transaction_id END) AS total_transactions,
  SUM(CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.purchase_revenue ELSE 0 END) AS total_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT main.user_pseudo_id), 0), 2) AS total_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.transaction_id END), 0), 2) AS total_average_order_value,
  -- Mobile
  COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.ecommerce.transaction_id END) AS mobile_transactions,
  SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.ecommerce.purchase_revenue ELSE 0 END) AS mobile_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END), 0), 2) AS mobile_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.ecommerce.transaction_id END), 0), 2) AS mobile_average_order_value,
  -- Desktop
  COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.ecommerce.transaction_id END) AS desktop_transactions,
  SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.ecommerce.purchase_revenue ELSE 0 END) AS desktop_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END), 0), 2) AS desktop_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.ecommerce.purchase_revenue ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.ecommerce.transaction_id END), 0), 2) AS desktop_average_order_value"""
    else:
        select_cols = """
  -- All devices
  COUNT(DISTINCT main.user_pseudo_id) AS total_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' THEN main.user_pseudo_id END) AS total_conversions,
  -- Mobile
  COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_conversions,
  -- Desktop
  COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' AND main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_conversions"""
        if p.kpi_add_to_cart:
            select_cols += """,
  -- Add to cart (all devices / mobile / desktop)
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' THEN main.user_pseudo_id END) AS total_add_to_cart_conversions,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' AND main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_add_to_cart_conversions,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' AND main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_add_to_cart_conversions"""

    return f"""-- Baseline export ({p.output_type}, aggregate) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.start_date}';
DECLARE end_date   STRING DEFAULT '{p.end_date}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT{select_cols}
FROM {table} AS main
{join_clause}
WHERE main.{suffix}{limit_clause};
"""


def _build_baseline_daily(p: BaselineParams, limit: int = 0) -> str:
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    if p.output_type == "revenue":
        select_cols = """
  PARSE_DATE('%Y%m%d', main.event_date) AS report_date,
  COUNT(DISTINCT main.user_pseudo_id) AS visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.transaction_id END) AS transactions,
  SUM(CASE WHEN main.event_name = 'purchase' THEN main.ecommerce.purchase_revenue ELSE 0 END) AS purchase_revenue"""
    else:
        select_cols = """
  PARSE_DATE('%Y%m%d', main.event_date) AS report_date,
  COUNT(DISTINCT main.user_pseudo_id) AS visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = 'purchase' THEN main.user_pseudo_id END) AS conversions"""
        if p.kpi_add_to_cart:
            select_cols += """,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' THEN main.user_pseudo_id END) AS add_to_cart_conversions"""

    return f"""-- Baseline export ({p.output_type}, daily rows) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.start_date}';
DECLARE end_date   STRING DEFAULT '{p.end_date}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT{select_cols}
FROM {table} AS main
{join_clause}
WHERE main.{suffix}
GROUP BY report_date
ORDER BY report_date{limit_clause};
"""


def _build_baseline_per_user(p: BaselineParams, limit: int = 0) -> str:
    """One row per completed order — for fitting a distribution (e.g. Negative
    Binomial or Gamma) from raw data in the pre-test tool's continuous KPI mode.
    Revenue-only: a binomial baseline has no per-order raw value to fit."""
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    return f"""-- Baseline export (revenue, per-order raw values) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.start_date}';
DECLARE end_date   STRING DEFAULT '{p.end_date}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT
  main.user_pseudo_id AS user_pseudo_id,
  main.ecommerce.transaction_id AS transaction_id,
  main.ecommerce.purchase_revenue AS purchase_revenue,
  main.ecommerce.total_item_quantity AS total_item_quantity
FROM {table} AS main
{join_clause}
WHERE main.{suffix}
  AND main.event_name = 'purchase'
  AND main.ecommerce.purchase_revenue IS NOT NULL
  AND main.ecommerce.purchase_revenue <> 0.0{limit_clause};
"""
