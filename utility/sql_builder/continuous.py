"""Continuous (revenue) experiment export SQL (reads events_* directly)."""
from __future__ import annotations

from . import _foe
from ._foe import _foe_experiments, _foe_continuous_params, _warn_foe_fallback
from ._common import _table_ref, _suffix_filter
from .params import ContinuousParams


def build_continuous(p: ContinuousParams, limit: int = 0) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_continuous(_foe_continuous_params(p), limit=limit)
        except Exception as e:
            _warn_foe_fallback("build_continuous", e)
    return _native_build_continuous(p, limit)


def _native_build_continuous(p: ContinuousParams, limit: int = 0) -> str:
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{s}'" for s in all_variant_strings)

    if p.match_strategy == "like":
        exp_filter = f"AND exp_variant_string LIKE '%{exp.prefix}%'"
    else:
        exp_filter = f"AND exp_variant_string IN ({variant_in_list})"

    case_lines = []
    for v in exp.variants:
        op = "LIKE" if p.match_strategy == "like" else "="
        case_lines.append(f"      WHEN exp_variant_string {op} '{v.string}' THEN '{v.label}'")
    case_block = "\n".join(case_lines)

    join_type = "INNER JOIN" if p.query_mode == "revenue_only" else "LEFT JOIN"

    limit_clause = f"\nLIMIT {limit}" if limit else ""

    # Mirrors build_binomial_from_shared_scan's post_exposure_filter handling
    # (previously a no-op here: the field existed on ContinuousParams and was
    # threaded through from the UI, but neither continuous builder ever
    # filtered on it, so purchases from *before* a user's first recorded
    # experiment exposure were always counted).
    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""

    if p.post_exposure_filter:
        ecommerce_cte = """ecommerce_data AS (
  SELECT
    e.user_pseudo_id,
    e.ecommerce.transaction_id AS transaction_id,
    SUM(e.ecommerce.purchase_revenue)    AS purchase_revenue,
    SUM(e.ecommerce.total_item_quantity) AS total_item_quantity
  FROM single_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.user_pseudo_id
  WHERE e.event_name = 'purchase'
    AND e.ecommerce.purchase_revenue IS NOT NULL
    AND e.ecommerce.purchase_revenue <> 0.0
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id, transaction_id
)"""
    else:
        ecommerce_cte = """ecommerce_data AS (
  SELECT
    user_pseudo_id,
    ecommerce.transaction_id AS transaction_id,
    SUM(ecommerce.purchase_revenue)    AS purchase_revenue,
    SUM(ecommerce.total_item_quantity) AS total_item_quantity
  FROM single_scan
  WHERE event_name = 'purchase'
    AND ecommerce.purchase_revenue IS NOT NULL
    AND ecommerce.purchase_revenue <> 0.0
  GROUP BY user_pseudo_id, transaction_id
)"""

    return f"""-- Continuous experiment export
DECLARE start_date    STRING DEFAULT '{p.start_date}';
DECLARE end_date      STRING DEFAULT '{p.end_date}';
DECLARE device_filter STRING DEFAULT '{p.device_filter}';

WITH
single_scan AS (
  SELECT
    user_pseudo_id,
    event_name,
    event_timestamp,
    ecommerce,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = '{p.param_key}'
     LIMIT 1) AS exp_variant_string
  FROM {table}
  WHERE {suffix}
    AND (
      event_name = 'purchase'
      OR EXISTS (SELECT 1 FROM UNNEST(event_params) AS p WHERE p.key = '{p.param_key}')
    )
    AND user_pseudo_id IS NOT NULL
),

user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    event_timestamp,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM single_scan
  WHERE exp_variant_string IS NOT NULL
    {exp_filter}
),

variant_data AS (
  SELECT
    user_pseudo_id,
    {ts_col}
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1
    AND CASE
{case_block}
          ELSE 'Other'
        END != 'Other'
),

device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    CASE
      WHEN COUNTIF(device.category = 'desktop') >= COUNTIF(device.category = 'mobile') THEN 'desktop'
      ELSE 'mobile'
    END AS primary_device
  FROM {table}
  WHERE {suffix}
    AND user_pseudo_id IS NOT NULL
    AND device.category IN ('desktop', 'mobile')
  GROUP BY user_pseudo_id
),

{ecommerce_cte}

SELECT
  vd.user_pseudo_id        AS variant_user_pseudo_id,
  vd.experience_variant_label,
  ed.purchase_revenue,
  ed.total_item_quantity,
  ed.transaction_id
FROM variant_data vd
{join_type} ecommerce_data ed ON vd.user_pseudo_id = ed.user_pseudo_id
LEFT JOIN device_data       dd ON vd.user_pseudo_id = dd.device_user_pseudo_id
WHERE ('{p.device_filter}' = 'all' OR dd.primary_device = '{p.device_filter}')
ORDER BY ed.purchase_revenue DESC{limit_clause};
"""
