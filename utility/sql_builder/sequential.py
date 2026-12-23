"""Sequential test export SQL (with optional cumulative persistence table)."""
from __future__ import annotations

from . import _foe
from ._foe import (
    _foe_experiments,
    _FoeSequentialExtractionParams,
    _foe_connection,
    _foe_date_range,
    _foe_experiment_list,
    _warn_foe_fallback,
)
from ._common import _table_ref, _suffix_filter
from .params import SequentialParams


def build_sequential(p: SequentialParams, limit: int = 0) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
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
        except Exception as e:
            _warn_foe_fallback("build_sequential", e)
    return _native_build_sequential(p, limit)


def _native_build_sequential(p: SequentialParams, limit: int = 0) -> str:
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{s}'" for s in all_variant_strings)

    case_lines = []
    for v in exp.variants:
        case_lines.append(f"      WHEN exp_variant_string = '{v.string}' THEN '{v.label}'")
    case_block = "\n".join(case_lines)

    cumulative_table = f"`{p.cumulative_table}`" if p.cumulative_table else "`project.dataset.cumulative_test_data`"

    persistence_flag = str(p.use_persistence).upper()
    reset_flag = str(p.reset_cumulative_data).upper()

    optional_cols_extract = ""
    optional_cols_schema = ""
    if p.kpi_ideal:
        optional_cols_schema += "  paid_with_ideal INT64,\n"
        optional_cols_extract += "  CASE WHEN iu.user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS paid_with_ideal,\n"

    if p.kpi_login:
        optional_cols_schema += "  has_logged_in INT64,\n"
        optional_cols_extract += "  COALESCE(ld.has_logged_in, 0) AS has_logged_in,\n"

    final_selects = ["  experience_variant_label", "  COUNT(DISTINCT variant_user_pseudo_id) AS visitors"]
    if p.kpi_transactions:
        final_selects += [
            "  COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS users_with_transaction",
            "  SUM(transaction_id) AS total_transactions",
        ]
    if p.kpi_aov:
        final_selects.append(
            "  ROUND(SUM(purchase_revenue) / NULLIF(COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END), 0), 2) AS average_order_value"
        )
    if p.kpi_device_split:
        final_selects += [
            "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 THEN variant_user_pseudo_id END) AS mobile_users",
            "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 THEN variant_user_pseudo_id END) AS desktop_users",
        ]
    if p.kpi_add_to_cart:
        final_selects.append("  COUNT(DISTINCT CASE WHEN added_to_cart = 1 THEN variant_user_pseudo_id END) AS add_to_cart")
    if p.kpi_ideal:
        final_selects.append("  COUNT(DISTINCT CASE WHEN paid_with_ideal = 1 THEN variant_user_pseudo_id END) AS paid_with_ideal")

    select_block = ",\n".join(final_selects)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    return f"""-- Sequential test export
DECLARE start_date           STRING DEFAULT '{p.start_date}';
DECLARE end_date             STRING DEFAULT '{p.end_date}';
DECLARE use_persistence      BOOL   DEFAULT {persistence_flag};
DECLARE reset_cumulative_data BOOL  DEFAULT {reset_flag};

--------------------------------------------------------------------------------
-- 1. TABLE MANAGEMENT
--------------------------------------------------------------------------------
IF use_persistence THEN
  CREATE TABLE IF NOT EXISTS {cumulative_table} (
    variant_user_pseudo_id STRING,
    experience_variant_label STRING,
    purchase_revenue FLOAT64,
    total_item_quantity INT64,
    transaction_id INT64,
    is_mobile_user INT64,
    is_desktop_user INT64,
    added_to_cart INT64,
{optional_cols_schema}    processed_at TIMESTAMP
  );
  IF reset_cumulative_data THEN
    TRUNCATE TABLE {cumulative_table};
  END IF;
END IF;

--------------------------------------------------------------------------------
-- 2. DATA EXTRACTION
--------------------------------------------------------------------------------
CREATE TEMP TABLE combined_new_data AS

WITH
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    params.value.string_value AS exp_variant_string,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = '{p.param_key}'
    AND params.value.string_value IN ({variant_in_list})
    AND user_pseudo_id IS NOT NULL
),

variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1
),

ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(ecommerce.purchase_revenue)          AS purchase_revenue,
    SUM(ecommerce.total_item_quantity)       AS total_item_quantity,
    COUNT(DISTINCT ecommerce.transaction_id) AS transaction_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'purchase'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),

add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'add_to_cart'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),

device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device.category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device.category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM {table}
  WHERE {suffix}
  GROUP BY 1
)

SELECT
  vd.variant_user_pseudo_id,
  vd.experience_variant_label,
  COALESCE(ed.purchase_revenue, 0)    AS purchase_revenue,
  COALESCE(ed.total_item_quantity, 0) AS total_item_quantity,
  ed.transaction_id,
  COALESCE(dd.is_mobile_user, 0)      AS is_mobile_user,
  COALESCE(dd.is_desktop_user, 0)     AS is_desktop_user,
  CASE WHEN atc.atc_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS added_to_cart,
{optional_cols_extract}  CURRENT_TIMESTAMP() AS processed_at
FROM variant_data vd
LEFT JOIN ecommerce_data   ed  ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id
LEFT JOIN device_data      dd  ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id
LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id
WHERE vd.experience_variant_label != 'Other';

--------------------------------------------------------------------------------
-- 3. CUMULATIVE UPDATE
--------------------------------------------------------------------------------
IF use_persistence THEN
  INSERT INTO {cumulative_table}
  SELECT * FROM combined_new_data
  WHERE variant_user_pseudo_id NOT IN (
    SELECT variant_user_pseudo_id FROM {cumulative_table}
  );
END IF;

--------------------------------------------------------------------------------
-- 4. FINAL AGGREGATION
--------------------------------------------------------------------------------
WITH final_source AS (
  SELECT * FROM combined_new_data       WHERE NOT use_persistence
  UNION ALL
  SELECT * FROM {cumulative_table} WHERE use_persistence
)

SELECT
{select_block}
FROM final_source
GROUP BY 1
ORDER BY 1{limit_clause};
"""
