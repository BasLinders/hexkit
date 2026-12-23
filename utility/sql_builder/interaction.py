"""Interaction export SQL (several concurrent A/B experiments)."""
from __future__ import annotations

from . import _foe
from ._foe import (
    _foe_experiments,
    _FoeInteractionExtractionParams,
    _foe_connection,
    _foe_date_range,
    _foe_experiment_list,
    _warn_foe_fallback,
)
from ._common import _table_ref, _suffix_filter
from .params import InteractionParams


def build_interaction(p: InteractionParams, limit: int = 0) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
            fp = _FoeInteractionExtractionParams(
                connection=_foe_connection(p.project, p.dataset),
                date_range=_foe_date_range(p.start_date, p.end_date),
                param_key=p.param_key,
                experiments=_foe_experiment_list(p.experiments),
                kpi_transactions=p.kpi_transactions,
                kpi_add_to_cart=p.kpi_add_to_cart,
            )
            return _foe_experiments.build_interaction(fp, limit=limit)
        except Exception as e:
            _warn_foe_fallback("build_interaction", e)
    return _native_build_interaction(p, limit)


def _native_build_interaction(p: InteractionParams, limit: int = 0) -> str:
    table = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    n = len(p.experiments)

    # Collect all variant strings for the IN filter
    all_strings = []
    for exp in p.experiments:
        for v in exp.variants:
            if v.string:
                all_strings.append(f"NULLIF('{v.string}', '')")
    in_clause = ", ".join(all_strings)

    # Build CONCAT CASE WHEN for each experiment
    concat_cases = []
    for exp in p.experiments:
        a_str = next((v.string for v in exp.variants if v.label == "A"), "")
        b_str = next((v.string for v in exp.variants if v.label == "B"), "")
        concat_cases.append(
            f"      CASE\n"
            f"        WHEN '{a_str}' = '' AND '{b_str}' = '' THEN ''\n"
            f"        WHEN '{a_str}' IN UNNEST(seen_variants) THEN 'A'\n"
            f"        WHEN '{b_str}' IN UNNEST(seen_variants) THEN 'B'\n"
            f"        ELSE '_'\n"
            f"      END"
        )
    concat_block = ",\n".join(concat_cases)

    select_cols = ["  experience_variant_label", "  COUNT(DISTINCT variant_user_pseudo_id) AS total_users"]
    if p.kpi_transactions:
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN ed.transaction_id IS NOT NULL THEN cu.variant_user_pseudo_id END) AS users_with_transaction",
            "  COUNT(DISTINCT ed.transaction_id) AS total_transactions",
        ]
    if p.kpi_add_to_cart:
        select_cols.append("  COUNT(DISTINCT CASE WHEN atc.atc_user_pseudo_id IS NOT NULL THEN cu.variant_user_pseudo_id END) AS add_to_cart")

    select_block = ",\n".join(select_cols)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    ecommerce_cte = ""
    ecommerce_join = ""
    atc_cte = ""
    atc_join = ""

    if p.kpi_transactions:
        ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(ecommerce.purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT ecommerce.transaction_id) AS transaction_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'purchase'
  GROUP BY user_pseudo_id, ecommerce.transaction_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON cu.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"

    if p.kpi_add_to_cart:
        atc_cte = f"""
add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'add_to_cart'
  GROUP BY user_pseudo_id
),
"""
        atc_join = "  LEFT JOIN add_to_cart_data atc ON cu.variant_user_pseudo_id = atc.atc_user_pseudo_id\n"

    return f"""-- Interaction export — {n} experiment(s)
DECLARE start_date         STRING DEFAULT '{p.start_date}';
DECLARE end_date           STRING DEFAULT '{p.end_date}';
DECLARE event_parameter_key STRING DEFAULT '{p.param_key}';

WITH
variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    ARRAY_AGG(DISTINCT params.value.string_value) AS seen_variants
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = event_parameter_key
    AND params.value.string_value IN ({in_clause})
  GROUP BY user_pseudo_id
),

classified_users AS (
  SELECT
    variant_user_pseudo_id,
    CONCAT(
{concat_block}
    ) AS experience_variant_label
  FROM variant_data
),
{ecommerce_cte}{atc_cte}
aggregated_data AS (
  SELECT
{select_block}
  FROM classified_users cu
{ecommerce_join}{atc_join}  WHERE experience_variant_label != ''
  GROUP BY experience_variant_label
)

SELECT * FROM aggregated_data
ORDER BY experience_variant_label{limit_clause};
"""
