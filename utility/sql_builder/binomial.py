"""Binomial experiment export SQL (reads events_* directly)."""
from __future__ import annotations

from . import _foe
from ._foe import _foe_experiments, _foe_binomial_params, _warn_foe_fallback
from ._common import _table_ref, _suffix_filter, _variant_case_block
from .params import BinomialParams


def build_binomial(p: BinomialParams, limit: int = 0) -> str:
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_binomial(_foe_binomial_params(p), limit=limit)
        except Exception as e:
            _warn_foe_fallback("build_binomial", e)
    return _native_build_binomial(p, limit)


def _native_build_binomial(p: BinomialParams, limit: int = 0) -> str:
    table  = _table_ref(p.project, p.dataset)
    suffix = _suffix_filter(p.start_date, p.end_date)
    suffix_e = _suffix_filter(p.start_date, p.end_date, alias="e")
    exp    = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{s}'" for s in all_variant_strings)

    if p.match_strategy == "like":
        exp_filter = f"AND params.value.string_value LIKE '%{exp.prefix}%'"
    else:
        exp_filter = f"AND params.value.string_value IN ({variant_in_list})"

    # CASE WHEN in variant_data operates on exp_variant_string (extracted from
    # user_initial_exposure), not directly on params.value.string_value.
    case_block = _variant_case_block(exp, p.match_strategy, source_col="exp_variant_string")

    # -----------------------------------------------------------------------
    # Exposure CTEs
    # Always use user_initial_exposure + ROW_NUMBER to guarantee one row per
    # user (deduplicates repeated exposures, preventing fan-out in downstream
    # joins). When post_exposure_filter is on, first_exposure_timestamp is
    # carried into variant_data so event CTEs can filter against it.
    # -----------------------------------------------------------------------
    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""

    exposure_ctes = f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    params.value.string_value AS exp_variant_string,
    event_timestamp,
    ROW_NUMBER() OVER (
      PARTITION BY user_pseudo_id
      ORDER BY event_timestamp ASC
    ) AS rn
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = '{p.param_key}'
    AND params.value.string_value IS NOT NULL
    {exp_filter}
),

variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    {ts_col}
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1
),
"""

    # -----------------------------------------------------------------------
    # Conditional CTEs — ecommerce, device, optional KPIs
    # When post_exposure_filter is on: event CTEs join variant_data to filter
    # purchases/events to those occurring after first exposure.
    # device_data is exempt — device category is a user attribute, not a
    # timestamped event.
    # -----------------------------------------------------------------------
    ecommerce_cte  = ""
    ecommerce_join = ""
    device_cte     = ""
    device_join    = ""
    optional_ctes  = ""
    optional_joins = ""

    need_ecommerce = p.kpi_transactions or p.kpi_aov

    if need_ecommerce:
        if p.post_exposure_filter:
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    e.user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(e.ecommerce.purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT e.ecommerce.transaction_id) AS transaction_id
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE {suffix_e}
    AND e.event_name = 'purchase'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(ecommerce.purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT ecommerce.transaction_id) AS transaction_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'purchase'
    AND user_pseudo_id IS NOT NULL
  GROUP BY user_pseudo_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"

    if p.kpi_device_split:
        # Device is a user attribute — no post-exposure filter applied.
        device_cte = f"""
device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device.category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device.category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM {table}
  WHERE {suffix}
  GROUP BY user_pseudo_id
),
"""
        device_join = "  LEFT JOIN device_data dd ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id\n"

    if p.kpi_add_to_cart:
        if p.post_exposure_filter:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT e.user_pseudo_id AS atc_user_pseudo_id
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE {suffix_e}
    AND e.event_name = 'add_to_cart'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'add_to_cart'
    AND user_pseudo_id IS NOT NULL
  GROUP BY user_pseudo_id
),
"""
        optional_joins += "  LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id\n"

    if p.kpi_login:
        if p.post_exposure_filter:
            optional_ctes += f"""
login_data AS (
  SELECT e.user_pseudo_id AS login_user_pseudo_id, 1 AS has_logged_in
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id,
  UNNEST(e.event_params) AS ep
  WHERE {suffix_e}
    AND e.event_name = 'page_view'
    AND ep.key = 'page_location'
    AND ep.value.string_value LIKE '%/customer/account/login%'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY 1
),
"""
        else:
            optional_ctes += f"""
login_data AS (
  SELECT user_pseudo_id AS login_user_pseudo_id, 1 AS has_logged_in
  FROM {table}, UNNEST(event_params) AS ep
  WHERE {suffix}
    AND event_name = 'page_view'
    AND ep.key = 'page_location'
    AND ep.value.string_value LIKE '%/customer/account/login%'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),
"""
        optional_joins += "  LEFT JOIN login_data ld ON vd.variant_user_pseudo_id = ld.login_user_pseudo_id\n"

    if p.kpi_create_account:
        if p.post_exposure_filter:
            optional_ctes += f"""
create_account_data AS (
  SELECT e.user_pseudo_id AS create_user_pseudo_id, 1 AS has_created_account
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id,
  UNNEST(e.event_params) AS ep
  WHERE {suffix_e}
    AND e.event_name = 'page_view'
    AND ep.key = 'page_location'
    AND ep.value.string_value LIKE '%/customer/account/register%'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY 1
),
"""
        else:
            optional_ctes += f"""
create_account_data AS (
  SELECT user_pseudo_id AS create_user_pseudo_id, 1 AS has_created_account
  FROM {table}, UNNEST(event_params) AS ep
  WHERE {suffix}
    AND event_name = 'page_view'
    AND ep.key = 'page_location'
    AND ep.value.string_value LIKE '%/customer/account/register%'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),
"""
        optional_joins += "  LEFT JOIN create_account_data cd ON vd.variant_user_pseudo_id = cd.create_user_pseudo_id\n"

    if p.kpi_ideal:
        if p.post_exposure_filter:
            optional_ctes += f"""
ideal_users AS (
  SELECT DISTINCT e.user_pseudo_id
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id,
  UNNEST(e.event_params) AS params
  WHERE {suffix_e}
    AND e.event_name = 'add_payment_info'
    AND params.key = 'payment_type'
    AND params.value.string_value LIKE '%iDEAL%'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
),
"""
        else:
            optional_ctes += f"""
ideal_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND event_name = 'add_payment_info'
    AND params.key = 'payment_type'
    AND params.value.string_value LIKE '%iDEAL%'
    AND user_pseudo_id IS NOT NULL
),
"""
        optional_joins += "  LEFT JOIN ideal_users iu ON vd.variant_user_pseudo_id = iu.user_pseudo_id\n"

    # -----------------------------------------------------------------------
    # final_data SELECT list — only include columns whose CTEs are present.
    # -----------------------------------------------------------------------
    final_cols = [
        "    vd.variant_user_pseudo_id",
        "    vd.experience_variant_label",
    ]
    if need_ecommerce:
        final_cols += [
            "    ed.transaction_id  AS transaction_id",
            "    ed.purchase_revenue AS purchase_revenue",
        ]
    if p.kpi_device_split:
        final_cols += [
            "    dd.is_mobile_user",
            "    dd.is_desktop_user",
        ]
    if p.kpi_add_to_cart:
        final_cols.append(
            "    CASE WHEN atc.atc_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS has_added_to_cart"
        )
    if p.kpi_ideal:
        final_cols.append(
            "    CASE WHEN iu.user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS paid_with_ideal"
        )
    if p.kpi_login:
        final_cols.append("    COALESCE(ld.has_logged_in, 0) AS has_logged_in")
    if p.kpi_create_account:
        final_cols.append("    COALESCE(cd.has_created_account, 0) AS has_created_account")

    final_select = ",\n".join(final_cols)

    # -----------------------------------------------------------------------
    # Outer aggregated SELECT — plain column names, no table alias prefixes.
    # -----------------------------------------------------------------------
    select_cols = [
        "  experience_variant_label",
        "  COUNT(DISTINCT variant_user_pseudo_id) AS visitors",
    ]
    if p.kpi_transactions:
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS users_with_transaction",
            "  SUM(CASE WHEN transaction_id IS NOT NULL THEN transaction_id ELSE 0 END) AS total_transactions",
        ]
    if p.kpi_aov:
        select_cols.append(
            "  ROUND(SUM(purchase_revenue) / NULLIF(SUM(CASE WHEN transaction_id IS NOT NULL THEN transaction_id ELSE 0 END), 0), 2) AS average_order_value"
        )
    if p.kpi_device_split:
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 THEN variant_user_pseudo_id END) AS mobile_users",
            "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 THEN variant_user_pseudo_id END) AS desktop_users",
        ]
        if p.kpi_transactions:
            select_cols += [
                "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 AND transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS mobile_buyers",
                "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 AND transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS desktop_buyers",
            ]
    if p.kpi_add_to_cart:
        select_cols.append("  SUM(has_added_to_cart) AS add_to_cart")
    if p.kpi_ideal:
        select_cols.append("  SUM(paid_with_ideal) AS paid_with_ideal")
    if p.kpi_login:
        select_cols.append("  SUM(has_logged_in) AS login_page_visits")
    if p.kpi_create_account:
        select_cols.append("  SUM(has_created_account) AS account_creation_page_visits")

    select_block = ",\n".join(select_cols)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    return f"""-- Binomial experiment export
DECLARE start_date STRING DEFAULT '{p.start_date}';
DECLARE end_date   STRING DEFAULT '{p.end_date}';

WITH
{exposure_ctes}{ecommerce_cte}{device_cte}{optional_ctes}
final_data AS (
  SELECT
{final_select}
  FROM variant_data vd
{ecommerce_join}{device_join}{optional_joins}  WHERE vd.experience_variant_label != 'Other'
)

SELECT
{select_block}
FROM final_data
GROUP BY experience_variant_label
ORDER BY experience_variant_label{limit_clause};
"""
