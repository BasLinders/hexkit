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

from . import _foe
from ._foe import (
    _foe_experiments,
    _foe_binomial_params,
    _foe_continuous_params,
    _warn_foe_fallback,
)
from ._common import _table_ref, _suffix_filter, _variant_case_block
from .params import BinomialParams, ContinuousParams, CUSTOM_KPI_COLUMN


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
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_shared_scan_select(
                project, dataset, start_date, end_date, param_key,
                need_page_location=need_page_location,
                need_payment_type=need_payment_type,
            )
        except Exception as e:
            _warn_foe_fallback("build_shared_scan_select", e)
    return _native_build_shared_scan_select(
        project, dataset, start_date, end_date, param_key,
        need_page_location=need_page_location, need_payment_type=need_payment_type,
    )


def _native_build_shared_scan_select(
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
    table = _table_ref(project, dataset)
    suffix = _suffix_filter(start_date, end_date)

    optional_cols = ""
    if need_page_location:
        optional_cols += """,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = 'page_location'
     LIMIT 1) AS page_location"""
    if need_payment_type:
        optional_cols += """,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = 'payment_type'
     LIMIT 1) AS payment_type"""

    return f"""SELECT
    user_pseudo_id,
    event_name,
    event_timestamp,
    ecommerce.transaction_id      AS transaction_id,
    ecommerce.purchase_revenue    AS purchase_revenue,
    ecommerce.total_item_quantity AS total_item_quantity,
    device.category               AS device_category,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = '{param_key}'
     LIMIT 1) AS exp_variant_string{optional_cols}
  FROM {table}
  WHERE {suffix}
    AND user_pseudo_id IS NOT NULL"""


def _shared_scan_user_filter(filter_type: Optional[str], filter_value: str) -> str:
    """
    Optional filtered_users CTE, sourced from shared_scan rather than a fresh
    table scan — shared_scan already carries every event row (incl.
    event_name) in the date range, so an "event" filter is free; a
    "contains"/"regex" filter needs shared_scan's optional page_location
    column (see experiment_shared_scan_flags). Returns "" when disabled, and
    the CTE body WITHOUT a trailing comma or trailing newline — callers splice
    it into their own CTE chain and add a comma only if something follows it.

    "contains"/"regex" is restricted to event_name = 'page_view', matching
    _baseline_user_filter and the "Page URL — contains/regex... matches
    page_view's page_location" UI copy (see render_user_filter). Without this,
    shared_scan's page_location column — populated for ANY event that happens
    to carry that param, e.g. click/scroll/video/file_download under GA4's
    enhanced measurement — would scope the main experiment population
    differently than the pre-test baseline population built from the same
    filter UI, silently undermining the baseline-vs-experiment comparison
    Pre-Test Analysis exists for.
    """
    if not (filter_type and filter_value):
        return ""
    if filter_type == "event":
        condition = f"event_name = '{filter_value}'"
    elif filter_type == "regex":
        condition = f"event_name = 'page_view' AND REGEXP_CONTAINS(page_location, r'{filter_value}')"
    else:
        condition = f"event_name = 'page_view' AND page_location LIKE '%{filter_value}%'"
    return f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM shared_scan
  WHERE {condition}
)"""


def build_binomial_from_shared_scan(p: BinomialParams) -> str:
    """
    Same output as build_binomial, but every CTE reads FROM shared_scan
    instead of independently re-scanning the raw table. Returns the CTE
    chain body WITHOUT a leading `WITH` keyword or trailing semicolon —
    the caller prepends `WITH shared_scan AS (...),` (single output) or
    `WITH ` (shared_scan already a temp table, two-output session case).

    foe.data note: foe/data/sql/experiments.py was ported from an earlier
    version of this module's _shared_scan_user_filter, before it gained its
    own event_name = 'page_view' scoping for "contains"/"regex" filters (see
    that function's docstring). Both backends now agree -- this module's
    smoke test confirmed byte-for-byte parity across every mode once this
    file caught up, with no remaining intentional difference.
    """
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_binomial_from_shared_scan(_foe_binomial_params(p))
        except Exception as e:
            _warn_foe_fallback("build_binomial_from_shared_scan", e)
    return _native_build_binomial_from_shared_scan(p)


def _native_build_binomial_from_shared_scan(p: BinomialParams) -> str:
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{s}'" for s in all_variant_strings)

    if p.match_strategy == "like":
        exp_filter = f"AND exp_variant_string LIKE '%{exp.prefix}%'"
    else:
        exp_filter = f"AND exp_variant_string IN ({variant_in_list})"

    case_block = _variant_case_block(exp, p.match_strategy, source_col="exp_variant_string")

    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""

    exposure_ctes = f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    event_timestamp,
    ROW_NUMBER() OVER (
      PARTITION BY user_pseudo_id
      ORDER BY event_timestamp ASC
    ) AS rn
  FROM shared_scan
  WHERE exp_variant_string IS NOT NULL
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
    SUM(e.purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT e.transaction_id) AS transaction_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'purchase'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT transaction_id) AS transaction_id
  FROM shared_scan
  WHERE event_name = 'purchase'
  GROUP BY user_pseudo_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"

    if p.kpi_device_split:
        device_cte = f"""
device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device_category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device_category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM shared_scan
  GROUP BY user_pseudo_id
),
"""
        device_join = "  LEFT JOIN device_data dd ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id\n"

    if p.kpi_add_to_cart:
        if p.post_exposure_filter:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT e.user_pseudo_id AS atc_user_pseudo_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'add_to_cart'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM shared_scan
  WHERE event_name = 'add_to_cart'
  GROUP BY user_pseudo_id
),
"""
        optional_joins += "  LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id\n"

    if p.custom_kpi_event:
        custom_event_escaped = p.custom_kpi_event.replace("\\", "\\\\").replace("'", "\\'")
        if p.post_exposure_filter:
            optional_ctes += f"""
custom_kpi_data AS (
  SELECT e.user_pseudo_id AS custom_kpi_user_pseudo_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = '{custom_event_escaped}'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            optional_ctes += f"""
custom_kpi_data AS (
  SELECT user_pseudo_id AS custom_kpi_user_pseudo_id
  FROM shared_scan
  WHERE event_name = '{custom_event_escaped}'
  GROUP BY user_pseudo_id
),
"""
        optional_joins += "  LEFT JOIN custom_kpi_data ck ON vd.variant_user_pseudo_id = ck.custom_kpi_user_pseudo_id\n"

    if p.kpi_login:
        if p.post_exposure_filter:
            optional_ctes += f"""
login_data AS (
  SELECT e.user_pseudo_id AS login_user_pseudo_id, 1 AS has_logged_in
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'page_view'
    AND e.page_location LIKE '%/customer/account/login%'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY 1
),
"""
        else:
            optional_ctes += f"""
login_data AS (
  SELECT user_pseudo_id AS login_user_pseudo_id, 1 AS has_logged_in
  FROM shared_scan
  WHERE event_name = 'page_view'
    AND page_location LIKE '%/customer/account/login%'
  GROUP BY 1
),
"""
        optional_joins += "  LEFT JOIN login_data ld ON vd.variant_user_pseudo_id = ld.login_user_pseudo_id\n"

    if p.kpi_create_account:
        if p.post_exposure_filter:
            optional_ctes += f"""
create_account_data AS (
  SELECT e.user_pseudo_id AS create_user_pseudo_id, 1 AS has_created_account
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'page_view'
    AND e.page_location LIKE '%/customer/account/register%'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY 1
),
"""
        else:
            optional_ctes += f"""
create_account_data AS (
  SELECT user_pseudo_id AS create_user_pseudo_id, 1 AS has_created_account
  FROM shared_scan
  WHERE event_name = 'page_view'
    AND page_location LIKE '%/customer/account/register%'
  GROUP BY 1
),
"""
        optional_joins += "  LEFT JOIN create_account_data cd ON vd.variant_user_pseudo_id = cd.create_user_pseudo_id\n"

    if p.kpi_ideal:
        if p.post_exposure_filter:
            optional_ctes += f"""
ideal_users AS (
  SELECT DISTINCT e.user_pseudo_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'add_payment_info'
    AND e.payment_type LIKE '%iDEAL%'
    AND e.event_timestamp >= vd.first_exposure_timestamp
),
"""
        else:
            optional_ctes += f"""
ideal_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM shared_scan
  WHERE event_name = 'add_payment_info'
    AND payment_type LIKE '%iDEAL%'
),
"""
        optional_joins += "  LEFT JOIN ideal_users iu ON vd.variant_user_pseudo_id = iu.user_pseudo_id\n"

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
    if p.custom_kpi_event:
        final_cols.append(
            "    CASE WHEN ck.custom_kpi_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS has_custom_conversion"
        )

    final_select = ",\n".join(final_cols)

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
    if p.custom_kpi_event:
        select_cols.append(f"  SUM(has_custom_conversion) AS {CUSTOM_KPI_COLUMN}")

    select_block = ",\n".join(select_cols)

    filter_cte = _shared_scan_user_filter(p.filter_type, p.filter_value)
    filter_cte_block = f"{filter_cte},\n" if filter_cte else ""
    filter_join = (
        "  INNER JOIN filtered_users fu ON vd.variant_user_pseudo_id = fu.user_pseudo_id\n"
        if filter_cte else ""
    )

    return f"""{exposure_ctes}{ecommerce_cte}{device_cte}{optional_ctes}{filter_cte_block}
final_data AS (
  SELECT
{final_select}
  FROM variant_data vd
{ecommerce_join}{device_join}{optional_joins}{filter_join}  WHERE vd.experience_variant_label != 'Other'
)

SELECT
{select_block}
FROM final_data
GROUP BY experience_variant_label
ORDER BY experience_variant_label"""


def build_continuous_from_shared_scan(p: ContinuousParams) -> str:
    """
    Same output as build_continuous, but sourced from shared_scan instead of
    independently scanning the raw table twice (single_scan + device_data).
    Returns the CTE chain body WITHOUT a leading `WITH` keyword or trailing
    semicolon — see build_binomial_from_shared_scan for the wrapping contract
    (including its foe.data note on the "contains"/"regex" filter fix).
    """
    if _foe.USING_FOE_BACKEND:
        try:
            return _foe_experiments.build_continuous_from_shared_scan(_foe_continuous_params(p))
        except Exception as e:
            _warn_foe_fallback("build_continuous_from_shared_scan", e)
    return _native_build_continuous_from_shared_scan(p)


def _native_build_continuous_from_shared_scan(p: ContinuousParams) -> str:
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

    filter_cte = _shared_scan_user_filter(p.filter_type, p.filter_value)
    ecommerce_trailer = f",\n{filter_cte}\n" if filter_cte else "\n"
    filter_join = (
        "INNER JOIN filtered_users fu ON vd.user_pseudo_id = fu.user_pseudo_id\n"
        if filter_cte else ""
    )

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
    e.transaction_id,
    SUM(e.purchase_revenue)    AS purchase_revenue,
    SUM(e.total_item_quantity) AS total_item_quantity
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.user_pseudo_id
  WHERE e.event_name = 'purchase'
    AND e.purchase_revenue IS NOT NULL
    AND e.purchase_revenue <> 0.0
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id, e.transaction_id
)"""
    else:
        ecommerce_cte = """ecommerce_data AS (
  SELECT
    user_pseudo_id,
    transaction_id,
    SUM(purchase_revenue)    AS purchase_revenue,
    SUM(total_item_quantity) AS total_item_quantity
  FROM shared_scan
  WHERE event_name = 'purchase'
    AND purchase_revenue IS NOT NULL
    AND purchase_revenue <> 0.0
  GROUP BY user_pseudo_id, transaction_id
)"""

    return f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    event_timestamp,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM shared_scan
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
      WHEN COUNTIF(device_category = 'desktop') >= COUNTIF(device_category = 'mobile') THEN 'desktop'
      ELSE 'mobile'
    END AS primary_device
  FROM shared_scan
  WHERE device_category IN ('desktop', 'mobile')
  GROUP BY user_pseudo_id
),

{ecommerce_cte}{ecommerce_trailer}
SELECT
  vd.user_pseudo_id        AS variant_user_pseudo_id,
  vd.experience_variant_label,
  ed.purchase_revenue,
  ed.total_item_quantity,
  ed.transaction_id
FROM variant_data vd
{join_type} ecommerce_data ed ON vd.user_pseudo_id = ed.user_pseudo_id
LEFT JOIN device_data       dd ON vd.user_pseudo_id = dd.device_user_pseudo_id
{filter_join}WHERE ('{p.device_filter}' = 'all' OR dd.primary_device = '{p.device_filter}')
ORDER BY ed.purchase_revenue DESC"""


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
