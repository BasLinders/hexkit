"""
Continuous (revenue) analysis on row-level data: one row per visitor (RPV)
or per order (RPT), optionally winsorized.
"""
from __future__ import annotations

from typing import Literal, Optional

import pandas as pd

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
)
from foe.frequentist import risk as foe_risk
from foe.continuous import ContinuousMetricEngine

from utility.continuous_notes import (
    RATIO_TEST,
    heavy_tail_note,
    orders_note,
    ratio_group_stats,
    route_note,
    test_reason,
)

from .common import assess_decision_risk


def collapse_to_per_visitor(df: "pd.DataFrame", kpi: str = "purchase_revenue") -> "pd.DataFrame":
    """
    Collapses a raw continuous fetch to exactly one row per (variant, visitor),
    summing `kpi` across any separate orders a visitor placed in the date range.

    The automation page's continuous fetch (utility/automation_ui/fetch.py,
    build_continuous_from_shared_scan) is one row per (visitor, order) pair,
    not one row per visitor -- its
    ecommerce_data CTE groups by (user, transaction) to preserve per-order
    values for RPT mode, and the final SELECT joins that back to one-row-per-
    user variant_data on user_pseudo_id alone. A visitor with 2+ separate
    purchases in range therefore gets 2+ rows; non-buyers (NULL revenue from
    the LEFT JOIN, zero-filled here) get exactly one.

    Every "per visitor" computation -- RPV's mean and its significance test,
    a "how many visitors" count, revenue-per-visitor summaries, the future
    daily-visitor scale used for revenue projections -- needs one row per
    visitor, or it silently over-counts the population and under-counts
    revenue-per-visitor for any repeat purchaser. This is the one place that
    collapse happens; every one of those call sites should build on this
    (or on `df["variant_user_pseudo_id"].nunique()` for a plain count) rather
    than re-deriving it locally, so they can't drift out of sync on what
    "visitor" means.

    RPT mode wants the raw per-order rows instead (each order is its own
    observation) -- do not use this for that path.
    """
    work = df.copy()
    work[kpi] = pd.to_numeric(work[kpi], errors="coerce").fillna(0.0)
    return (
        work.groupby(["experience_variant_label", "variant_user_pseudo_id"], as_index=False)[kpi]
        .sum()
    )


def central_percentile_label(percentile: int) -> str:
    """UI label for the winsorizing percentile option.

    The value maps to FOE's "Central Percentile": the central share of the
    non-zero values that is kept, e.g. 99 caps at the 0.5th and 99.5th
    percentiles (not at the 99th).
    """
    return f"Keep central {percentile}%"


def winsorize_continuous_data(
    df: "pd.DataFrame",
    kpi: str,
    method: Literal["Standard Deviation", "Percentile"],
    stdev: Optional[int] = None,
    percentile: Optional[int] = None,
) -> tuple["pd.DataFrame", Optional[float], Optional[float], str]:
    """
    Caps `kpi` via FOE's ContinuousMetricEngine.winsorize_series with
    exclude_zeros=True: the caps come from the non-zero rows only and only
    non-zero rows are capped, so zero-revenue visitors stay at exactly 0
    rather than being pulled up to a positive lower bound. Also used by
    the User Level Analysis page (utility/user_level_analysis_ui/analysis.py).

    Returns (frame, lower_cap, upper_cap, description). The caps are None when
    no capping was applied (no non-zero values, or zero spread under the
    standard-deviation method); FOE itself would return 0.0 caps there.
    """
    df_copy = df.copy()
    nonzero_mask = df_copy[kpi] != 0
    nonzero_values = df_copy.loc[nonzero_mask, kpi]

    if nonzero_values.empty:
        return df_copy, None, None, "No non-zero values to compute bounds from — no capping applied"

    if method == "Standard Deviation":
        stdev = stdev or 3
        if nonzero_values.std() == 0:
            return df_copy, None, None, "Standard deviation of non-zero values is zero — no capping applied"
        foe_method, param = "Standard Deviation", float(stdev)
        description = f"{stdev} standard deviations from the mean (non-zero rows)"
    else:
        percentile = percentile or 95
        lower_p = (100.0 - percentile) / 2.0
        foe_method, param = "Central Percentile", float(percentile)
        description = (
            f"{central_percentile_label(percentile).lower()}: the {lower_p:.1f}th and "
            f"{100.0 - lower_p:.1f}th percentiles (non-zero rows)"
        )

    clipped, lower_cap, upper_cap = ContinuousMetricEngine.winsorize_series(
        df_copy[kpi], method=foe_method, param=param, exclude_zeros=True,
    )
    # Only non-zero rows can change; assigning just those keeps the column's
    # dtype the same as before the FOE call.
    df_copy.loc[nonzero_mask, kpi] = pd.Series(clipped, index=df_copy.index)[nonzero_mask]
    return df_copy, lower_cap, upper_cap, description


def run_continuous_analysis(
    df: "pd.DataFrame",
    control_label: str,
    variation_label: str,
    daily_visitors: float,
    projection_days: int,
    confidence_level: float = 0.95,
    kpi: str = "purchase_revenue",
    mode: Literal["rpv", "rpt"] = "rpv",
    winsorize_method: Optional[Literal["Standard Deviation", "Percentile"]] = None,
    winsorize_stdev: Optional[int] = None,
    winsorize_percentile: Optional[int] = None,
    power: float = 0.80,
    prior: float = foe_risk.DEFAULT_PRIOR,
) -> dict:
    """
    Runs the FOE ContinuousMetricEngine on row-level revenue data via the
    heuristic route, which FOE (3.2.0, docs/risk-flags.md) recommends for
    revenue: when every variant's positive values look lognormal it uses the
    lognormal test of means, which keeps its error rate on skewed revenue far
    better than the Gamma route (up to 7.1% against up to 31% at a nominal 5%
    with small, unequal variants); otherwise D'Agostino / Levene pick ANOVA or
    Welch's ANOVA. The count-data gate is switched off: revenue is never a
    count KPI, even when it is booked in whole euros. The main result
    (p_value / is_significant) is that test of means. The returned
    distribution_* fields (a rank test, not reported on mostly-zero RPV data,
    where the two-part breakdown takes its place) only say the distributions
    differ and are never used for significance or the business case. Also
    computes a revenue-impact projection: per visitor on the lognormal route
    from the test's own interval (interval_method "lognormal"), otherwise
    from the delta method ("delta").

    The automation page's continuous fetch (utility/automation_ui/fetch.py)
    always uses the "all_users" (LEFT JOIN)
    query mode, so every exposed visitor gets at least one row, non-buyers as
    NULL revenue (zero-filled below) rather than dropped. A visitor who placed
    more than one separate order within the date range gets *multiple* rows,
    though — one per transaction, from the underlying SQL's per-order grain —
    so the raw fetch is really "one row per (visitor, order)", not "one row
    per visitor". That distinction matters differently per mode:

    mode="rpv" (revenue per visitor): needs exactly one row per visitor
    (AnalysisUnit.PER_VISITOR — FOE's own hurdle model assumes the group mean
    already averages over every visitor). Rows are first collapsed to one per
    (variant, visitor) by summing revenue, so a repeat purchaser contributes
    their total spend as a single observation instead of being counted (and
    weighted in the significance test) once per order.
    mode="rpt" (revenue per transaction): the raw per-order grain *is* what's
    wanted — only buyers should count, so zero-revenue rows are stripped
    before analysis (AnalysisUnit.PER_TRANSACTION) — isolates the order-value
    effect alone. variant_user_pseudo_id is passed as FOE's unit_col, so FOE
    tests the ratio of totals (revenue over orders per variant) with the
    delta method, the buyer as the unit: a repeat buyer's orders are related,
    and testing them as independent rows rejects in up to 35% of experiments
    at a nominal 5%. The SQL assigns each visitor to their first-exposure
    variant only, so no unit is in two variants (FOE refuses that). The
    business case gets the ratio as the value per order, with its delta-method
    standard error (ratio_group_stats).

    Each variant's total exposed visitor count (visitor_counts) is always the
    count of *distinct* visitors, regardless of mode — computed before any
    mode-specific collapsing/stripping, since FOE's PER_TRANSACTION business
    case needs a true visitor count (not an order count) to derive an order
    rate (n orders / total visitors); a repeat purchaser's extra rows must not
    inflate it.

    Always two-sided, with no tail parameter: FOE's tests of means here are
    two-sided (the F tests, and the lognormal test's equal-tailed p-value),
    so "significant" has no single direction; the direction comes from the
    group means. The business-case CI
    is two-sided too, so it agrees with the test.
    """
    alternative = AlternativeHypothesis.TWO_SIDED
    alpha = 1.0 - confidence_level

    # per_visitor is already collapsed to one row per (variant, visitor), so
    # a plain per-variant row count on it IS the true visitor_counts -- no
    # separate nunique() needed, and it can't drift from what the RPV branch
    # below actually analyzes since both come from the same collapse.
    per_visitor = collapse_to_per_visitor(df, kpi)
    visitor_counts = per_visitor.groupby("experience_variant_label").size().to_dict()

    work = df.copy()
    work[kpi] = pd.to_numeric(work[kpi], errors="coerce").fillna(0.0)

    if mode == "rpt":
        work = work[work[kpi] != 0.0]
        unit = AnalysisUnit.PER_TRANSACTION
        unit_col = "variant_user_pseudo_id"
    else:
        work = per_visitor
        unit = AnalysisUnit.PER_VISITOR
        unit_col = None  # already one row per visitor

    winsorize_info = None
    if winsorize_method:
        work, lower_cap, upper_cap, cap_description = winsorize_continuous_data(
            work, kpi, winsorize_method, winsorize_stdev, winsorize_percentile,
        )
        winsorize_info = {
            "method": winsorize_method,
            "lower_cap": lower_cap,
            "upper_cap": upper_cap,
            "description": cap_description,
        }

    config = ContinuousMetricConfig(
        kpi=kpi,
        group_col="experience_variant_label",
        approach=ContinuousApproach.HEURISTIC,
        unit=unit,
        unit_col=unit_col,
        control_label=control_label,
        alpha=alpha,
        # Revenue is never a count KPI: switch the count-data gate off, or
        # whole-euro revenue with few distinct values per row would be routed
        # to the count test (only a constant integer column still passes).
        count_max_unique=1,
        count_max_unique_ratio=1e-12,
    )
    engine = ContinuousMetricEngine()
    result = engine.run_comparison_suite(work, config)

    if result.test_name == RATIO_TEST:
        group_stats = ratio_group_stats(result.summary_stats, "experience_variant_label")
    else:
        group_stats = {row["experience_variant_label"]: row for row in result.summary_stats}
    monetary_list = engine.run_business_case(
        group_stats=group_stats,
        control_label=control_label,
        unit=unit,
        daily_visitors=daily_visitors,
        visitor_counts=visitor_counts,
        alpha=alpha,
        alternative=alternative,
        projection_period=projection_days,
        # Two variants: the test of means decides. Never
        # result.distribution_is_significant (a shape/spread difference at
        # equal means is not a revenue effect).
        significance_by_variant={variation_label: result.is_significant},
        # Lognormal route: project from the test's own interval (per visitor
        # only; per transaction the order rates also enter the interval).
        mean_comparisons=result.mean_comparisons if unit == AnalysisUnit.PER_VISITOR else None,
    )
    monetary = next(
        (m for m in monetary_list if m["variant"] == variation_label),
        monetary_list[0] if monetary_list else None,
    )

    monetary_conclusion = (
        ContinuousMetricEngine.generate_monetary_conclusion(
            variant_name=variation_label,
            monetary_result=monetary,
            is_significant=result.is_significant,
        )
        if monetary else None
    )

    decision_risk = assess_decision_risk(result.p_value, alternative, alpha, power, prior)

    return {
        "method": "continuous",
        "mode": mode,
        "kpi": kpi,
        "test_name": result.test_name,
        # Why the heuristic route picked this test: a plain line, and the
        # technical reason User Level Analysis also shows.
        "route_note": route_note(result, work, kpi),
        "test_reason": test_reason(result),
        "p_value": result.p_value,
        "is_significant": result.is_significant,
        "conclusion": result.conclusion,
        "monetary_conclusion": monetary_conclusion,
        "summary_stats": result.summary_stats,
        "effect_on_revenue": monetary["point_estimate"] if monetary else 0.0,
        "effect_on_revenue_ci": (monetary["ci_low"], monetary["ci_high"]) if monetary else (0.0, 0.0),
        "interval_method": monetary.get("interval_method") if monetary else None,
        # Lognormal route: the variant's mean against the control's, with
        # intervals at confidence_level from the test's draws. Ratio test
        # (RPT): the value per order, with Fieller's interval for the ratio.
        "mean_comparison": next(
            (m.model_dump() for m in (result.mean_comparisons or [])
             if m.variant == variation_label),
            None,
        ),
        "heavy_tail_note": heavy_tail_note(result, work, kpi),
        # FOE's diagnostic codes (e.g. relative_interval_unbounded), and the
        # warning for orders_not_clustered, which RPT should never carry now.
        "risk_flags": [getattr(f, "value", f) for f in result.risk_flags],
        "orders_note": orders_note(result),
        "projection_days": projection_days,
        "winsorize_info": winsorize_info,
        "decision_risk": decision_risk,
        # Secondary: whether the revenue distributions differ in shape or
        # spread. Context only; never a winner.
        "distribution_test_name": result.distribution_test_name,
        "distribution_p_value": result.distribution_p_value,
        "distribution_is_significant": result.distribution_is_significant,
        "gof_p_values": result.gof_p_values,
        # Mostly-zero per-visitor data: conversion and spend per buyer tested
        # separately. Context only; significance stays with the test of means.
        "two_part": result.two_part.model_dump() if result.two_part else None,
        "warnings": list(result.warnings),
    }
