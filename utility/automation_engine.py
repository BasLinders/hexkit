"""
automation_engine.py
Non-UI pipeline for the Automation page: turns a control/variation pair of
(visitors, conversions, AOV) into FOE engine results and an Airtable payload.
Kept separate from pages/automation.py so it stays testable without Streamlit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    BusinessCaseInput,
    ContinuousApproach,
    ContinuousMetricConfig,
    ExperimentInput,
)
from foe.frequentist import FrequentistEngine
from foe.frequentist import risk as foe_risk
from foe.bayesian import BayesianEngine
from foe.continuous import ContinuousMetricEngine
from foe.pretest import PretestEngine

from utility.decision_risk_copy import power_at_planned_mde
from utility.continuous_notes import (
    RATIO_TEST,
    heavy_tail_note,
    orders_note,
    ratio_group_stats,
    route_note,
    test_reason,
)

# The Send step discovers each destination base/table's real field names live
# via Airtable's metadata API (see utility/airtable_client.list_tables) and
# lets the user assign them — no hardcoded-per-base mapping to maintain here.
# These two dicts are just cosmetic/convenience: friendly labels for the
# assignment UI, and a same-name-match hint to auto-preselect a sensible
# default when a base happens to already use these names.
FIELD_LABELS = {
    "start_date": "Start date",
    "end_date": "End date",
    "visitors_control": "Visitors — Control",
    "visitors_variation": "Visitors — Variation",
    "conversions_control": "Conversions — Control",
    "conversions_variation": "Conversions — Variation",
    "p_value": "P-value (Frequentist)",
    "probability_pct": "Probability to beat control % (Bayesian)",
    "continuous_p_value": "P-value (Continuous)",
    "continuous_test_name": "Test used (Continuous)",
    "effect_on_revenue": "Effect on revenue",
    "pretest_mde_table": "Pre-test MDE table",
    "ai_conclusion": "AI conclusion",
    "conclusion": "Conclusion",
    "description": "Short description",
}

# Each key maps to a list of candidate names, tried in order — covers common
# English/Dutch naming variants since Airtable bases here aren't necessarily
# English (e.g. "Startdatum" instead of "Start date").
DEFAULT_FIELD_NAME_HINTS: dict[str, list[str]] = {
    "start_date": ["start date", "startdate", "startdatum"],
    "end_date": ["end date", "enddate", "einddatum"],
    "visitors_control": ["visitors - control", "visitors control"],
    "visitors_variation": ["visitors - variation", "visitors variation"],
    "conversions_control": ["conversions - control", "conversions control"],
    "conversions_variation": ["conversions - variation", "conversions variation"],
    "probability_pct": ["probability (%)", "probability"],
    "p_value": ["p-value"],
    "continuous_p_value": ["p-value (continuous)"],
    "continuous_test_name": ["test used (continuous)"],
    "effect_on_revenue": ["effect on revenue", "effect op omzet"],
    "pretest_mde_table": ["pre-test mde table", "pre-test analysis"],
    "ai_conclusion": ["ai conclusion", "ai conclusie", "conclusion", "conclusie"],
    "conclusion": ["conclusion", "conclusie"],
    "description": ["description"],
}

# Field names a key's hints must never default to, even via the substring
# pass — the human-written "conclusion" would otherwise grab an "AI
# conclusion" field in a table that has no plain "Conclusie" field.
_FIELD_NAME_EXCLUDES: dict[str, list[str]] = {
    "conclusion": ["ai conclusion", "ai conclusie"],
}

# When two payload keys' hints land on the same field, the earlier key here
# claims it — the human-written conclusion outranks the AI one, since a
# base with a single "Conclusie" field should get what the user wrote.
_DEFAULT_CLAIM_PRIORITY = ["conclusion", "ai_conclusion"]

_TAIL_MAP = {
    "Two-sided": AlternativeHypothesis.TWO_SIDED,
    "Greater": AlternativeHypothesis.GREATER,
    "Less": AlternativeHypothesis.LESS,
}

TAILS = list(_TAIL_MAP.keys())

# Each method's monetary estimate rests on different assumptions and is
# appropriate in different situations -- surfaced both in the Step 3 UI and
# in the AI-conclusion payload, so a human (or Gemini) picking which
# "effect on revenue" number to trust for a given experiment can weigh the
# trade-offs rather than treating all three as interchangeable.
MONETARY_METHOD_NOTES: dict[str, dict[str, list[str]]] = {
    "frequentist": {
        "pros": [
            "Deterministic, closed-form estimate tied directly to the same confidence interval as the significance test -- no simulation noise, identical result every run.",
            "Correctly handles one-sided tests: an unbounded CI renders as an explicit 'at least X' / 'at most Y' claim rather than a fabricated number.",
            "Cheapest to compute and the easiest of the three to explain to a non-technical audience.",
        ],
        "cons": [
            "Decomposes revenue into rate x AOV separately, rather than modelling revenue's actual (right-skewed, non-negative) distribution.",
            "Relies on a normal approximation (CLT); the interval can be less reliable on small samples or highly variable AOV.",
            "A non-significant result renders only as a blunt 'treat as illustrative' hedge -- no expected-value read on whether shipping anyway would be a reasonable bet.",
        ],
    },
    "bayesian": {
        "pros": [
            "Full posterior distribution, not just a point estimate + CI -- captures asymmetric uncertainty naturally instead of assuming a symmetric normal spread.",
            "Separates expected upside from expected downside risk explicitly, giving a decision-theoretic 'is this bet worth it' read even before conventional significance is reached.",
            "A lift prior ties the variants together and guards against small-sample overestimation of implausibly large effects. This automation flow uses FOE's default: a wide prior centred on 0% (N(0, 1) on the log lift), which favours neither variant and barely moves realistic lifts.",
        ],
        "cons": [
            "Monte Carlo based -- more expensive to compute, and the exact figure carries sampling noise across runs (controlled by the sample-size setting, but never fully eliminated).",
            "Always produces an expected-value number, even for a genuinely inconclusive result -- read alongside prob_beat_control/prob_being_best, never the money figure alone.",
            "Each arm's average AOV is treated as uncertain, with SD = AOV x CV / sqrt(conversions) -- the same model Frequentist uses. The CV is an assumption: if it's off, the spread of uplift and risk is affected, not the net effect on revenue.",
            "Projects revenue at the AVERAGE daily traffic of ONE arm (mean visitors per variant / runtime_days), applied equally to control and variation -- i.e. the difference per arm's worth of traffic, not a full rollout. Frequentist/Continuous instead scale a single combined daily-visitor figure -- i.e. assume the winner is rolled out to 100% of future traffic. The two are not projecting the same future and their revenue figures are not directly comparable.",
        ],
    },
    "continuous": {
        "pros": [
            "Uses the actual row-level revenue data directly (Gamma-fitted), rather than reconstructing revenue from rate x AOV -- the most direct measure when revenue itself is the KPI.",
            "RPV vs RPT isolates whether an effect comes from more people converting, from each buyer spending more, or both.",
            "Correctly models revenue's right-skewed, non-negative shape instead of assuming normality on the raw values.",
        ],
        "cons": [
            "Still uses a normal-approximation (delta-method) CI on top of the Gamma-fitted group means -- inherits the same CLT caveats as Frequentist, just applied to fitted statistics instead of a raw proportion.",
            "RPT counts buyers only, so its effective sample size can be much smaller than RPV's -- wider, less stable intervals on modest traffic. Its unit is the buyer (orders grouped per buyer, delta method), so many repeat orders from few buyers don't narrow the interval.",
            "Needs the separate continuous/row-level data fetch (extra BigQuery scan cost) that the other two methods don't require.",
        ],
    },
}

MONETARY_METHOD_GUIDANCE = (
    "Rough guide to which source tends to fit best: a rate-based test with fairly stable AOV -- "
    "Frequentist or Bayesian on binomial data is simplest and cheapest. Revenue or AOV itself is the "
    "KPI (pricing, upsell, merchandising) -- Continuous is the most direct measure. Small sample or a "
    "pre-significance ship/hold decision -- Bayesian's expected-value framing is more informative than "
    "a flat non-significant verdict. Need a simple, easily-defensible number for a non-technical or "
    "finance audience -- Frequentist's closed-form CI is the most transparent. IMPORTANT: the three "
    "figures are not a like-for-like comparison even before uncertainty is considered -- Frequentist "
    "and Continuous project revenue assuming the winning variant is rolled out to 100% of future "
    "traffic (today's combined daily visitors), while Bayesian projects the difference at ONE arm's "
    "average daily traffic (mean visitors per variant), the same for control and variation. In a "
    "two-arm test, Bayesian's figure will therefore run roughly half of Frequentist/Continuous's "
    "for a comparable effect size -- that gap reflects differing rollout assumptions, not disagreement "
    "about the underlying effect."
)


@dataclass
class VariantData:
    label: str
    visitors: int
    conversions: int
    aov: float = 0.0


def assess_decision_risk(
    p_value: float,
    alternative: AlternativeHypothesis,
    alpha: float,
    power: float,
    prior: float,
    planned_power: Optional[float] = None,
    mde_relative: Optional[float] = None,
) -> Optional[dict]:
    """
    FOE false-positive / false-negative risk for one comparison, as a plain
    dict (stored in session state and sent to the AI step). None when the
    p-value is not usable (e.g. nan from a degenerate fit), so the UI can
    show "insufficient data" instead.

    `power` is what the risks use: the power reached at the planned MDE
    when `mde_relative` is given, else the entered planned power. The dict
    also carries "planned_power" and "mde_relative" (None when no MDE was
    used) so the UI and the AI step can say which power the numbers rest on.
    """
    if p_value is None or not math.isfinite(p_value):
        return None
    risk = foe_risk.assess_risk(
        p_value=p_value, alternative=alternative, alpha=alpha, power=power, prior=prior,
    ).model_dump(mode="json")
    risk["planned_power"] = power if planned_power is None else planned_power
    risk["mde_relative"] = mde_relative
    return risk


def run_frequentist_analysis(
    control: VariantData,
    variation: VariantData,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    daily_visitors: float,
    projection_days: int,
    aov_cv: float = 0.0,
    power: float = 0.80,
    prior: float = foe_risk.DEFAULT_PRIOR,
    planned_mde: Optional[float] = None,
) -> dict:
    """
    Runs the FOE FrequentistEngine (z-test) on a single control/variation pair.

    `power` is the planned power. With a `planned_mde` (relative, fixed before
    the test), the risks use the power reached at that MDE with the visitors
    collected instead: computed from the sample sizes and the control rate
    only, never from the observed difference or the p-value.
    """
    alternative = _TAIL_MAP[tail]
    alpha = 1.0 - confidence_level

    data = ExperimentInput(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        alternative=alternative,
        confidence_level=confidence_level,
        labels=[control.label, variation.label],
    )
    result = FrequentistEngine().run_synthesis(data)[0]

    p_ctrl = control.conversions / control.visitors
    p_var = variation.conversions / variation.visitors
    se_ctrl = math.sqrt(p_ctrl * (1 - p_ctrl) / control.visitors)
    se_var = math.sqrt(p_var * (1 - p_var) / variation.visitors)
    se_aov_ctrl = (control.aov * aov_cv) / math.sqrt(control.conversions) if aov_cv > 0 and control.conversions > 0 else 0.0
    se_aov_var = (variation.aov * aov_cv) / math.sqrt(variation.conversions) if aov_cv > 0 and variation.conversions > 0 else 0.0

    monetary = FrequentistEngine.estimate_monetary_impact_per_variant(
        p_ctrl=p_ctrl, se_ctrl=se_ctrl, aov_ctrl=control.aov,
        p_chal=p_var, se_chal=se_var, aov_chal=variation.aov,
        daily_visitors=daily_visitors,
        alpha=alpha,
        alternative=alternative,
        projection_period=projection_days,
        se_aov_ctrl=se_aov_ctrl,
        se_aov_chal=se_aov_var,
    )

    monetary_conclusion = FrequentistEngine.generate_monetary_conclusion(
        variant_name=variation.label,
        monetary_result=monetary,
        is_significant=result.is_significant,
        alternative=alternative,
    )

    # Zero variance in the difference (e.g. 0 conversions in both arms): the
    # data carry no information about the effect, so no risk is reported.
    reached_power = (
        power_at_planned_mde(
            control_visitors=control.visitors,
            control_conversions=control.conversions,
            challenger_visitors=variation.visitors,
            mde_relative=planned_mde,
            alpha=alpha,
            alternative=alternative,
        )
        if planned_mde else None
    )
    risk_power, risk_mde = (
        # FOE's risk formulas need power strictly between 0 and 1.
        (min(max(reached_power, 1e-6), 1 - 1e-6), planned_mde)
        if reached_power is not None else (power, None)
    )
    decision_risk = (
        None if se_ctrl == 0 and se_var == 0
        else assess_decision_risk(
            result.p_value, alternative, alpha, risk_power, prior,
            planned_power=power, mde_relative=risk_mde,
        )
    )
    if decision_risk and planned_mde and risk_mde is None:
        # An MDE was entered but power at it couldn't be computed (e.g. a
        # control rate of 0% or 100%): the planned power is used instead.
        decision_risk["mde_unavailable"] = True

    return {
        "method": "frequentist",
        "p_value": result.p_value,
        "is_significant": result.is_significant,
        "uplift": result.uplift,
        "ci_diff": result.ci_diff,
        "conclusion": result.conclusion,
        "monetary_conclusion": monetary_conclusion,
        "effect_on_revenue": monetary["point_estimate"],
        "effect_on_revenue_ci": (monetary["ci_low"], monetary["ci_high"]),
        "projection_days": projection_days,
        "decision_risk": decision_risk,
    }


def run_bayesian_analysis(
    control: VariantData,
    variation: VariantData,
    runtime_days: int,
    projection_days: int,
    n_samples: int = 100_000,
    aov_cv: float = 0.5,
) -> dict:
    """
    Runs the FOE BayesianEngine (Beta-Binomial Monte Carlo) on a control/variation pair.

    No lift prior is passed, so FOE applies DEFAULT_LIFT_PRIOR, N(0, 1) on the
    log lift (get_lift_prior(0, "wide")). Since FOE 3.3.0 that is applied as
    importance weights rather than meaning "no prior", so the figures differ
    slightly from FOE 3.2.0's plain Beta-Binomial posterior.

    aov_cv is the same "AOV variability (CV)" the UI collects for Frequentist,
    passed through to BayesianEngine.run_monetary_projection instead of letting
    it fall back to its 0.5 default. Both methods now treat it the same way: as
    uncertainty in each arm's mean AOV, SD = AOV * cv / sqrt(conversions)
    (Frequentist as an estimation SE, Bayesian by sampling each arm's mean AOV
    from a log-normal with that SD).
    """
    data = ExperimentInput(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        labels=[control.label, variation.label],
    )
    engine = BayesianEngine()
    prob_result = engine.run_probability_analysis(data, n_samples=n_samples)[0]

    # A missing AOV (VariantData.aov is 0.0 when a variant has no conversions
    # yet) is passed as 0.0: FOE's _sample_aov returns zeros for a
    # non-positive AOV, so that arm simply contributes no revenue.
    biz_case = BusinessCaseInput(
        aovs={
            control.label: control.aov or 0.0,
            variation.label: variation.aov or 0.0,
        },
        runtime_days=runtime_days,
        projection_period=projection_days,
    )
    monetary = engine.run_monetary_projection(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        biz_case=biz_case,
        variant_labels=[control.label, variation.label],
        aov_cv=aov_cv,
        n_simulations=n_samples,
    )[0]

    return {
        "method": "bayesian",
        "probability_pct": prob_result.prob_beat_control * 100,
        "prob_being_best": prob_result.prob_being_best,
        "expected_uplift": prob_result.expected_uplift,
        "expected_loss": prob_result.expected_loss,
        "conclusion": prob_result.conclusion,
        # generate_bayesian_conclusion's output, already computed inside
        # run_monetary_projection (Strong Winner / Clear Loser / Asymmetric
        # Bet / Inconclusive framing) — prob_result.conclusion above is
        # probability-only and never mentions money at all.
        "monetary_conclusion": monetary["conclusion"],
        "effect_on_revenue": monetary["expected_total_contribution"],
        "expected_revenue_uplift": monetary["expected_uplift"],
        "expected_revenue_risk": monetary["expected_risk"],
        "projection_days": projection_days,
    }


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


def run_pretest_analysis(
    weekly_visitors: float,
    weekly_conversions: float,
    weeks_used: int,
    kpi_label: str,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    trust_pct: float = 80.0,
) -> dict:
    """
    Runs the FOE PretestEngine's 6-week MDE table on a pre-experiment baseline,
    fixed to num_variants=2 (this automation flow only supports one control +
    one variation). `weekly_visitors`/`weekly_conversions` are the pre-period
    total for the chosen KPI, already averaged down to a single full
    Monday-Sunday week (see utility/automation_ui/fetch.py's baseline-fetch
    step, which sums the whole pre-period and divides by the number of weeks
    queried).
    """
    alternative = _TAIL_MAP[tail]
    risk_pct = confidence_level * 100

    result = PretestEngine.calculate_mde_table(
        num_variants=2,
        baseline_visitors=int(round(weekly_visitors)),
        baseline_conversions=int(round(weekly_conversions)),
        risk_pct=risk_pct,
        trust_pct=trust_pct,
        alternative=alternative,
    )

    return {
        "method": "pretest",
        "kpi": kpi_label,
        "weekly_visitors": weekly_visitors,
        "weekly_conversions": weekly_conversions,
        "weeks_used": weeks_used,
        "table": result["table"],
        "conclusion": result["conclusion"],
    }


def run_pretest_analysis_seasonal(
    daily_df: "pd.DataFrame",
    value_col: str,
    kpi_label: str,
    weeks_used: int,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    trust_pct: float = 80.0,
) -> dict:
    """
    Seasonal counterpart to run_pretest_analysis: fits a Prophet model to daily
    baseline visitors/conversions (via FOE's TrafficForecastingEngine) and
    projects a 6-week MDE table from that forecast instead of a flat weekly
    average, so weekday/holiday patterns in the baseline period inform the
    projection rather than being averaged away.

    The Pre-Test Analysis page's seasonal mode
    (utility/pre_test_analysis_ui/seasonal.py) uses the same FOE pair
    (TrafficForecastingEngine + PretestEngine.calculate_mde_from_forecast), so
    the two seasonal paths share one implementation. This engine calls FOE
    directly rather than that module's Streamlit wrappers.

    daily_df needs a 'report_date' column (as produced by
    BaselineParams(output_shape="daily")) plus 'visitors' and `value_col`
    (either 'conversions' or 'add_to_cart_conversions', matching the chosen
    pretest KPI). Falls back to an explanatory empty-table result if there
    isn't enough daily history (Prophet needs >= 14 days) or the forecast
    comes back empty.
    """
    from foe.core.models import AnalysisUnit
    from foe.pretest import TrafficForecastingEngine

    alternative = _TAIL_MAP[tail]
    risk_pct = confidence_level * 100

    df = daily_df.rename(columns={"report_date": "ds"})
    df["ds"] = pd.to_datetime(df["ds"])
    forecast_result = TrafficForecastingEngine.run_seasonal_forecast(
        df, periods=42, interval=confidence_level,
        unit=AnalysisUnit.PER_VISITOR, count_col="visitors", value_col=value_col,
    )
    records = forecast_result.get("forecast") or []
    if not records:
        return {
            "method": "pretest",
            "seasonal": True,
            "kpi": kpi_label,
            "weeks_used": weeks_used,
            "table": [],
            "conclusion": forecast_result.get(
                "conclusion",
                "Not enough daily baseline history for a seasonal forecast (need at least 14 days).",
            ),
        }

    result = PretestEngine.calculate_mde_from_forecast(
        forecast_records=records,
        num_variants=2,
        risk_pct=risk_pct,
        trust_pct=trust_pct,
        alternative=alternative,
        unit=AnalysisUnit.PER_VISITOR,
    )

    return {
        "method": "pretest",
        "seasonal": True,
        "kpi": kpi_label,
        "weeks_used": weeks_used,
        "table": result["table"],
        "conclusion": result["conclusion"],
        "forecast_summary": forecast_result["conclusion"],
    }


def format_pretest_table(table: list[dict]) -> str:
    """
    Renders the pre-test MDE table as plain text, one line per week, instead
    of json.dumps(...) — Airtable long-text fields don't render JSON or
    markdown tables, so a JSON blob just shows up as raw markup in the field.

    row['MDE'] is already a percentage (PretestEngine.relative_mde multiplies
    by 100 internally, matching the Pre-Test Analysis page's relative_mde_pct
    convention) -- NOT a 0-1 fraction. Using Python's ':.2%' format spec here
    would multiply it by 100 a second time (12.42 -> "1242.29%" instead of
    "12.42%"), inflating every MDE in the table by exactly 100x before it
    ever reaches Airtable.

    MDE can be None on the seasonal path (PretestEngine.calculate_mde_from_forecast
    leaves a week's MDE unset when that week's forecasted volume is zero or
    negative) -- run_pretest_analysis's flat-average path never produces None,
    but this function is shared by both, so it's guarded here either way.
    """
    lines = []
    for row in table:
        size_key = next((k for k in row if k not in ("Week", "MDE")), None)
        size_label = size_key.replace("_", " ").lower() if size_key else ""
        size_val = row.get(size_key) if size_key else None
        size_part = f"{size_val:,} {size_label}" if size_val is not None else ""
        mde_val = row.get("MDE")
        mde_part = f"{mde_val:.2f}%" if mde_val is not None else "N/A"
        lines.append(f"Week {row['Week']}: {size_part} — MDE {mde_part}")
    return "\n".join(lines)


def build_airtable_payload(
    control: Optional[VariantData],
    variation: Optional[VariantData],
    frequentist_result: Optional[dict] = None,
    bayesian_result: Optional[dict] = None,
    continuous_result: Optional[dict] = None,
    revenue_source: Literal["frequentist", "bayesian", "continuous"] = "frequentist",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    pretest_result: Optional[dict] = None,
    ai_conclusion: Optional[str] = None,
    conclusion: Optional[str] = None,
) -> dict:
    """
    Builds the automation result keyed by internal semantic names (e.g.
    "visitors_control", "p_value") — NOT Airtable field names. Which base and
    table this is headed to (and therefore which field names exist) isn't
    known yet at this point in the flow; the Send step resolves that live and
    translates via apply_field_map.
    """
    fields: dict = {}
    if start_date:
        fields["start_date"] = start_date
    if end_date:
        fields["end_date"] = end_date

    if control is not None and variation is not None:
        fields.update({
            "visitors_control": control.visitors,
            "visitors_variation": variation.visitors,
            "conversions_control": control.conversions,
            "conversions_variation": variation.conversions,
        })

    if pretest_result:
        fields["pretest_mde_table"] = format_pretest_table(pretest_result["table"])

    if ai_conclusion:
        fields["ai_conclusion"] = ai_conclusion
    if conclusion:
        fields["conclusion"] = conclusion

    if frequentist_result:
        fields["p_value"] = round(frequentist_result["p_value"], 6)
    if bayesian_result:
        # Airtable's own Percent field format multiplies the stored value by
        # 100 for display, so it expects a raw proportion (0-1) — sending the
        # already-computed percentage (e.g. 83.42) makes Airtable show 8342%.
        fields["probability_pct"] = round(bayesian_result["probability_pct"] / 100, 6)
    if continuous_result:
        fields["continuous_p_value"] = round(continuous_result["p_value"], 6)
        fields["continuous_test_name"] = continuous_result["test_name"]

    revenue_result = {
        "frequentist": frequentist_result,
        "bayesian": bayesian_result,
        "continuous": continuous_result,
    }.get(revenue_source) or frequentist_result or bayesian_result or continuous_result
    if revenue_result:
        fields["effect_on_revenue"] = round(revenue_result["effect_on_revenue"], 2)

    return fields


def apply_field_map(payload: dict, field_map: dict) -> dict:
    """
    Translates an internal-key payload (from build_airtable_payload) into
    Airtable's actual field names for the chosen base/table, per field_map
    (internal key -> Airtable field name). Keys with no chosen mapping are
    omitted rather than sent under their internal name.
    """
    return {
        field_map[key]: value
        for key, value in payload.items()
        if field_map.get(key)
    }


def _normalize_field_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def guess_field_by_hints(hints: list[str], available_fields: list) -> Optional[str]:
    """
    Matches a list of candidate names against a table's real field names —
    shared by best_match_field (Airtable-push field assignment) and
    the automation page's read-side lookups (utility/automation_ui/_airtable.py:
    experiment ID, Hypothesis, Custom Code fields on an existing record). Returns None if there's no match.

    Tries, in order: case-insensitive exact match against any hint, then a
    normalized (spaces/punctuation stripped) exact match, then a normalized
    substring match — e.g. "start_date" matches a field named "Test start
    date" or "Startdatum" even though neither is an exact hint.
    """
    if not hints:
        return None

    lowered = {f.lower(): f for f in available_fields}
    for hint in hints:
        if hint.lower() in lowered:
            return lowered[hint.lower()]

    normalized_fields = {_normalize_field_name(f): f for f in available_fields}
    for hint in hints:
        norm_hint = _normalize_field_name(hint)
        if norm_hint in normalized_fields:
            return normalized_fields[norm_hint]

    for hint in hints:
        norm_hint = _normalize_field_name(hint)
        for norm_field, original in normalized_fields.items():
            if norm_hint in norm_field or norm_field in norm_hint:
                return original
    return None


def best_match_field(internal_key: str, available_fields: list) -> Optional[str]:
    """
    Matches internal_key's default hints (see DEFAULT_FIELD_NAME_HINTS)
    against a table's real field names — used only to auto-preselect a
    sensible default in the assignment UI. Returns None if there's no hint
    or no match, leaving the choice to the user.
    """
    return guess_field_by_hints(DEFAULT_FIELD_NAME_HINTS.get(internal_key, []), available_fields)


def default_field_map(keys: list, available_fields: list, stored_mapping: Optional[dict] = None) -> dict:
    """
    Pre-selected Airtable field per payload key for the Send step's mapping
    UI: the user's remembered choice if there is one, else a hint match
    (best_match_field). A hint-guessed field is never handed to two keys —
    the remembered choices and _DEFAULT_CLAIM_PRIORITY's keys claim first —
    so e.g. "AI conclusion" and "Conclusion" don't both default onto a
    single "Conclusie" column and silently overwrite each other.
    """
    stored_mapping = stored_mapping or {}
    defaults: dict = {k: stored_mapping[k] for k in keys if stored_mapping.get(k)}
    claimed = set(defaults.values())
    ordered = sorted(
        (k for k in keys if k not in defaults),
        key=lambda k: _DEFAULT_CLAIM_PRIORITY.index(k) if k in _DEFAULT_CLAIM_PRIORITY else len(_DEFAULT_CLAIM_PRIORITY),
    )
    for key in ordered:
        excludes = [_normalize_field_name(e) for e in _FIELD_NAME_EXCLUDES.get(key, [])]
        candidates = [
            f for f in available_fields
            if f not in claimed and not any(e in _normalize_field_name(f) for e in excludes)
        ]
        guess = best_match_field(key, candidates)
        if guess:
            defaults[key] = guess
            claimed.add(guess)
    return defaults
