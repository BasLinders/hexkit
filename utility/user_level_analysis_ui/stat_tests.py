"""The statistical test results: FOE's comparison suite, rendered section by section."""

import pandas as pd
import streamlit as st

from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
)
from utility.continuous_notes import (
    LOGNORMAL_TEST,
    NB_TEST,
    RATIO_MIN_UNITS,
    RATIO_TEST,
    heavy_tail_note,
    min_ratio_units,
    orders_note,
    ratio_group_stats,
    test_reason,
)
from utility.formatting import fmt_money

from .data import GROUP_COL, UNIT_COL
from .result_tables import (
    EFFECT_LABELS,
    STAT_LABELS,
    business_case_range_note,
    display_label,
    fmt_pair,
    posthoc_method,
    posthoc_table,
    render_distribution_test,
    render_mean_comparisons,
    render_two_part,
    significance_vs_control,
)

# Risk flags this page already explains in its own words; others are listed.
HANDLED_RISK_FLAGS = {"orders_not_clustered", "relative_interval_unbounded"}

APPROACHES = {
    "Heuristic (Auto-detect)": ContinuousApproach.HEURISTIC,
    "Gamma GLM": ContinuousApproach.GAMMA_GLM,
}


def perform_stat_tests_and_conclusions(
    df, kpi, approach, unit="per_transaction", control_label=None,
    count_max_unique=50, count_max_unique_ratio=0.05,
    include_business_case=False, test_duration_days=None, visitor_counts=None,
):
    st.write("---") # Separator
    st.write("## Statistical Test Results")
    kpi_label = kpi.replace('_', ' ')
    unit_label = f"{kpi_label} per visitor" if unit == "per_visitor" else f"{kpi_label} per transaction"
    st.write(f"_Analysis unit: **{unit_label}**._")

    # Per transaction with a visitor id column, FOE groups a buyer's orders
    # (delta-method test of the ratio of totals). Per visitor the rows already
    # are visitors, so the column isn't passed.
    unit_col = UNIT_COL if unit == "per_transaction" and UNIT_COL in df.columns else None

    # FOE compares variant labels as strings. Casting once keeps the control,
    # the post-hoc labels and the business-case keys aligned, also for
    # numeric labels such as 0 / 1.
    analysis_df = df[[GROUP_COL, kpi] + ([unit_col] if unit_col else [])].copy()
    analysis_df[GROUP_COL] = analysis_df[GROUP_COL].astype(str)
    if unit_col:
        # The "string" dtype keeps empty ids missing (astype(str) would make
        # them "nan"), so FOE reports them instead of grouping them as one buyer.
        analysis_df[unit_col] = analysis_df[unit_col].astype("string")
    control = str(control_label) if control_label is not None else None

    suite = _run_comparison_suite(
        analysis_df, kpi, approach, unit, unit_col, control,
        count_max_unique, count_max_unique_ratio,
    )
    if suite is None:
        return
    config, result = suite

    is_heuristic = config.approach == ContinuousApproach.HEURISTIC
    is_count = result.test_name == NB_TEST
    is_ratio = result.test_name == RATIO_TEST
    labels = [row[GROUP_COL] for row in result.summary_stats]  # sorted, as FOE tests them
    num_groups = len(labels)

    _render_assumption_checks(result, analysis_df, kpi, unit, is_ratio, is_heuristic, is_count)
    _render_main_test(result, labels)
    significant_pairs = _render_posthoc(result, control, is_ratio, num_groups)
    _render_descriptive_stats(result, kpi_label, unit_label, is_ratio)
    if include_business_case and test_duration_days:
        _render_business_case(
            result, analysis_df, config, unit, control, labels, is_ratio,
            test_duration_days, visitor_counts,
        )
    _render_conclusion(result, analysis_df, kpi, kpi_label, labels, significant_pairs, is_ratio)

    st.write("---")


def _run_comparison_suite(
    analysis_df, kpi, approach, unit, unit_col, control, count_max_unique, count_max_unique_ratio,
):
    """FOE's comparison suite on the prepared rows: (config, result), or None after an error."""
    try:
        config = ContinuousMetricConfig(
            kpi=kpi,
            group_col=GROUP_COL,
            approach=APPROACHES[approach],
            unit=AnalysisUnit(unit),
            unit_col=unit_col,
            control_label=control,
            count_max_unique=int(count_max_unique),
            count_max_unique_ratio=float(count_max_unique_ratio),
        )
        result = ContinuousMetricEngine().run_comparison_suite(analysis_df, config)
    except ValueError as e:
        st.error(f"The analysis could not be run: {e}")
        return None
    except Exception as e:
        st.error(f"An error occurred during the statistical analysis: {e}")
        return None

    return config, result


def _render_assumption_checks(result, analysis_df, kpi, unit, is_ratio, is_heuristic, is_count):
    """Section 1: normality and variance checks, or why they were skipped."""
    # --- 1. Assumption Checks ---
    if is_ratio:
        # Replaces both routes per transaction; no normality or variance checks run.
        st.write("### 1. Assumption Checks")
        st.info("Diagnostic tests (normality/Levene) skipped. With orders grouped by "
                "buyer, the ratio of totals is compared with the delta method, which "
                "relies on the number of buyers rather than on the shape of the order "
                "values.")
    elif is_heuristic:
        st.write("### 1. Assumption Checks")
        if is_count:
            st.info("**Detected: discrete count metric.** Testing the mean counts with "
                    "Welch's test on the counts instead of the continuous-data decision "
                    "tree; a Negative Binomial fit reports the dispersion α.")
            kpi_values = pd.to_numeric(analysis_df[kpi], errors="coerce").dropna()
            ratio = result.variance_mean_ratio
            ratio_text = f" (Variance/Mean ratio = {ratio:.2f})" if ratio is not None else ""
            st.write(f"* Mean = {kpi_values.mean():.4f}, Variance = {kpi_values.var():.4f}{ratio_text}")
            if ratio is not None and ratio <= 1.05:
                st.caption("_Variance ≈ Mean: little overdispersion; a Poisson model "
                           "would likely also fit._")
            else:
                st.caption("_Variance > Mean: overdispersion present, which is why a "
                           "binomial or Poisson z-test would understate the noise here. "
                           "Welch's test uses each variant's own variance._")
        else:
            st.write("_(Based on Normality of Residuals and Homogeneity of Variance)_")
            st.write("**Normality of Residuals (D'Agostino's K² Test):**")
            if result.normality_stat is not None:
                st.write(f"* Statistic (K²) = {result.normality_stat:.4f}")
                st.write(f"* p-value = {result.normality_p:.4f}")
                st.write(f"* _Conclusion: Residuals are likely {'normally distributed' if result.is_normal else 'NOT normally distributed'}._")
            else:
                st.caption(
                    "Fewer than 20 residuals — too few for a reliable omnibus "
                    "normality test; a rank test is used as the main test."
                )

            st.write("**Homogeneity of Variance (Levene's Test):**")
            if result.levene_stat is not None:
                st.write(f"* Statistic = {result.levene_stat:.4f}")
                st.write(f"* p-value = {result.levene_p:.4f}")
            else:
                st.write("* Levene's test could not be computed (e.g. a variant without spread).")
            st.write(f"* _Conclusion: Variances are likely {'homogeneous (equal)' if result.is_homogeneous else 'NOT homogeneous (unequal)'}._")
    else:
        if unit == "per_visitor":
            st.info("Diagnostic tests (normality/Levene) skipped. Using a two-part hurdle model (Bernoulli × Gamma) that includes non-converting visitors (zeros).")
        else:
            st.info("Diagnostic tests (normality/Levene) skipped. Gamma GLM is robust to non-normal, skewed data.")


def _render_main_test(result, labels):
    """Section 2: the test of means, its secondary tests, warnings and risk flags."""
    # --- 2. Main Statistical Test ---
    st.write("### 2. Main Comparison Test")
    st.info(f"**Test Chosen:** {result.test_name}")
    reason = test_reason(result)
    if reason:
        st.markdown(f"_Reason: {reason}_")
    few_buyers = min_ratio_units(result)
    if few_buyers is not None and few_buyers < RATIO_MIN_UNITS:
        st.warning(f"Treat the result as provisional: a variant has only {few_buyers:,} "
                   f"buyers, and FOE measured this test's error rate from "
                   f"{RATIO_MIN_UNITS} buyers a variant.")

    if result.test_statistic is not None:
        stat_line = f"* {display_label(STAT_LABELS, result.test_statistic_name)} = {result.test_statistic:.4f}"
        if result.test_statistic_name == "U":
            stat_line += f" (for '{labels[0]}')"
        st.write(stat_line)
    st.write(f"* p-value = {result.p_value:.4g}")
    if result.dispersion_alpha is not None:
        st.write(f"* Estimated dispersion (α): {result.dispersion_alpha:.4f}")
        if result.dispersion_alpha == 0.0:
            st.caption("α = 0: the counts show no overdispersion, so the Negative Binomial "
                       "fit reduces to Poisson. The test of means does not depend on α.")
    if result.effect_size is not None:
        effect_label = display_label(EFFECT_LABELS, result.effect_size_name)
        st.write(f"* _Effect Size ({effect_label}): {result.effect_size:.4f}_")
        if result.effect_size_name == "rank_biserial":
            st.caption(f"Positive values mean '{labels[1]}' tends to be higher than '{labels[0]}'.")
        elif result.effect_size_name == "eta_squared_h":
            st.caption("Clamped at 0: values below 0 mean no effect.")

    render_distribution_test(result, labels)
    render_two_part(result)
    render_mean_comparisons(result)

    for warning in result.warnings:
        st.warning(warning)
    note = orders_note(result, fix=(
        "Map the visitor id column in the column mapping above to group a buyer's orders."))
    if note:
        st.warning(note)
    other_flags = [getattr(f, "value", f) for f in result.risk_flags]
    other_flags = [f for f in other_flags if f not in HANDLED_RISK_FLAGS]
    if other_flags:
        st.caption(f"FOE risk flags: {', '.join(other_flags)}.")


def _render_posthoc(result, control, is_ratio, num_groups):
    """The post-hoc table, if any; returns the significant pairs for the conclusion."""
    # --- Post-hoc ---
    significant_pairs = []
    posthoc = result.posthoc_results
    if posthoc:
        st.info(f"**Post-Hoc Test ({result.posthoc_test_name}):**")
        if is_ratio:
            st.markdown(f"_Each treatment variant's value per order is compared against the "
                        f"control **'{control}'** with a delta-method z test (orders grouped "
                        f"by buyer), Bonferroni-corrected. The global p-value is the "
                        f"smallest adjusted one._")
        elif "vs control" in (result.posthoc_test_name or ""):
            st.markdown(f"_Reason: the global test was significant. Each treatment variant is "
                        f"compared against the control **'{control}'** with "
                        f"{posthoc_method(posthoc[0].statistic_name)}, Bonferroni-corrected._")
            if posthoc[0].statistic_name == "log_ratio":
                st.caption("CI low / CI high: interval for the difference of the means, "
                           "at the Bonferroni level (1 − α / comparisons).")
        else:
            st.markdown("_Reason: the global test was significant. Every pair of variants is "
                        "compared to identify which specific groups differ. **'X vs Y'** "
                        "reads as X minus Y._")
        st.dataframe(posthoc_table(posthoc), hide_index=True)
        significant_pairs = [fmt_pair(r.group_a, r.group_b, r.p_adj) for r in posthoc if r.is_significant]
    elif num_groups > 2 and not result.is_significant:
        st.info("Global test is not significant; pairwise comparisons are not required.")

    return significant_pairs


def _render_descriptive_stats(result, kpi_label, unit_label, is_ratio):
    """Section 3: summary statistics per variant."""
    # --- 3. Summary Statistics ---
    st.write("### 3. Descriptive Statistics")
    summary_stats = pd.DataFrame(result.summary_stats).set_index(GROUP_COL)
    if is_ratio:
        st.caption(f"Per variant: total {kpi_label} over the number of orders, its "
                   "standard error with orders grouped by buyer (delta method), the "
                   "buyers and the orders.")
        st.dataframe(summary_stats.rename(columns={
            "ratio": f"{kpi_label} per order", "se": "Standard error",
            "units": "Buyers", "orders": "Orders",
        }))
        if not summary_stats.empty:
            best = summary_stats["ratio"].idxmax()
            st.write(f"* The variant with the highest {kpi_label} per order is **'{best}'** "
                     f"({summary_stats['ratio'].max():.4f}).")
    else:
        st.caption(f"Means and standard deviations are computed per {unit_label.split(' per ')[-1]} (analysis unit: {unit_label}).")
        st.dataframe(summary_stats)
    if not summary_stats.empty and not is_ratio:
        highest_mean_variant = summary_stats['mean'].idxmax()
        highest_mean_value = summary_stats['mean'].max()
        st.write(f"* The variant with the highest mean is **'{highest_mean_variant}'** ({highest_mean_value:.4f}).")

        # Check if std calculation is possible (requires >1 sample per group)
        if summary_stats['count'].min() > 1:
            highest_std_variant = summary_stats['std'].idxmax()
            highest_std_value = summary_stats['std'].max()
            st.write(f"* The variant with the highest standard deviation is **'{highest_std_variant}'** ({highest_std_value:.4f}).")
        else:
            st.write("* Standard deviation calculation requires more than one sample per group.")


def _render_business_case(
    result, analysis_df, config, unit, control, labels, is_ratio, test_duration_days, visitor_counts,
):
    """The optional business case: each challenger's projected impact against the control."""
    st.write("### Business Case")
    with st.expander("How is this calculated?"):
        st.markdown(
            "For **per visitor** analysis, each variant's mean KPI value already "
            "represents € (or units) per visitor, since non-converting visitors "
            "are counted as 0. For **per transaction** analysis, the mean is € "
            "per order, so it's combined with each variant's order rate "
            "(orders ÷ total visitors) to get the same per-visitor economics. "
            "The difference between a variant and the control is then projected "
            "over 183 days using the site's average daily visitor volume, with a "
            "95% confidence range from the standard errors of the underlying means "
            "(and order rates, for per-transaction; with a visitor id column the "
            "value per order is the ratio of totals, its standard error with a "
            "buyer's orders grouped). When the lognormal test of "
            "means was used per visitor, the difference and its range come from "
            "that test instead (means estimated under the lognormal model), so the "
            "range agrees with the test."
        )

    st.caption(f"_Control (baseline) variant: **{control}**._")
    if is_ratio:
        group_stats = ratio_group_stats(result.summary_stats, GROUP_COL)
    else:
        group_stats = {row[GROUP_COL]: row for row in result.summary_stats}

    if control is None or control not in group_stats:
        st.error(
            f"Control variant '{control}' has no data after processing "
            "(e.g. it may have been entirely removed by outlier handling)."
        )
    elif unit == "per_transaction" and not visitor_counts:
        st.info(
            "Provide total visitor counts per variant above to enable the "
            "business case for per-transaction analysis."
        )
    else:
        try:
            if unit == "per_visitor":
                daily_visitors = len(analysis_df) / test_duration_days
                bc_counts = None
            else:
                assert visitor_counts  # guaranteed by the per_transaction check above
                daily_visitors = sum(visitor_counts.values()) / test_duration_days
                bc_counts = {str(k): v for k, v in visitor_counts.items()}

            bc_results = ContinuousMetricEngine().run_business_case(
                group_stats=group_stats,
                control_label=control,
                unit=config.unit,
                daily_visitors=daily_visitors,
                visitor_counts=bc_counts,
                alternative=AlternativeHypothesis.TWO_SIDED,
                projection_period=183,
                significance_by_variant=significance_vs_control(result, control, labels),
                # Lognormal route: project from the test's own interval. FOE
                # accepts it per visitor only (per transaction the order
                # rates have to enter the interval too).
                mean_comparisons=(result.mean_comparisons
                                  if unit == "per_visitor" else None),
            )
            st.caption(business_case_range_note(bc_results, grouped_orders=is_ratio))

            for res in bc_results:
                st.write(f"**{res['variant']}** vs **{control}**")
                bc_col1, bc_col2 = st.columns(2)
                bc_col1.metric(
                    f"Projected Impact ({res['projection_period']}d)",
                    fmt_money(res["point_estimate"]),
                )
                bc_col2.metric(
                    "Confidence Range",
                    f"{fmt_money(res['ci_low'])} to {fmt_money(res['ci_high'])}",
                )
                st.caption(res["conclusion"])
        except Exception as e:
            st.error(f"Business case calculation failed: {e}")

    st.write("---")


def _render_conclusion(result, analysis_df, kpi, kpi_label, labels, significant_pairs, is_ratio):
    """Section 4: the conclusion in words."""
    num_groups = len(labels)
    posthoc = result.posthoc_results
    # --- 4. Conclusion ---
    st.write("### 4. Conclusion")
    effect_size = result.effect_size

    if result.is_significant:
        st.success(f"**A statistically significant difference was detected between the groups (p = {result.p_value:.4g}, using {result.test_name}).**")
        heavy_tail = heavy_tail_note(result, analysis_df, kpi, GROUP_COL)
        if heavy_tail:
            (st.info if result.test_name == LOGNORMAL_TEST else st.warning)(heavy_tail)

        if num_groups > 2:
            if significant_pairs:
                st.write("**Significant pairwise differences** (after multiple-comparison correction):")
                for pair in significant_pairs:
                    st.markdown(f"* {pair}")
                st.markdown("_Refer to the summary statistics above to see which side of each pair is higher._")
            elif posthoc:
                st.write("The global test is significant, but no individual pair remained significant after multiple-comparison correction. See the post-hoc table above.")
            else:
                st.write("No post-hoc comparisons were available; see the warnings above.")

        elif num_groups == 2:
            means = {row[GROUP_COL]: row["ratio" if is_ratio else "mean"]
                     for row in result.summary_stats}
            if result.test_name in ("Mann-Whitney U", "Kruskal-Wallis"):
                # Rank-test fallback: compares typical values, not means.
                st.write(f"Values in '{labels[0]}' and '{labels[1]}' differ significantly, "
                         "but this rank test does not compare averages, so no variant "
                         "can be named as having the higher mean.")
            elif is_ratio:
                best = max(means, key=lambda label: means[label])
                st.write(f"The {kpi_label} per order of '{labels[0]}' and '{labels[1]}' differs "
                         f"significantly; **'{best}'** has the higher value per order "
                         f"({means[best]:.4f}).")
            else:
                best = max(means, key=lambda label: means[label])
                st.write(f"The means of '{labels[0]}' and '{labels[1]}' differ significantly; "
                         f"**'{best}'** has the higher mean ({means[best]:.4f}).")

        # Effect Size Guidance
        if effect_size is not None:
            st.write(f"_Consider the effect size ({effect_size:.4f}) to evaluate the practical importance of this difference._")
        else:
            st.write("_Consider evaluating the relative lift to understand the practical importance of this difference._")

    else:
        st.info(f"**No statistically significant difference was detected between the groups (p = {result.p_value:.4g}, using {result.test_name}).**")
        # Add advice on checking effect size even if not significant
        if effect_size is not None:
            st.write(f"_The observed differences are likely due to chance. The effect size ({effect_size:.4f}) may indicate the magnitude of any observed, non-significant difference._")
        else:
            st.write("_The observed differences are likely due to chance. Consider calculating the effect size if understanding the magnitude of non-significant differences is important._")
        st.markdown("_If a meaningful difference was expected, potential reasons include insufficient data (low power) or a truly small effect. Consider effect size and sample size._")
        if result.distribution_is_significant:
            st.warning(
                f"The distribution test ({result.distribution_test_name}, "
                f"p = {result.distribution_p_value:.4g}) is significant: the variants' values "
                "are distributed differently (shape, spread or typical values). The means do "
                "not differ significantly, so **no winner can be named**."
            )
