"""Pieces of the test results: labels, post-hoc table, secondary tests and notes."""

import numpy as np
import pandas as pd
import streamlit as st


STAT_LABELS = {
    "F": "F-statistic",
    "H": "H-statistic",
    "U": "U-statistic",
    "D2": "D² (squared Mahalanobis distance of the lognormal test)",
    # Not produced by FOE 3.2.0 (the Gamma and count routes report F); kept for
    # older results.
    "LR": "Likelihood Ratio Statistic",
    "Wald": "Wald statistic (χ²)",
}


def display_label(labels: dict[str, str], name: str | None) -> str:
    """Display label for a FOE statistic/effect name, which may be None."""
    if name is None:
        return ""
    return labels.get(name, name)

EFFECT_LABELS = {
    "eta_squared": "Eta-Squared",
    "partial_eta_squared": "Partial Eta-Squared",
    "eta_squared_h": "Eta-squared_H",
    "rank_biserial": "Rank-Biserial Correlation",
}

ADJUSTMENT_LABELS = {
    "bonferroni": "Bonferroni",
    "tukey": "Tukey",
    "games-howell": "Games-Howell",
}


def posthoc_method(statistic_name):
    """How a vs-control post-hoc compares each pair, by its statistic_name."""
    if statistic_name == "t":
        return ("a pairwise Welch t-test of means (positive t: the variant's mean is "
                "higher than the control's)")
    if statistic_name == "log_ratio":
        return ("a pairwise lognormal test of means (log of the ratio of means; "
                "positive: the variant's mean is higher than the control's)")
    if statistic_name == "z":  # FOE before 3.2.0
        return ("a pairwise Wald z-test of means (positive z: the variant's mean is "
                "higher than the control's)")
    if statistic_name == "LR":  # FOE before 3.2.0
        return "a pairwise Likelihood Ratio Test"
    return f"a pairwise test ({statistic_name})"


def posthoc_table(posthoc):
    """One row per PairwiseComparisonResult; 'X vs Y' means X minus Y."""
    adjustment = ADJUSTMENT_LABELS.get(posthoc[0].adjustment, posthoc[0].adjustment)
    stat_name = posthoc[0].statistic_name
    # The Welch t post-hocs (Gamma and count routes) fill mean_diff without a
    # CI; the lognormal post-hoc fills both. So the two are checked separately.
    has_diff = any(r.mean_diff is not None for r in posthoc)
    has_ci = any(r.ci_low is not None and r.ci_high is not None for r in posthoc)
    rows = []
    for r in posthoc:
        row = {"Comparison": r.comparison, f"Statistic ({stat_name})": round(r.statistic, 4)}
        if posthoc[0].adjustment == "bonferroni":
            # Tukey / Games-Howell p-values are adjusted by construction, so
            # only Bonferroni has a separate raw p-value worth showing.
            row["p-value"] = round(r.p_value, 4)
        row[f"p-adj ({adjustment})"] = round(r.p_adj, 4)
        if has_diff:
            row["Mean diff (X − Y)"] = round(r.mean_diff, 4) if r.mean_diff is not None else None
        if has_ci:
            row["CI low"] = round(r.ci_low, 4) if r.ci_low is not None else None
            row["CI high"] = round(r.ci_high, 4) if r.ci_high is not None else None
        row["Significant"] = "✅" if r.is_significant else "❌"
        rows.append(row)
    return pd.DataFrame(rows)


def significance_vs_control(result, control, labels):
    """Per-challenger significance against the control, for the business case.

    Always from the test of means (result.is_significant, or the post-hoc's
    per-pair is_significant), never from distribution_is_significant: a
    distribution difference at equal means is not a revenue effect.
    """
    if len(labels) == 2:
        return {label: result.is_significant for label in labels if label != control}
    significance = {}
    for r in result.posthoc_results or []:
        if control in (r.group_a, r.group_b):
            other = r.group_b if r.group_a == control else r.group_a
            significance[other] = r.is_significant
    return significance


def render_distribution_test(result, labels):
    """Secondary line: the distribution test and, on the Gamma route, the fit.

    The distribution test only says whether the values are distributed
    differently (shape, spread, typical values). It is never a winner.
    """
    if result.distribution_test_name:
        st.write(f"**Distribution test (secondary): {result.distribution_test_name}**")
        parts = []
        if result.distribution_test_statistic is not None:
            parts.append(f"statistic = {result.distribution_test_statistic:.4f}")
        if result.distribution_p_value is not None:
            parts.append(f"p-value = {result.distribution_p_value:.4g}")
        if result.distribution_effect_size is not None:
            name = display_label(EFFECT_LABELS, result.distribution_effect_size_name)
            parts.append(f"{name} = {result.distribution_effect_size:.4f}")
        if parts:
            st.write("* " + ", ".join(parts))
        if result.distribution_is_significant and not result.is_significant:
            st.caption(
                "The distributions differ (shape, spread or typical values), but the "
                "means do not differ significantly. This is not a winner: no variant "
                "changes the average."
            )
        else:
            st.caption(
                "Says only whether the values are distributed differently (shape, spread "
                "or typical values). It does not test the means and never names a winner."
            )
        if result.distribution_effect_size_name == "rank_biserial" and len(labels) == 2:
            st.caption(f"Rank-biserial: positive values mean '{labels[1]}' tends to be "
                       f"higher than '{labels[0]}'.")

    if result.gof_p_values:
        fit = ", ".join(f"'{k}': p = {v:.4g}" for k, v in result.gof_p_values.items())
        # FOE adds a warning (shown below) when any p < 0.05.
        st.write(f"* Gamma goodness of fit (Kolmogorov-Smirnov): {fit}")


def render_two_part(result):
    """Two-part breakdown of a mostly-zero per-visitor KPI (FOE's TwoPartResult).

    One row for conversion and one for spend per buyer. Context for the test
    of means per visitor, which stays the main result; neither row names a
    winner.
    """
    tp = result.two_part
    if tp is None:
        return

    def per_variant(values, fmt):
        return ", ".join(f"'{k}': {fmt(v)}" for k, v in values.items())

    def p_text(p):
        return "could not be tested" if p is None else f"{p:.4g}"

    spend_stat = tp.spend_test_statistic_name
    rows = [
        {
            "Part": "Conversion",
            "Per variant": per_variant(tp.conversion_rates, lambda v: f"{v:.2%}"),
            "Test": tp.conversion_test_name,
            "Statistic": f"χ² = {tp.conversion_statistic:.4f}",
            "p-value": p_text(tp.conversion_p_value),
            "Significant": "✅" if tp.conversion_is_significant else "❌",
        },
        {
            "Part": "Spend per buyer",
            "Per variant": per_variant(tp.spend_means, lambda v: f"{v:.2f}"),
            "Test": tp.spend_test_name,
            "Statistic": (f"{spend_stat} = {tp.spend_statistic:.4f}"
                          if tp.spend_statistic is not None else "—"),
            "p-value": p_text(tp.spend_p_value),
            "Significant": ("—" if tp.spend_is_significant is None
                            else "✅" if tp.spend_is_significant else "❌"),
        },
    ]
    st.write(f"**Two-part breakdown ({tp.zero_share:.0%} of the rows are zero)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Mean per visitor = conversion rate × mean spend per buyer. These tests show "
        "where a difference comes from; the test of means per visitor above is the "
        "main result, and neither part names a winner on its own."
    )


def _ratio_ci_text(r):
    if np.isinf(r.ratio_ci_low) or np.isinf(r.ratio_ci_high):
        return "unbounded"
    return f"{r.ratio_ci_low:.4f} to {r.ratio_ci_high:.4f}"


def render_mean_comparisons(result):
    """Each variant against the control (FOE MeanComparison).

    The lognormal route and the ratio test (with a control) fill
    result.mean_comparisons. Intervals are at 1 − alpha (not
    Bonferroni-adjusted, unlike the post-hoc table's).
    """
    rows = result.mean_comparisons or []
    if not rows:
        return
    level = rows[0].confidence_level
    is_delta = rows[0].method == "delta"
    value = "Value per order" if is_delta else "Mean"
    table = pd.DataFrame([
        {
            "Variant": r.variant,
            f"{value} (variant)": round(r.mean_variant, 4),
            f"{value} (control)": round(r.mean_control, 4),
            "Difference": round(r.mean_diff, 4),
            "Difference CI": f"{r.ci_low:.4f} to {r.ci_high:.4f}",
            "Ratio": round(r.ratio, 4),
            "Ratio CI": _ratio_ci_text(r),
        }
        for r in rows
    ])
    if is_delta:
        st.write(f"**Value per order against the control '{rows[0].control}' (ratio of "
                 f"totals, {level:.0%} intervals)**")
    else:
        st.write(f"**Means against the control '{rows[0].control}' (lognormal test, "
                 f"{level:.0%} intervals)**")
    st.dataframe(table, hide_index=True)
    if is_delta:
        st.caption(
            "Each variant's total over its number of orders, with orders grouped by "
            "buyer (delta method). The ratio CI is Fieller's interval; 'unbounded' means "
            "the control's value is too imprecise to bound a ratio, so read the "
            "difference instead. A ratio of 1.05 means the variant's value per order is "
            "5% higher."
        )
    else:
        st.caption(
            "Means estimated under the lognormal model, so they can differ slightly from "
            "the sample means below. A ratio of 1.05 means the variant's mean is 5% higher. "
            "These intervals are not adjusted for multiple comparisons; the post-hoc "
            "table's are."
        )


def business_case_range_note(rows, grouped_orders=False):
    """Which interval each business-case row's confidence range comes from."""
    methods = {r.get("interval_method") for r in rows}
    if "lognormal" in methods:
        return ("Confidence range: the lognormal test's own interval for the difference "
                "of the means per visitor (two-sided), so it agrees with the test.")
    if grouped_orders:
        return ("Confidence range: normal approximation (delta method) from the order "
                "rates and the standard errors of the value per order, with orders "
                "grouped by buyer.")
    return ("Confidence range: normal approximation from the standard errors of the "
            "means (delta method).")


def fmt_pair(a, b, p=None):
    """Format a post-hoc pair for the conclusion, e.g. 'B vs A (p=0.0012)'."""
    label = f"{a} vs {b}"
    if p is not None and pd.notna(p):
        label += f" (p={p:.4g})"
    return label
