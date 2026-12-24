"""One decision card per variant: boundaries, evidence, power, progress and the decision."""

import math
from dataclasses import dataclass

import numpy as np
import streamlit as st

from .revenue import render_revenue_impact


@dataclass
class LockedTest:
    """The locked test parameters and the mSPRT boundaries they give."""
    alpha: float
    beta: float
    num_variants: int
    upper_bound: float
    lower_bound: float


def render_variant_card(
    variant, merged, latest_look, base_cr, test: LockedTest,
    revenue_enabled, revenue_result, revenue_unavailable_reason,
):
    """The expander with one variant's metrics and FOE's decision at its latest look."""
    latest_vis = merged.iloc[-1]["visitors"]
    latest_conv = merged.iloc[-1]["conversions"]

    # --- VARIANT DECISION CARDS ---
    latest_llr = latest_look.llr
    status = latest_look.status
    variant_ahead = latest_look.observed_diff > 0
    latest_cr = latest_conv / latest_vis if latest_vis > 0 else 0

    with st.expander(f"Metrics: {variant}", expanded=True):
        _render_boundaries(latest_llr, test)

        st.write(
            f"**Observed CR:** {latest_cr:.2%} vs **Baseline CR:** {base_cr:.2%}"
        )
        show_always_valid_evidence(latest_look, test.alpha, test.num_variants)

        _render_power_metrics(merged, test.beta)
        _render_progress(latest_llr, test.upper_bound, test.lower_bound)
        est_days = _render_time_estimate(
            merged, status, latest_llr, variant_ahead, latest_vis, test.upper_bound)
        _render_decision(variant, status)

        render_revenue_impact(revenue_enabled, revenue_result, revenue_unavailable_reason, est_days)


def _render_boundaries(latest_llr, test):
    """The futility and significance bounds around the current LLR."""
    alpha, num_variants = test.alpha, test.num_variants
    upper_bound, lower_bound = test.upper_bound, test.lower_bound
    col1, col2, col3 = st.columns(3)
    col1.metric("Lower Bound (Futility)", f"{lower_bound:.2f}")
    col2.metric("Current LLR", f"{latest_llr:.2f}")
    col3.metric(
        "Upper Bound (Significance)", f"{upper_bound:.2f}",
        help="Crossing it means the variant differs from the baseline, in either "
             "direction: the test is two-sided.",
    )

    # Note Bonferroni adjustment when multiple variants are present
    if num_variants > 1:
        st.caption(
            f"ℹ️ Upper bound raised from {np.log(1 / alpha):.2f} to {upper_bound:.2f} "
            f"(Bonferroni correction for {num_variants} variants — controls family-wise false positive rate)."
        )


def _render_power_metrics(merged, beta):
    """Target and estimated power, a fixed-horizon approximation."""
    # --- POWER METRICS ---
    latest_power = merged.iloc[-1]["power"]
    latest_beta_est = 1.0 - latest_power
    target_power = 1.0 - beta

    pm_col1, pm_col2, pm_col3 = st.columns(3)
    pm_col1.metric(
        "Target Power",
        f"{target_power:.0%}",
        help="1 − β as set when the experiment was locked.",
    )
    pm_col2.metric(
        "Estimated Power",
        f"{latest_power:.0%}",
        delta=f"{latest_power - target_power:+.0%} vs target",
        delta_color="normal",
    )
    pm_col3.metric(
        "Est. Type II error (β)",
        f"{latest_beta_est:.0%}",
        help="1 − estimated power at the current sample size: the chance of missing a real "
             "effect the size of the MDE. Not the same as the False Negative Discovery Rate "
             "on the Experiment Analysis page, which is the chance a flat result hides a "
             "real effect.",
    )
    st.caption(
        "⚠️ Fixed-horizon approximation — mSPRT power is structurally lower. "
        "Use this as a directional signal, not a guarantee."
    )


def _render_progress(latest_llr, upper_bound, lower_bound):
    """Progress towards whichever boundary the LLR is heading for."""
    # --- PROGRESS BAR ---
    # Show progress toward whichever boundary the LLR is heading for.
    # A test heading toward futility is making a decision too — it deserves its own signal.
    if latest_llr >= 0:
        progress = min((latest_llr / upper_bound) * 100, 100)
        progress_label = "Progress to Significance Boundary"
    else:
        # Both latest_llr and lower_bound are negative; their ratio is positive.
        progress = min((latest_llr / lower_bound) * 100, 100)
        progress_label = "Progress to Futility Boundary"

    st.write(f"**{progress_label}:** {progress:.0f}%")
    st.progress(progress / 100)


def _render_time_estimate(merged, status, latest_llr, variant_ahead, latest_vis, upper_bound):
    """A rough estimate of the days left to the significance boundary; returns it, or None."""
    # --- TIME ESTIMATION ---
    first_date = merged["measurement_date"].min()
    last_date = merged["measurement_date"].max()
    days_elapsed = max((last_date - first_date).days, 1)
    est_days = None

    # Only while the variant is ahead: climbing towards the upper
    # boundary with the variant behind leads to a significant loss.
    if status == "continue" and latest_llr > 0 and variant_ahead:
        avg_daily_visitors = latest_vis / days_elapsed
        llr_per_vis = latest_llr / latest_vis
        remaining_llr = upper_bound - latest_llr

        if llr_per_vis > 0 and avg_daily_visitors > 0:
            est_vis_needed = remaining_llr / llr_per_vis
            est_days = est_vis_needed / avg_daily_visitors
            st.info(
                f"**Rough Estimate:** Assuming linear growth, you need approx. "
                f"**{est_vis_needed:.0f}** more visitors (**{est_days:.1f} days**) "
                f"to reach the significance boundary."
            )
    return est_days


def _render_decision(variant, status):
    """FOE's decision at the latest look."""
    # --- DECISION LOGIC (FOE's status at the latest look) ---
    if status == "winner":
        st.success(
            f"**Result: SIGNIFICANT POSITIVE** - {variant} is performing better than "
            f"the baseline. You can stop."
        )
    elif status == "significant_loss":
        st.error(
            f"**Result: SIGNIFICANT LOSS** - {variant} has crossed the significance "
            f"boundary, and it is performing worse than the baseline. Stop the test "
            f"and don't roll the variant out."
        )
    elif status == "loser":
        st.warning(
            f"**Result: FUTILITY** - {variant} has crossed the lower boundary. The data "
            f"favour no difference over a difference of the size the test was set up "
            f"to detect (its MDE). A smaller effect, positive or negative, is not ruled "
            f"out; stopping now gives up on detecting it."
        )
    elif status == "cap_reached":
        st.warning("Maximum sample size reached without a decision.")
    else:
        st.info("INCONCLUSIVE - Continue collecting data.")


def _fmt_pp(value):
    """A difference in rates as signed percentage points; infinite ends as ±∞."""
    if math.isinf(value):
        return "−∞" if value < 0 else "∞"
    return f"{value * 100:+.2f} pp"


def show_always_valid_evidence(look, alpha, num_variants):
    """
    FOE's always-valid p-value and interval at the latest look. Unlike a
    z-test on the counts so far, they stay valid however often the data are
    checked. Both are at the per-comparison level alpha / num_variants
    (Bonferroni, as the upper bound), and the p-value is at or below it
    exactly when the LLR has crossed the upper bound.
    """
    if look.always_valid_p_value is None or look.ci_diff_low is None:
        return
    level = alpha / num_variants
    av_col1, av_col2 = st.columns(2)
    av_col1.metric(
        "Always-valid p-value",
        f"{look.always_valid_p_value:.4f}",
        help=f"Significant at or below {level:.4g}"
             + (f" (α = {alpha:.2g} split over {num_variants} variants)" if num_variants > 1 else "")
             + ". Unlike the p-value of a z-test on the counts so far, it stays valid "
               "however often you check the data. It only goes down as data come in.",
    )
    av_col2.metric(
        f"Always-valid {1 - level:.4g} interval for the difference",
        f"{_fmt_pp(look.ci_diff_low)} to {_fmt_pp(look.ci_diff_high)}",
        help="Variant rate minus the baseline rate, in percentage points. It covers the "
             "true difference however often you check the data, and excludes 0 exactly "
             "when the test has crossed the significance boundary. It only narrows over "
             "time.",
    )
