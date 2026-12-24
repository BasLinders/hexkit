"""The analysis of the entered data: FOE's mSPRT trajectories, one card per variant, charts."""

import pandas as pd
import streamlit as st

from foe.sequential import SequentialEngine, TestType as FoeSequentialTestType

from .charts import show_power_chart, show_visualization
from .constants import TEST_TYPE_MULTI_SAMPLE, TEST_TYPE_ONE_SAMPLE
from .revenue import compute_revenue_by_label, render_revenue_settings
from .variant_card import LockedTest, render_variant_card


def analysis_section(df, params):
    st.divider()
    st.subheader("Sequential Analysis")

    alpha = params.get("alpha", 0.05)
    beta = params.get("beta", 0.20)
    tau_param = params.get("tau", 0.0004)
    test_type = params.get("test_type", TEST_TYPE_ONE_SAMPLE)
    max_visitors = params.get("max_visitors", 10000)
    num_variants = params.get("num_variants", 1)

    sequential_engine = SequentialEngine()
    foe_test_type = (
        FoeSequentialTestType.MULTI_SAMPLE
        if test_type == TEST_TYPE_MULTI_SAMPLE
        else FoeSequentialTestType.ONE_SAMPLE
    )
    upper_bound, lower_bound = SequentialEngine.calculate_boundaries(
        alpha, beta, num_variants=num_variants
    )
    test = LockedTest(alpha, beta, num_variants, upper_bound, lower_bound)

    variants_to_test = [v for v in df["variant_name"].unique() if v != "Control"]
    chart_data = []
    power_data = []

    p0_param = params.get("p0", 0.10)

    # Runs the LLR/power trajectory for every variant in one pass via the
    # shared FOE SequentialEngine (foe.sequential), instead of a page-local
    # mSPRT implementation. FOE returns one SequentialTrajectory per
    # challenger; input with nothing to analyse yet (no control rows in a
    # two-sample test, no challenger) raises ValueError.
    try:
        trajectories = sequential_engine.process_test_trajectory(
            df=df,
            test_type=foe_test_type,
            tau=tau_param,
            alpha=alpha,
            beta=beta,
            num_variants=num_variants,
            baseline_cr=p0_param if test_type == TEST_TYPE_ONE_SAMPLE else None,
            max_visitors=max_visitors,
            control_group_name="Control",
        )
    except ValueError as exc:
        if test_type == TEST_TYPE_MULTI_SAMPLE:
            st.warning(f"Waiting for data for Control and every variant. ({exc})")
        else:
            st.warning(f"Waiting for data. ({exc})")
        return
    trajectory_by_variant = {t.variant_name: t.to_frame() for t in trajectories}
    # FOE's decision at the latest look: winner | significant_loss | loser
    # (futility) | continue | cap_reached. The mSPRT is two-sided, so the LLR
    # alone can't tell a winner from a significant loss; FOE's status uses the
    # sign of the observed difference as well. Read it instead of re-deriving
    # the outcome from the LLR.
    latest_look_by_variant = {t.variant_name: t.looks[-1] for t in trajectories if t.looks}

    revenue = render_revenue_settings(test_type)
    if revenue.enabled and variants_to_test:
        revenue_by_label, revenue_unavailable_reason = compute_revenue_by_label(
            df, variants_to_test, revenue)
    else:
        revenue_by_label, revenue_unavailable_reason = {}, None

    for variant in variants_to_test:
        merged = trajectory_by_variant.get(variant)
        if merged is not None:
            merged = merged.sort_values("measurement_date").reset_index(drop=True)

        if merged is None or merged.empty:
            if test_type == TEST_TYPE_MULTI_SAMPLE:
                st.warning(
                    f"Waiting for aligned Control & Variant dates for {variant}."
                )
            else:
                st.warning(f"Waiting for data for {variant}.")
            continue

        base_cr = _baseline_cr(merged, test_type, p0_param)

        chart_data.append(
            merged[["measurement_date", "variant_name", "llr", "visitors"]]
        )
        power_data.append(
            merged[["measurement_date", "variant_name", "power"]]
        )

        render_variant_card(
            variant, merged, latest_look_by_variant[variant], base_cr, test,
            revenue.enabled, revenue_by_label.get(variant), revenue_unavailable_reason,
        )

    if chart_data:
        final_chart_df = pd.concat(chart_data)
        show_visualization(final_chart_df, upper_bound, lower_bound)

    if power_data:
        final_power_df = pd.concat(power_data)
        target_power = 1.0 - beta
        show_power_chart(final_power_df, target_power)


def _baseline_cr(merged, test_type, p0_param):
    """The control's latest CR in a multi-sample test; the fixed p0 in a one-sample test."""
    if test_type == TEST_TYPE_MULTI_SAMPLE:
        base_vis = merged.iloc[-1]["control_visitors"]
        return (
            merged.iloc[-1]["control_conversions"] / base_vis if base_vis > 0 else 0
        )
    return p0_param
