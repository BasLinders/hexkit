"""The baseline inputs shared by the MDE, sample-size and power modes."""

from __future__ import annotations

import streamlit as st

from ._common import render_analysis_unit, unit_label
from .distribution import continuous_metric_inputs
from .models import BaselineInputs


def get_baseline_inputs(
    kpi_type: str,
    include_mde: bool = False,
    include_weeks: bool = False,
) -> BaselineInputs:
    """Render common input widgets and return a BaselineInputs dataclass.
    Widget state is read from / persisted in st.session_state."""
    st.write("### Baseline Data")

    # Analysis unit is chosen first for a continuous KPI, because it determines
    # what the weekly-volume field counts (visitors vs transactions).
    analysis_unit = "per_transaction"
    if kpi_type == "Continuous":
        analysis_unit = render_analysis_unit(
            "cont_analysis_unit",
            help=(
                "**Per visitor** averages the metric over every visitor, counting "
                "non-buyers as 0; the usual business outcome and the unit you "
                "randomise on. Volume is counted in **visitors**.\n\n"
                "**Per transaction** measures average order value among buyers only. "
                "Volume is counted in **transactions** (≈ visitors × conversion rate)."
            ),
        )

    unit = unit_label(kpi_type, analysis_unit).lower()
    st.write(f"Enter weekly {unit}, the KPI baseline, and the test parameters.")

    col1, col2 = st.columns(2)
    with col1:
        st.number_input(
            "Number of variants (including control):",
            min_value=2, step=1,
            value=st.session_state.get("num_variants", 2),
            key="num_variants",
        )
        st.number_input(
            f"Total weekly {unit} (all variants combined):",
            min_value=0, step=1,
            value=st.session_state.get("baseline_visitors", 0),
            key="baseline_visitors",
            help=(
                f"The combined weekly number of {unit} across every variant. "
                "Each calculation divides this by the number of variants to get a "
                "per-variant figure. This must match the analysis unit above."
            ),
        )
        if kpi_type == "Binomial":
            st.number_input(
                "Conversions among those weekly visitors:",
                min_value=0, step=1,
                value=st.session_state.get("baseline_conversions", 0),
                key="baseline_conversions",
            )
    with col2:
        st.number_input(
            "Desired confidence level (e.g., 95%):",
            min_value=0, max_value=100, step=1,
            value=st.session_state.get("risk", 95),
            key="risk",
        )
        st.number_input(
            "Minimum trustworthiness / Power (e.g., 80%):",
            min_value=0, max_value=100, step=1,
            value=st.session_state.get("trust", 80),
            key="trust",
        )
        if include_mde:
            st.number_input(
                "What MDE / expected lift are you aiming for (%):",
                min_value=1, max_value=100, step=1,
                value=st.session_state.get("mde", 5),
                key="mde",
            )
        if include_weeks:
            st.slider(
                "Test Duration (Weeks)",
                min_value=1, max_value=6, value=4,
                key="weeks_to_run",
            )

    st.radio(
        "Hypothesis type:",
        options=["One-sided", "Two-sided"],
        index=["One-sided", "Two-sided"].index(
            st.session_state.get("tails", "One-sided")
        ),
        horizontal=True,
        key="tails",
        help=(
            "Choose **One-sided** when testing only for improvement (B > A) or decline (B < A). "
            "Choose **Two-sided** when testing for any difference regardless of direction."
        ),
    )

    kpi_mean, kpi_variance, variance_scaling = 0.0, 0.0, "equal"
    if kpi_type == "Continuous":
        st.write("#### Continuous KPI")
        # The treatment-variance assumption applies to all three modes: foe's
        # MDE table is the exact inverse of its sample size under the same
        # scaling, so MDE, sample size and power stay consistent.
        kpi_mean, kpi_variance, variance_scaling = continuous_metric_inputs(
            analysis_unit, show_variance_toggle=True
        )

    return BaselineInputs(
        kpi_type=kpi_type,
        num_variants=st.session_state["num_variants"],
        baseline_visitors=st.session_state["baseline_visitors"],
        risk=st.session_state["risk"],
        trust=st.session_state["trust"],
        tails=st.session_state["tails"],
        baseline_conversions=st.session_state.get("baseline_conversions", 0),
        kpi_mean=kpi_mean,
        kpi_variance=kpi_variance,
        variance_scaling=variance_scaling,
        analysis_unit=analysis_unit,
    )
