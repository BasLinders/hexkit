"""Sample-size mode and power mode."""

from __future__ import annotations

import streamlit as st

from ._common import render_holm_note, render_variance_assumption, unit_label
from .calculations import calculate_power, calculate_sample_size_required, validate_baseline
from .inputs import get_baseline_inputs


def render_sample_size_mode(kpi_type: str) -> None:
    inputs = get_baseline_inputs(kpi_type, include_mde=True)

    if st.button("Calculate Sample Size", type="primary"):
        error = validate_baseline(inputs)
        mde = st.session_state.get("mde", 5)

        if error:
            st.error(error)
        elif mde <= 0:
            st.error("MDE must be greater than 0%.")
        else:
            if inputs.kpi_type == "Binomial":
                p1 = inputs.baseline_conversions / inputs.baseline_visitors
                p2 = p1 * (1 + mde / 100)
                if p2 > 1.0:
                    st.error(
                        f"The expected treatment conversion rate ({p2:.2%}) exceeds 100% "
                        f"given the baseline rate ({p1:.2%}) and MDE ({mde}%). "
                        "Lower the MDE to calculate a sample size."
                    )
                    st.session_state.pop("ss_result", None)
                    return

            sample_size, estimated_days = calculate_sample_size_required(inputs, mde)
            st.session_state["ss_result"] = (sample_size, estimated_days, inputs, mde)

    if "ss_result" in st.session_state:
        sample_size, estimated_days, inputs, mde = st.session_state["ss_result"]
        unit = unit_label(inputs.kpi_type, inputs.analysis_unit).lower()

        st.write("## Sample Size Calculation Results")
        st.write(f"Required sample size for a desired relative MDE of **{mde}%**.")

        render_holm_note(inputs.num_variants)

        st.write(
            f"The required sample size per group (including control) is **{sample_size:,}**."
        )
        render_variance_assumption(inputs)
        if isinstance(estimated_days, int):
            st.write(
                f"With **{inputs.baseline_visitors:,}** total weekly {unit}, "
                f"your test is estimated to run for approximately **{estimated_days} days** "
                "to reach the required sample size per group."
            )
        else:
            st.write(f"Estimated runtime: {estimated_days}.")


def render_power_mode(kpi_type: str) -> None:
    inputs = get_baseline_inputs(kpi_type, include_mde=True, include_weeks=True)

    if st.button("Calculate Power", type="primary"):
        error = validate_baseline(inputs)
        mde = st.session_state.get("mde", 5)
        weeks_to_run = st.session_state.get("weeks_to_run", 4)

        if error:
            st.error(error)
        elif mde <= 0:
            st.error("Expected lift must be greater than 0%.")
        else:
            result = calculate_power(inputs, mde, weeks_to_run)
            if result.capped:
                st.warning(
                    f"An expected lift of {mde}% pushes the variant conversion rate over 100% "
                    f"({result.rate_b:.1%}). The rate was capped at 100% for the calculation."
                )
            st.session_state["power_result"] = (result, inputs, mde, weeks_to_run)

    if "power_result" in st.session_state:
        result, inputs, mde, weeks_to_run = st.session_state["power_result"]

        st.divider()
        st.write(f"### Results for {weeks_to_run}-Week Test with {inputs.num_variants} Variants")

        st.metric(
            label=f"Statistical Power: probability of detecting a {mde}% lift if it truly exists",
            value=f"{result.power:.1%}",
        )
        st.write(
            f"In other words: if a real {mde}% improvement exists, this test setup has a "
            f"**{result.power:.1%} chance** of successfully detecting it."
        )
        render_variance_assumption(inputs)

        if result.power < result.target_power:
            st.warning(
                f"⚠️ **Underpowered.** Your power ({result.power:.1%}) is below your "
                f"minimum threshold of {result.target_power:.1%}. Consider running the test "
                "longer or targeting a higher expected lift."
            )
        else:
            st.success(
                f"✅ **Adequately Powered.** Your test meets the "
                f"{result.target_power:.1%} trustworthiness requirement."
            )
