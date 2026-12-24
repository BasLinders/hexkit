"""The LLR trajectory and power charts."""

import altair as alt
import pandas as pd
import streamlit as st


def show_visualization(chart_df, upper_bound, lower_bound):
    if chart_df.empty:
        st.warning("No data to visualize yet.")
        return

    y_values = [chart_df["llr"].max(), chart_df["llr"].min(), upper_bound, lower_bound]
    padding = (max(y_values) - min(y_values)) * 0.1
    if padding == 0:
        padding = 1.0
    max_y = max(y_values) + padding
    min_y = min(y_values) - padding

    line = alt.Chart(chart_df).mark_line(point=True).encode(
        x=alt.X("measurement_date:T", title="Date"),
        y=alt.Y(
            "llr:Q",
            title="Log Likelihood Ratio",
            scale=alt.Scale(domain=[min_y, max_y]),
        ),
        color=alt.Color("variant_name:N", title="Variant"),
    )

    # Neutral colours: the test is two-sided, so the zone above the upper
    # boundary holds significant losses as well as wins, and futility (below
    # the lower boundary) is not a loss. The result card gives the direction.
    significance_zone = (
        alt.Chart(pd.DataFrame({"y": [upper_bound], "y2": [max_y]}))
        .mark_rect(color="steelblue", opacity=0.1)
        .encode(y="y", y2="y2")
    )
    futility_zone = (
        alt.Chart(pd.DataFrame({"y": [min_y], "y2": [lower_bound]}))
        .mark_rect(color="gray", opacity=0.1)
        .encode(y="y", y2="y2")
    )
    upper_line = (
        alt.Chart(pd.DataFrame({"y": [upper_bound]}))
        .mark_rule(color="steelblue", strokeDash=[5, 5])
        .encode(y="y")
    )
    lower_line = (
        alt.Chart(pd.DataFrame({"y": [lower_bound]}))
        .mark_rule(color="gray", strokeDash=[5, 5])
        .encode(y="y")
    )

    chart = (
        (significance_zone + futility_zone + upper_line + lower_line + line)
        .properties(height=400)
        .interactive()
    )

    st.markdown("### Test Trajectory")
    st.altair_chart(chart, width="stretch")


def show_power_chart(power_df, target_power):
    """
    Shows estimated power over time for all variants, with a reference line at the target.
    The power values are fixed-horizon approximations — labelled accordingly.
    """
    if power_df.empty:
        return

    y_min = max(power_df["power"].min() - 0.05, 0.0)
    y_max = 1.05

    power_line = alt.Chart(power_df).mark_line(point=True).encode(
        x=alt.X("measurement_date:T", title="Date"),
        y=alt.Y(
            "power:Q",
            title="Estimated Power",
            scale=alt.Scale(domain=[y_min, y_max]),
            axis=alt.Axis(format="%"),
        ),
        color=alt.Color("variant_name:N", title="Variant"),
    )

    target_rule = (
        alt.Chart(pd.DataFrame({"y": [target_power]}))
        .mark_rule(color="orange", strokeDash=[5, 5])
        .encode(y="y")
    )

    target_label = (
        alt.Chart(
            pd.DataFrame(
                {"y": [target_power], "label": [f"Target: {target_power:.0%}"]}
            )
        )
        .mark_text(align="left", dx=6, dy=-8, color="orange", fontSize=11)
        .encode(
            y=alt.Y("y:Q"),
            x=alt.value(0),
            text="label",
        )
    )

    chart = (
        (power_line + target_rule + target_label)
        .properties(height=220)
        .interactive()
    )

    st.markdown("### Power Trajectory")
    st.caption(
        "Fixed-horizon normal approximation at current sample sizes. "
        "mSPRT power is structurally lower — this is an optimistic bound. "
        "Once the estimated power crosses the target line, you have accumulated enough "
        "observations that a fixed-horizon test would be sufficiently powered."
    )
    st.altair_chart(chart, width="stretch")
