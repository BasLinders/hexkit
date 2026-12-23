"""
Pre-test analysis: plan an A/B test's runtime, sample size and power.

The inputs, calculations and modes live in utility/pre_test_analysis_ui/.
"""

from __future__ import annotations

import streamlit as st

from utility.pre_test_analysis_ui import (
    render_mde_mode,
    render_power_mode,
    render_sample_size_mode,
    render_seasonal_mode,
)

st.set_page_config(
    page_title="Pre-test analysis",
    page_icon="🔢",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run() -> None:
    st.title("Pre-test analysis")
    st.write("This tool helps you plan the runtime and power of your A/B experiments.")

    with st.expander("How to choose the right method", expanded=False):
        st.markdown("""
        **KPI type**
        * *Binomial:* a yes/no outcome per visitor; conversion rate, signup rate, bounce.
        * *Continuous:* a real-valued outcome per unit; revenue per visitor, time on
          site. A Gamma model captures the positive, right-skewed shape of these
          metrics and supplies the mean and variance the calculations need. Discrete
          count metrics (e.g. items per order) are auto-detected when fitting from
          data and use a Negative Binomial model instead, since count data is
          overdispersed in a way Gamma doesn't capture.

        **1. MDE Projection (Fixed Duration)**
        * *Best for:* Strict deadlines.
        * *Scenario:* "We only have 4 weeks. What's the smallest effect we can reliably detect?"
        * *Output:* MDE for Weeks 1-6, plus a sensitivity matrix for traffic scenarios.

        **2. Sample Size Calculation (Target Effect)**
        * *Best for:* Specific improvement goals.
        * *Scenario:* "We need to detect a 5% lift. How long will that take?"
        * *Output:* Required sample size per group and estimated runtime in days.

        **3. Power Calculation for Desired Lift**
        * *Best for:* Reality checks and resource allocation.
        * *Scenario:* "Product expects a 5% lift, and we have 4 weeks. What are the odds we detect it?"
        * *Output:* Statistical power (probability of detecting the expected lift) vs. your threshold.

        **4. Seasonal Forecasting (Prophet)**
        * *Best for:* Volatile or event-driven sites (e.g., approaching Black Friday).
        * *Why:* Standard calculators assume flat traffic. This method forecasts daily traffic from
          historical data, preventing under-powering during traffic dips. *(Works for both
          binomial and continuous KPIs; a continuous KPI also needs a coefficient of variation.)*
        """)

    kpi_choice = st.radio(
        "KPI type:",
        ["Binomial (conversion rate)", "Continuous (revenue, items per order, …)"],
        horizontal=True,
        key="kpi_type_radio",
        help=(
            "Choose Binomial for yes/no outcomes (conversion). Choose Continuous for "
            "real-valued outcomes (revenue, items per order, …) -- modelled with a "
            "Gamma fit, or a Negative Binomial fit if the data looks like a count."
        ),
    )
    kpi_type = "Binomial" if kpi_choice.startswith("Binomial") else "Continuous"

    calculation_mode = st.selectbox(
        "Select Calculation Mode:",
        (
            "Calculate MDE based on Runtime",
            "Calculate Sample Size based on MDE",
            "Calculate Power for Desired Lift",
            "Seasonal (Prophet Forecast)",
        ),
        help=(
            "Choose MDE or Sample Size for stable traffic. "
            "Choose Seasonal for volatile/seasonal traffic. "
            "Choose Power to validate whether an expected uplift is detectable."
        ),
        key="calculation_mode",
    )

    if calculation_mode == "Calculate MDE based on Runtime":
        render_mde_mode(kpi_type)
    elif calculation_mode == "Calculate Sample Size based on MDE":
        render_sample_size_mode(kpi_type)
    elif calculation_mode == "Calculate Power for Desired Lift":
        render_power_mode(kpi_type)
    else:
        render_seasonal_mode(kpi_type)


if __name__ == "__main__":
    run()
