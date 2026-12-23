"""
Experiment Analysis — Streamlit app (Bayesian + Frequentist A/B testing).

The inputs, statistics and results live in utility/experiment_analysis_ui/.
"""

import streamlit as st

from utility.experiment_analysis_ui import (
    display_dynamic_documentation,
    initialize_session_state,
    render_bayesian_analysis,
    render_frequentist_analysis,
)


st.set_page_config(
    page_title="Experiment Analysis",
    page_icon="🔢",
    layout="wide",
)


def run():
    st.title("Experiment Analysis")
    st.markdown("""
    This app provides methods for Bayesian (beta RVS) and Frequentist analysis (z-test). Choose the appropriate method for your case.
    """)
    st.write("---")
    initialize_session_state()

    analysis_method = st.radio(
        "Choose your analysis method:",
        ("Frequentist Analysis", "Bayesian Analysis"),
        horizontal=True,
        help="Frequentist analysis uses z-tests and confidence intervals to assess statistical significance. Bayesian analysis uses simulations to estimate probabilities and potential business impact."
    )
    st.write("---")
    display_dynamic_documentation(analysis_method)
    st.write("---")

    if analysis_method == "Bayesian Analysis":
        render_bayesian_analysis()
    elif analysis_method == "Frequentist Analysis":
        render_frequentist_analysis()


if __name__ == "__main__":
    run()
