"""Sequential Analysis: an always-valid mSPRT test you can check after every data point.

The page's code lives in utility/sequential_analysis_ui/.
"""

import streamlit as st

from utility.sequential_analysis_ui.analysis import analysis_section
from utility.sequential_analysis_ui.data_entry import render_data_entry_form
from utility.sequential_analysis_ui.documentation import show_documentation
from utility.sequential_analysis_ui.sidebar import setup_sidebar
from utility.sequential_analysis_ui.storage import delete_data_points_by_date, get_experiment_data

st.set_page_config(page_title="Sequential Analysis", layout="wide")


def run():
    st.title("Sequential Experiment Analysis (SPRT)")
    st.markdown("""
    ### Faster A/B Testing with Sequential Analysis
    Standard A/B tests require you to wait for a fixed sample size to avoid "peeking" errors.
    **This tool is different.** It uses **mixture Sequential Probability Ratio Testing (mSPRT)**,
    allowing you to update data and check results **any time** without invalidating your statistics.
    """)

    show_documentation()

    if "params_locked" not in st.session_state:
        st.session_state["params_locked"] = False
    if "fetched_params" not in st.session_state:
        st.session_state["fetched_params"] = {}

    defaults = st.session_state.get("fetched_params", {})
    is_locked = st.session_state.get("params_locked", False)

    # --- SIDEBAR ---
    params = setup_sidebar(defaults, is_locked)

    # --- MAIN CONTENT ---
    exp_id = st.session_state.get("exp_id")

    if not exp_id or not st.session_state.get("params_locked"):
        st.info("**To Begin:** Select 'Start New' to generate an ID and lock your parameters.")
        st.stop()

    st.markdown(f"### Experiment: `{exp_id}`")

    df = get_experiment_data(exp_id)

    # --- DATA ENTRY ---
    render_data_entry_form(exp_id, df, params)

    # --- UNDO FUNCTIONALITY ---
    if not df.empty:
        last_date = df["measurement_date"].max()
        with st.expander("Danger Zone: Undo Entries"):
            st.warning("Deleting data cannot be undone.")
            if st.button(
                f"Delete ALL variant entries for {last_date}", type="primary"
            ):
                delete_data_points_by_date(exp_id, last_date)
                st.rerun()

    # --- ANALYSIS SECTION ---
    if not df.empty:
        analysis_section(df, params)

        with st.expander("View Raw Data"):
            st.dataframe(df.sort_values("measurement_date", ascending=False))
    else:
        st.write("Waiting for data entries...")


if __name__ == "__main__":
    run()
