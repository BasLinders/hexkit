"""Data Export: export BigQuery experiment data for statistical analysis.

The page's code lives in utility/data_export_ui/.
"""

from __future__ import annotations

from typing import Union

import streamlit as st

from utility.bq_ui_components import (
    render_connection_selectors,
    render_date_range,
    render_execution_gate,
    render_gcp_credentials_gate,
    render_sql_build_error,
    render_sql_viewer,
)
from utility.data_export_ui.baseline import render_baseline_inputs
from utility.data_export_ui.experiment import render_experiment_inputs, run_experiment_mode
from utility.data_export_ui.interaction import render_interaction_inputs
from utility.data_export_ui.sequential import render_sequential_inputs
from utility.sql_builder import (
    BaselineParams,
    InteractionParams,
    SequentialParams,
    SqlBuildError,
    build_baseline,
    build_interaction,
    build_sequential,
)

# --- Mode registry -----------------------------------------------------------
# Add new export modes here. Each entry: (key, sidebar_label).
# The key must match the dispatch dict in run().

EXPORT_MODES: list[tuple[str, str]] = [
    ("baseline",     "📊 Baseline export"),
    ("experiment",   "🔢 Experiment data (Binomial / Continuous)"),
    ("sequential",   "🔁 Sequential test"),
    ("interaction",  "🔀 Interaction export"),
]


def build_sql(
    mode: str,
    params: Union[BaselineParams, SequentialParams, InteractionParams],
) -> str:
    """Route params to the correct SQL builder. Experiment mode (binomial /
    continuous, one or both) is handled separately by run_experiment_mode —
    it needs a shared events_* scan and, when both outputs are selected, a
    different (session-based) execution path than the other modes here."""
    builders = {
        "baseline":    lambda p: build_baseline(p),
        "sequential":  lambda p: build_sequential(p),
        "interaction": lambda p: build_interaction(p),
    }
    return builders[mode](params)


def run() -> None:
    st.set_page_config(
        page_title="Data Export",
        page_icon="🗄️",
        layout="wide",
    )

    st.title("Data export")
    st.caption("Export BigQuery experiment data for statistical analysis.")

    # --- GCP credentials + Google sign-in -------------------------------------
    st.divider()
    if not render_gcp_credentials_gate("data_export"):
        st.stop()

    # --- Connection ----------------------------------------------------------
    st.divider()
    project, dataset = render_connection_selectors()
    if not project or not dataset:
        st.stop()

    # --- Date range ----------------------------------------------------------
    st.divider()
    st.subheader("Date range")
    start_date, end_date = render_date_range()

    # --- Mode selector -------------------------------------------------------
    st.divider()
    mode_labels = [label for _, label in EXPORT_MODES]
    mode_keys   = [key   for key, _ in EXPORT_MODES]

    selected_label = st.selectbox(
        "Export mode",
        options=mode_labels,
        key="export_mode",
        help=(
            "Baseline: aggregate site metrics for sample size planning — no experiment variables needed. "
            "Experiment data: binomial (aggregated conversion counts per variant), continuous (row-level "
            "RPV/RPT data), or both from a single shared scan of events_*. "
            "Sequential: binomial export with optional persistence for sequential testing across runs. "
            "Interaction: classify users by variant combination across multiple simultaneous experiments."
        ),
    )
    mode = mode_keys[mode_labels.index(selected_label)]

    # --- Mode-specific inputs ------------------------------------------------
    st.divider()

    dispatch = {
        "baseline":    render_baseline_inputs,
        "experiment":  render_experiment_inputs,
        "sequential":  render_sequential_inputs,
        "interaction": render_interaction_inputs,
    }

    params = dispatch[mode](project, dataset, start_date, end_date)

    if params is None:
        st.stop()

    try:
        if mode == "experiment":
            run_experiment_mode(project, dataset, params)
            return

        # --- SQL preview -----------------------------------------------------
        sql = build_sql(mode, params)
    except SqlBuildError as e:
        render_sql_build_error(e)
        st.stop()
    render_sql_viewer(sql, key=f"{mode}_sql")

    # --- Execution gate ------------------------------------------------------
    render_execution_gate(
        project, dataset, sql, result_key=f"{mode}_result",
        # Sequential SQL is a script (CREATE TABLE, INSERT): no dry run or preview.
        is_script=mode == "sequential",
    )


if __name__ == "__main__":
    run()
