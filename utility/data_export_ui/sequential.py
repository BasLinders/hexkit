"""Sequential test export: binomial data with optional cumulative persistence."""

from __future__ import annotations

from typing import Literal, Optional, cast

import streamlit as st

from utility.bq_ui_components import render_kpi_checkboxes, render_variant_inputs
from utility.sql_builder import SequentialParams

from ._common import experiments_valid


def render_sequential_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> Optional[SequentialParams]:

    param_key, match_strategy, exp_prefix, experiments = render_variant_inputs(
        project, dataset, start_date, end_date,
        key_prefix="seq",
        show_multi_experiment=False,
    )
    match_strategy = cast(Literal["exact", "like"], match_strategy)

    use_persistence, cumulative_table, reset_cumulative = _render_persistence(project, dataset)

    st.divider()
    kpis = render_kpi_checkboxes(
        project, dataset, start_date, end_date,
        key_prefix="seq_kpi",
        show_device_split=True,
    )

    if not experiments_valid(experiments):
        st.warning("Configure at least one experiment with filled variant strings to continue.")
        return None

    return SequentialParams(
        project=project,
        dataset=dataset,
        start_date=start_date,
        end_date=end_date,
        param_key=param_key,
        experiments=experiments,
        use_persistence=use_persistence,
        reset_cumulative_data=reset_cumulative,
        cumulative_table=cumulative_table,
        kpi_transactions=kpis.get("kpi_transactions", True),
        kpi_add_to_cart=kpis.get("kpi_add_to_cart", True),
        kpi_aov=kpis.get("kpi_aov", True),
        kpi_ideal=kpis.get("kpi_ideal", False),
        kpi_device_split=kpis.get("kpi_device_split", True),
        kpi_login=kpis.get("kpi_login", False),
        kpi_create_account=kpis.get("kpi_create_account", False),
    )


def _render_persistence(project, dataset):
    """Cumulative persistence: (use it, table, reset confirmed)."""
    st.divider()
    st.subheader("Persistence")

    use_persistence = st.toggle(
        "Use cumulative persistence",
        value=True,
        help=(
            "New users are appended to a permanent BQ table. "
            "The final result aggregates over all historical runs. "
            "Disable to query only the current date range."
        ),
        key="seq_persistence",
    )

    cumulative_table = ""
    reset_cumulative = False

    if use_persistence:
        cumulative_table = st.text_input(
            "Cumulative table",
            value=f"{project}.{dataset}.cumulative_test_data",
            help="Full path: project.dataset.table_name. Created automatically if it does not exist.",
            key="seq_cumulative_table",
        )

        st.markdown("---")
        st.markdown("**⚠️ Danger zone**")
        reset_cumulative = st.toggle(
            "Reset — truncate all historical data",
            value=False,
            help="TRUNCATES the cumulative table. This cannot be undone.",
            key="seq_reset",
        )
        if reset_cumulative:
            st.error(
                f"This will delete **all** data in `{cumulative_table}`. "
                "Cannot be undone. Check the box below to confirm."
            )
            confirmed = st.checkbox(
                "I understand — permanently delete all cumulative data",
                key="seq_reset_confirm",
            )
            if not confirmed:
                reset_cumulative = False

    return use_persistence, cumulative_table, reset_cumulative
