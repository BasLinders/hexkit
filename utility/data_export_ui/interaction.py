"""Interaction export: users classified by their variant combination across experiments."""

from __future__ import annotations

from typing import Optional, cast

import streamlit as st

from utility.bq_client import autodetect_variants
from utility.sql_builder import ExperimentConfig, InteractionParams, VariantPair

from ._common import experiments_valid


def render_interaction_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> Optional[InteractionParams]:

    st.caption(
        "Classifies users by their variant assignment across multiple simultaneous experiments. "
        "Produces one row per combination (AA, AB, BA, BB, …) for interaction effect analysis."
    )

    param_key = st.text_input(
        "Variant parameter key",
        value="exp_variant_string",
        key="int_param_key",
        help=(
            "The GA4 event_params key that stores the experiment variant string. "
            "Common values: 'exp_variant_string' (Convert), "
            "'varify_abtestshort' (Varify). "
            "Check your tagging setup if unsure."
        ),
    )

    n_experiments = st.number_input(
        "Number of experiments",
        min_value=2,
        max_value=20,
        value=2,
        step=1,
        key="int_n_experiments",
        help="Each experiment contributes one character (A or B) to the variant combination label.",
    )

    experiments: list[ExperimentConfig] = []

    for i in range(int(n_experiments)):
        experiments.append(_render_experiment(i, project, dataset, start_date, end_date, param_key))

    st.divider()
    st.subheader("KPIs")
    kpi_transactions = st.checkbox(
        "Transactions",
        value=True,
        key="int_kpi_tx",
        help="Count users with at least one purchase and total transactions per variant combination.",
    )
    kpi_add_to_cart = st.checkbox(
        "Add to cart",
        value=True,
        key="int_kpi_atc",
        help="Count users who added at least one item to cart per variant combination.",
    )

    if not experiments_valid(experiments):
        st.warning("All experiments need a filled Variant A and Variant B string.")
        return None

    return InteractionParams(
        project=project,
        dataset=dataset,
        start_date=start_date,
        end_date=end_date,
        param_key=param_key,
        experiments=experiments,
        kpi_transactions=kpi_transactions,
        kpi_add_to_cart=kpi_add_to_cart,
    )


def _render_experiment(i, project, dataset, start_date, end_date, param_key):
    """Experiment i's label, prefix and A/B variant strings (typed or auto-detected)."""
    with st.expander(f"Experiment {i + 1}", expanded=(i == 0)):
        exp_id = st.text_input(
            "Label (optional)",
            placeholder=f"experiment_{i + 1}",
            key=f"int_exp_{i}_id",
            help="A short name for this experiment used in debug output. Does not affect the query.",
        )
        prefix = st.text_input(
            "Variant prefix (required for auto-detect)",
            placeholder="e.g. EXP-2-",
            key=f"int_exp_{i}_prefix",
            help=(
                "The string that all variant IDs for this experiment start with. "
                "Used to filter auto-detect results to only this experiment's variants. "
                "Example: 'CONV-1004144465-' or 'EXP-42-'."
            ),
        )

        detect_key = f"int_exp_{i}_detected"
        if st.button(
            "🔍 Auto-detect",
            disabled=not param_key or not prefix,
            key=f"int_exp_{i}_detect_btn",
        ):
            with st.spinner("Querying distinct variant strings…"):
                found = autodetect_variants(
                    project, dataset, start_date, end_date, param_key, prefix
                )
                st.session_state[detect_key] = found

        detected = st.session_state.get(detect_key, [])

        if detected:
            sel_a = cast(str, st.selectbox(
                "Variant A", options=detected, key=f"int_exp_{i}_a_sel",
                help="The variant ID string assigned to the control / original experience.",
            ))
            remaining = [s for s in detected if s != sel_a]
            sel_b = cast(str, st.selectbox(
                "Variant B", options=remaining, key=f"int_exp_{i}_b_sel",
                help="The variant ID string assigned to the challenger / treatment experience.",
            ))
            variants = [VariantPair("A", sel_a), VariantPair("B", sel_b)]
        else:
            a_str = st.text_input(
                "Variant A string",
                key=f"int_exp_{i}_a",
                help=(
                    "The full variant ID as it appears in BigQuery. "
                    "Example: 'CONV-1004144465-1004341242'. "
                    "Use auto-detect above to look these up from the dataset."
                ),
            )
            b_str = st.text_input(
                "Variant B string",
                key=f"int_exp_{i}_b",
                help=(
                    "The full variant ID as it appears in BigQuery. "
                    "Example: 'CONV-1004144465-1004341243'. "
                    "Use auto-detect above to look these up from the dataset."
                ),
            )
            variants = [VariantPair("A", a_str), VariantPair("B", b_str)]

        return ExperimentConfig(
            experiment_id=exp_id or f"experiment_{i + 1}",
            prefix=prefix,
            variants=variants,
        )
