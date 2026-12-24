"""Experiment data export: binomial and/or continuous outputs from one shared scan."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, Optional, cast

import streamlit as st

from utility.bq_ui_components import (
    render_combined_execution_gate,
    render_kpi_checkboxes,
    render_sql_viewer,
    render_user_filter,
    render_variant_inputs,
)
from utility.sql_builder import (
    BinomialParams,
    ContinuousParams,
    build_binomial_from_shared_scan,
    build_continuous_from_shared_scan,
    build_experiment_session_output_sql,
    build_experiment_shared_scan_temp_table_sql,
    build_experiment_single_output_sql,
    build_shared_scan_select,
    experiment_shared_scan_flags,
)

from ._common import experiments_valid
from .execution import render_execution_gate


def render_experiment_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> Optional[dict]:
    """
    Merged binomial + continuous mode. Checking one output behaves exactly
    like the old dedicated binomial/continuous modes. Checking both scans
    events_* once (shared_scan) and returns two separate result tables —
    see run_experiment_mode / render_combined_execution_gate.
    """
    st.subheader("Output(s)")
    col1, col2 = st.columns(2)
    with col1:
        want_binomial = st.checkbox(
            "Binomial (aggregated conversion counts per variant)",
            value=True,
            key="exp_want_binomial",
            help="Visitor and conversion counts per variant, for conversion-rate KPIs.",
        )
    with col2:
        want_continuous = st.checkbox(
            "Continuous (row-level RPV / RPT data)",
            value=False,
            key="exp_want_continuous",
            help="One row per user (or user-transaction), for revenue-per-visitor or revenue-per-transaction analysis.",
        )

    if not want_binomial and not want_continuous:
        st.warning("Select at least one output — Binomial, Continuous, or both.")
        return None

    if want_binomial and want_continuous:
        st.info(
            "Both outputs selected — events_* is scanned once and shared between them, "
            "instead of scanning it twice.",
            icon="💡",
        )

    param_key, match_strategy, exp_prefix, experiments = render_variant_inputs(
        project, dataset, start_date, end_date,
        key_prefix="exp",
        show_multi_experiment=want_binomial and not want_continuous,
    )
    match_strategy = cast(Literal["exact", "like"], match_strategy)

    st.divider()
    post_exposure = st.toggle(
        "Post-exposure filtering",
        value=True,
        help="Only count events that occurred after the user's first experiment exposure. Recommended.",
        key="exp_post_exposure",
    )

    st.divider()
    filter_type, filter_value = render_user_filter(
        project, dataset, start_date, end_date, key_prefix="exp",
    )

    binomial_params: Optional[BinomialParams] = None
    continuous_params: Optional[ContinuousParams] = None

    if want_binomial:
        st.divider()
        kpis = render_kpi_checkboxes(
            project, dataset, start_date, end_date,
            key_prefix="exp_bin_kpi",
            show_device_split=True,
        )
        binomial_params = BinomialParams(
            project=project,
            dataset=dataset,
            start_date=start_date,
            end_date=end_date,
            param_key=param_key,
            match_strategy=match_strategy,
            experiments=experiments,
            post_exposure_filter=post_exposure,
            kpi_transactions=kpis.get("kpi_transactions", True),
            kpi_add_to_cart=kpis.get("kpi_add_to_cart", True),
            kpi_aov=kpis.get("kpi_aov", True),
            kpi_ideal=kpis.get("kpi_ideal", False),
            kpi_device_split=kpis.get("kpi_device_split", True),
            kpi_login=kpis.get("kpi_login", False),
            kpi_create_account=kpis.get("kpi_create_account", False),
            filter_type=filter_type,
            filter_value=filter_value,
        )

    if want_continuous:
        st.divider()
        device_filter, query_mode = _render_continuous_options()
        continuous_params = ContinuousParams(
            project=project,
            dataset=dataset,
            start_date=start_date,
            end_date=end_date,
            param_key=param_key,
            match_strategy=match_strategy,
            experiments=experiments,
            device_filter=device_filter,
            query_mode=query_mode,
            post_exposure_filter=post_exposure,
            filter_type=filter_type,
            filter_value=filter_value,
        )

    if not experiments_valid(experiments):
        st.warning("All experiments need at least two filled variant strings to continue.")
        return None

    return {"binomial": binomial_params, "continuous": continuous_params}


def run_experiment_mode(project: str, dataset: str, selected: dict) -> None:
    """
    Builds and executes SQL for the merged binomial/continuous "Experiment
    data" mode. One output selected -> a single ordinary query (shared_scan
    as a plain CTE), routed through the existing single-result execution
    gate below, same as any other mode. Both selected, or multi-experiment
    mode queuing more than one experiment -> shared_scan is materialized
    once via a BigQuery session and each output/experiment combination is
    read from it as its own query, via the shared render_combined_execution_gate.

    Multi-experiment mode (bp.experiments has more than one entry — only
    reachable for binomial-only, since show_multi_experiment is forced off
    whenever continuous is also selected) used to silently query only
    experiments[0]: build_binomial_from_shared_scan/build_continuous_from_shared_scan
    both only ever read p.experiments[0], so every experiment past the first
    was configured by the user but never actually queried, with no error or
    warning. Rather than teaching those two (already-complex) builders to
    union N experiments' worth of CTEs internally, each experiment gets its
    own params copy (dataclasses.replace with experiments=[exp]) and its own
    downstream query against the one shared shared_scan — the same pattern
    already used for the binomial+continuous-both-selected case, just keyed
    by experiment instead of by output type.
    """
    bp: Optional[BinomialParams] = selected.get("binomial")
    cp: Optional[ContinuousParams] = selected.get("continuous")
    ref = bp or cp
    if ref is None:
        return  # render_experiment_inputs already guards against this

    need_page_location, need_payment_type = experiment_shared_scan_flags(bp, cp)
    shared_scan_select = build_shared_scan_select(
        ref.project, ref.dataset, ref.start_date, ref.end_date, ref.param_key,
        need_page_location, need_payment_type,
    )

    multi_experiment = len(ref.experiments) > 1

    if multi_experiment:
        # Only reachable for binomial-only (continuous forces single-experiment
        # via show_multi_experiment=want_binomial and not want_continuous).
        create_temp_sql = build_experiment_shared_scan_temp_table_sql(shared_scan_select)
        select_sqls: dict[str, str] = {}
        sql_blocks = [create_temp_sql]
        for exp in bp.experiments:
            exp_bp = replace(bp, experiments=[exp])
            exp_sql = build_experiment_session_output_sql(build_binomial_from_shared_scan(exp_bp))
            label = f"experiment_{exp.experiment_id}" if exp.experiment_id else f"experiment_{len(select_sqls) + 1}"
            select_sqls[label] = exp_sql
            sql_blocks.append(f"-- Experiment {exp.experiment_id}\n{exp_sql}")

        render_sql_viewer("\n".join(sql_blocks), key="experiment_multi_sql")
        render_combined_execution_gate(
            project, dataset, shared_scan_select, create_temp_sql,
            select_sqls,
            result_key_prefix="experiment",
        )
    elif bp and cp:
        create_temp_sql = build_experiment_shared_scan_temp_table_sql(shared_scan_select)
        binomial_sql   = build_experiment_session_output_sql(build_binomial_from_shared_scan(bp))
        continuous_sql = build_experiment_session_output_sql(build_continuous_from_shared_scan(cp))

        render_sql_viewer(
            f"{create_temp_sql}\n{binomial_sql}\n{continuous_sql}",
            key="experiment_combined_sql",
        )
        render_combined_execution_gate(
            project, dataset, shared_scan_select, create_temp_sql,
            {"binomial": binomial_sql, "continuous": continuous_sql},
            result_key_prefix="experiment",
        )
    else:
        label = "binomial" if bp else "continuous"
        chain = build_binomial_from_shared_scan(bp) if bp else build_continuous_from_shared_scan(cp)
        sql = build_experiment_single_output_sql(shared_scan_select, chain)

        render_sql_viewer(sql, key=f"experiment_{label}_sql")
        render_execution_gate(project, dataset, sql, f"experiment_{label}")


def _render_continuous_options():
    """(device filter, query mode) for the continuous output."""
    col1, col2 = st.columns(2)
    with col1:
        device_filter = cast(
            Literal["all", "desktop", "mobile"],
            st.radio(
                "Device filter",
                options=["all", "desktop", "mobile"],
                format_func=str.capitalize,
                horizontal=True,
                key="exp_cont_device_filter",
                help="Applied at query level — only the selected device type is returned.",
            ),
        )
    with col2:
        query_mode = cast(
            Literal["all_users", "revenue_only"],
            st.radio(
                "Query mode",
                options=["all_users", "revenue_only"],
                format_func=lambda x: (
                    "All exposed users (revenue per visitor)"
                    if x == "all_users"
                    else "Users with revenue only (revenue per transaction)"
                ),
                key="exp_cont_query_mode",
                help=(
                    "All exposed users: LEFT JOIN on purchases — non-buyers get revenue = 0. "
                    "Use this for revenue-per-visitor analysis where zero values matter. "
                    "Revenue only: INNER JOIN — excludes non-buyers entirely. "
                    "Use this for revenue-per-transaction analysis."
                ),
            ),
        )
    return device_filter, query_mode
