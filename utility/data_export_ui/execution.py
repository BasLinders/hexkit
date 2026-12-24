"""Building the SQL and the pre-execution check, run and export for a single query."""

from __future__ import annotations

from typing import Optional, Union

import streamlit as st

from utility.bq_client import df_to_csv_bytes, dry_run, export_to_sheets, get_monthly_usage, run_preview, run_query
from utility.sql_builder import (
    BaselineParams,
    InteractionParams,
    SequentialParams,
    build_baseline,
    build_interaction,
    build_sequential,
)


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


# --- Execution gate ----------------------------------------------------------

def render_execution_gate(
    project: str,
    dataset: str,
    sql: str,
    mode: str,
) -> None:
    """
    Pre-execution check panel.
    - Always runs BQ dry-run and shows estimated scan size.
    - Fetches this month's project-level usage from INFORMATION_SCHEMA
      and shows remaining free-tier budget with a progress bar.
    - Sequential mode skips dry-run (DDL/DML not supported by BQ dry-run).
    - Preview (LIMIT 25) available for SELECT-only modes.
    - Full run always gated behind confirm button.
    """
    st.divider()
    st.subheader("Pre-execution check")

    result_key  = f"{mode}_result"
    is_dml_mode = mode == "sequential"

    cost = _estimate_cost(project, sql, is_dml_mode)
    if cost is None:
        return
    _render_budget_panel(project, dataset, cost, is_dml_mode)
    _render_preview_and_run(project, sql, result_key, is_dml_mode)

    df_result = st.session_state.get(result_key)
    if df_result is not None:
        st.dataframe(df_result, use_container_width=True)
        _render_export_row(df_result, result_key, project)


def _estimate_cost(project, sql, is_dml_mode):
    """The dry-run cost estimate; None (after showing the error) when the dry run fails."""
    # --- Dry-run cost estimate ------------------------------------------------
    if is_dml_mode:
        st.info(
            "Sequential queries contain DDL/DML statements (CREATE TABLE, INSERT). "
            "BigQuery does not support dry-run cost estimation for scripts — "
            "scan cost cannot be shown in advance.",
            icon="ℹ️",
        )
        cost: dict = {"bytes": 0, "gb": 0.0, "display": "N/A", "error": "dml", "is_dml": True}
    else:
        with st.spinner("Estimating scan cost…"):
            cost = dry_run(project, sql)

        if cost["error"] and not cost["is_dml"]:
            st.error(f"Dry-run failed: {cost['error']}")
            return None

    return cost


def _render_budget_panel(project, dataset, cost, is_dml_mode):
    """This query's scan against the project's monthly free-tier usage."""
    # --- Monthly budget panel -------------------------------------------------
    with st.spinner("Fetching monthly usage…"):
        usage = get_monthly_usage(project, dataset)

    # Annotate cost dict with share of remaining budget (if both are known)
    query_pct_of_remaining: Optional[float] = None
    if not is_dml_mode and not cost["error"] and usage["remaining_bytes"] > 0:
        query_pct_of_remaining = round(
            (cost["bytes"] / usage["remaining_bytes"]) * 100, 3
        )

    # Metrics row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "This query",
            cost["display"] if not is_dml_mode else "N/A (script)",
            help="Estimated bytes scanned by this query (BigQuery dry-run).",
        )
    with col2:
        st.metric(
            "Used this month",
            usage["used_display"] if not usage["error"] else "Unavailable",
            help=(
                "Bytes processed by all queries in this project since the 1st of the month. "
                "Sourced from INFORMATION_SCHEMA.JOBS_BY_PROJECT. "
                "Cached for 5 minutes."
            ),
        )
    with col3:
        st.metric(
            "Remaining free tier",
            usage["remaining_display"] if not usage["error"] else "Unavailable",
            help="Remaining bytes in the 1 TB/month BigQuery free tier for this project.",
        )

    # Progress bar + contextual labels
    if not usage["error"]:
        used_pct   = usage["used_pct"] / 100          # st.progress expects 0.0–1.0
        st.progress(
            min(used_pct, 1.0),
            text=(
                f"{usage['used_display']} of 1 TB used this month "
                f"({usage['used_pct']}%)"
            ),
        )
        if query_pct_of_remaining is not None:
            st.caption(
                f"This query consumes **{query_pct_of_remaining}%** "
                f"of your remaining {usage['remaining_display']} budget."
            )
    elif usage["permission_denied"]:
        st.caption(
            "ℹ️ Monthly usage unavailable — "
            "the authenticated account needs `bigquery.jobs.list` at project level."
        )
    else:
        st.caption(f"ℹ️ Monthly usage unavailable: {usage['error']}")


def _render_preview_and_run(project, sql, result_key, is_dml_mode):
    """Preview (SELECT modes only) and the confirmed full run, stored under result_key."""
    # --- Preview + run -------------------------------------------------------
    if not is_dml_mode:
        if st.button("👁️ Preview (25 rows)", key=f"{result_key}_preview"):
            with st.spinner("Running preview…"):
                try:
                    df_preview = run_preview(project, sql, limit=25)
                    st.dataframe(df_preview, use_container_width=True)
                except Exception as e:
                    st.error(f"Preview failed: {e}")

    st.markdown("---")
    if st.button("✅ Run full query", type="primary", key=f"{result_key}_run"):
        with st.spinner("Running query…"):
            try:
                df = run_query(project, sql)
                st.session_state[result_key] = df
                # Invalidate usage cache so the next gate shows updated consumption
                st.session_state.pop(f"monthly_usage_{project}", None)
                st.success(f"Done — {len(df):,} rows returned.")
            except Exception as e:
                st.error(f"Query failed: {e}")


def _render_export_row(df, key_prefix: str, project: str) -> None:
    st.subheader("Export")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download CSV",
            data=df_to_csv_bytes(df),
            file_name=f"{key_prefix}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        if st.button(
            "📊 Export to Google Sheets",
            use_container_width=True,
            key=f"{key_prefix}_sheets",
        ):
            with st.spinner("Creating Google Sheet…"):
                url = export_to_sheets(df, title=f"{key_prefix}")
            if url:
                st.markdown(f"[Open spreadsheet]({url})")
