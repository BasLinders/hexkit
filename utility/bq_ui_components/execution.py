"""The pre-execution check, run and export of a BigQuery query.

One gate for a single query and one for the shared-scan combined export, used
by the Data Export page and the Automation wizard alike. Both show the same
cost and monthly-budget panel, clear the cached monthly usage after a run, and
offer the same export options.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from utility.bq_client import (
    df_to_csv_bytes,
    dry_run,
    export_to_sheets,
    get_monthly_usage,
    run_combined_export,
    run_preview,
    run_query,
)

USED_HELP = (
    "Bytes processed by all queries in this project since the 1st of the month. "
    "Sourced from INFORMATION_SCHEMA.JOBS_BY_PROJECT. Cached for 5 minutes."
)
REMAINING_HELP = "Remaining bytes in the 1 TB/month BigQuery free tier for this project."


def render_execution_gate(
    project: str,
    dataset: str,
    sql: str,
    result_key: str,
    allow_preview: bool = True,
    is_script: bool = False,
) -> None:
    """
    Pre-execution check and run for a single query, its result stored under
    st.session_state[result_key].

    Dry-runs the query for its scan size and shows it against this project's
    monthly usage of the 1 TB free tier: a query's own scan can look
    negligible while still adding to a budget that's mostly spent. A preview
    (25 rows) is offered when `allow_preview`; the full run is behind a
    confirm button.

    `is_script` marks SQL with DDL/DML statements (CREATE TABLE, INSERT), such
    as the sequential export: BigQuery can't dry-run or preview a script, so
    its cost isn't shown and there is no preview.
    """
    st.divider()
    st.subheader("Pre-execution check")

    if is_script:
        st.info(
            "Sequential queries contain DDL/DML statements (CREATE TABLE, INSERT). "
            "BigQuery does not support dry-run cost estimation for scripts — "
            "scan cost cannot be shown in advance.",
            icon="ℹ️",
        )
        query_bytes = None
    else:
        with st.spinner("Estimating scan cost…"):
            cost = dry_run(project, sql)
        if cost["error"]:
            st.error(f"Dry-run failed: {cost['error']}")
            return
        query_bytes = cost["bytes"]

    with st.spinner("Fetching monthly usage…"):
        usage = get_monthly_usage(project, dataset)

    _render_usage_metrics(
        usage, "This query", "N/A (script)" if is_script else cost["display"],
        "Estimated bytes scanned by this query (BigQuery dry-run).",
    )
    _render_budget(usage, query_bytes)

    if allow_preview and not is_script:
        if st.button("👁️ Preview (25 rows)", key=f"{result_key}_preview_btn"):
            with st.spinner("Running preview…"):
                try:
                    df = run_preview(project, sql, limit=25)
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Preview failed: {e}")

    st.markdown("---")
    if st.button("✅ Run full query", type="primary", key=f"{result_key}_run_btn"):
        with st.spinner("Running query… this may take a moment."):
            try:
                df = run_query(project, sql)
                st.session_state[result_key] = df
                _forget_monthly_usage(project)
                st.success(f"Done — {len(df):,} rows returned.")
            except Exception as e:
                st.error(f"Query failed: {e}")

    df = st.session_state.get(result_key)
    if df is not None:
        st.dataframe(df, use_container_width=True)
        render_export_options(df, result_key, project)


def render_combined_execution_gate(
    project: str,
    dataset: str,
    shared_scan_select: str,
    create_temp_sql: str,
    select_sqls: dict[str, str],
    result_key_prefix: str,
) -> None:
    """
    Pre-execution check + run for the shared-scan case (binomial + continuous,
    or several experiments): dry-runs the bare shared-scan probe for a real
    cost estimate (unlike a full script, which BQ can't dry-run at all), then
    runs the shared scan once via a BigQuery session and every output against
    it, storing each result under f"{result_key_prefix}_{label}_result".
    """
    st.divider()
    st.subheader("Pre-execution check")

    with st.spinner("Estimating scan cost…"):
        cost = dry_run(project, shared_scan_select)

    if cost["error"]:
        st.error(f"Dry-run failed: {cost['error']}")
        return

    with st.spinner("Fetching monthly usage…"):
        usage = get_monthly_usage(project, dataset)

    _render_usage_metrics(
        usage, "Shared scan (both outputs)", cost["display"],
        "Estimated bytes scanned once and reused for both outputs — this is the whole query cost, not per-output.",
    )
    _render_budget(usage, cost["bytes"])

    st.caption(
        "Preview isn't available for the combined output — cost is dominated by the "
        "shared scan above, not by row count."
    )

    st.markdown("---")
    if st.button("✅ Run full query", type="primary", key=f"{result_key_prefix}_combined_run"):
        with st.spinner("Running the shared scan, then both outputs…"):
            try:
                results = run_combined_export(project, create_temp_sql, select_sqls)
                for label, df in results.items():
                    st.session_state[f"{result_key_prefix}_{label}_result"] = df
                _forget_monthly_usage(project)
                st.success(", ".join(f"{label}: {len(df):,} rows" for label, df in results.items()))
            except Exception as e:
                st.error(f"Query failed: {e}")

    for label in select_sqls:
        df_result = st.session_state.get(f"{result_key_prefix}_{label}_result")
        if df_result is not None:
            st.subheader(label.capitalize())
            st.dataframe(df_result, use_container_width=True)
            render_export_options(df_result, f"{result_key_prefix}_{label}", project)


def _render_usage_metrics(usage: dict, query_label: str, query_display: str, query_help: str) -> None:
    """The query's scan next to this month's used and remaining free tier."""
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(query_label, query_display, help=query_help)
    with col2:
        st.metric(
            "Used this month",
            usage["used_display"] if not usage["error"] else "Unavailable",
            help=USED_HELP,
        )
    with col3:
        st.metric(
            "Remaining free tier",
            usage["remaining_display"] if not usage["error"] else "Unavailable",
            help=REMAINING_HELP,
        )


def _render_budget(usage: dict, query_bytes: Optional[int]) -> None:
    """This month's usage bar, the query's share of what remains, or why usage is unavailable."""
    if not usage["error"]:
        used_pct = usage["used_pct"] / 100  # st.progress expects 0.0-1.0
        st.progress(
            min(used_pct, 1.0),
            text=f"{usage['used_display']} of 1 TB used this month ({usage['used_pct']}%)",
        )
        if query_bytes is not None and usage["remaining_bytes"] > 0:
            query_pct_of_remaining = round((query_bytes / usage["remaining_bytes"]) * 100, 3)
            st.caption(
                f"This query consumes **{query_pct_of_remaining}%** "
                f"of your remaining {usage['remaining_display']} budget."
            )
    elif usage.get("permission_denied"):
        st.caption(
            "ℹ️ Monthly usage unavailable — "
            "the authenticated account needs `bigquery.jobs.list` at project level."
        )
    else:
        st.caption(f"ℹ️ Monthly usage unavailable: {usage['error']}")


def _forget_monthly_usage(project: str) -> None:
    """Drop the cached monthly usage, so the next check includes the query just run."""
    st.session_state.pop(f"monthly_usage_{project}", None)


def render_export_options(df, key_prefix: str, project: str) -> None:
    st.subheader("Export")
    col1, col2 = st.columns(2)
    with col1:
        csv = df_to_csv_bytes(df)
        st.download_button(
            "⬇️ Download CSV",
            data=csv,
            file_name=f"{key_prefix}_export.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        if st.button("📊 Export to Google Sheets", use_container_width=True, key=f"{key_prefix}_sheets_btn"):
            with st.spinner("Creating Google Sheet…"):
                url = export_to_sheets(df, title=f"{key_prefix} export")
            if url:
                st.markdown(f"[Open in Google Sheets]({url})")
