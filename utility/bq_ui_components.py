"""
ui_components.py
Reusable Streamlit UI blocks shared across all export modes.
"""
from __future__ import annotations
from typing import Literal, Optional, cast
import base64
import json
import streamlit as st
from utility.bq_client import (
    is_authenticated, get_auth_url, exchange_code_for_credentials,
    get_redirect_uri, sign_out, list_projects, list_datasets, dry_run,
    get_monthly_usage, run_preview, run_query, run_combined_export,
    df_to_csv_bytes, export_to_sheets, autodetect_variants, autodetect_kpis,
    autodetect_event_names,
)
from utility.sql_builder import VariantPair, ExperimentConfig, SqlBuildError


# ---------------------------------------------------------------------------
# GCP credentials gate
# ---------------------------------------------------------------------------

def render_gcp_credentials_gate(page_path: str = "", extra_state: Optional[dict] = None) -> bool:
    """
    Renders the GCP OAuth client id/secret entry (skipped once already set)
    and the Google sign-in panel. Handles the OAuth callback itself, restoring
    the client id/secret from the encoded `state` param since session state
    does not survive the redirect on Streamlit Cloud.

    `page_path` identifies the calling page (e.g. "data_export", "automation")
    so the sign-in flow round-trips through that page's own redirect URI
    instead of a single shared one.

    `extra_state` is an optional dict of additional session_state keys/values
    to carry across that same redirect discontinuity — e.g. an admin-gated
    page passing {"admin_authenticated": True} so the fresh post-redirect
    session doesn't look logged out of the admin gate. Restored by
    exchange_code_for_credentials before this returns.

    Returns True once the session is fully authenticated and ready to proceed.
    Callers should `st.stop()` when this returns False.
    """
    params = st.query_params
    if "code" in params and not is_authenticated():
        try:
            state = params.get("state", "")
            if state:
                padding = 4 - len(state) % 4
                padded = state + ("=" * (padding % 4))
                state_data = json.loads(base64.urlsafe_b64decode(padded).decode())
                st.session_state.gcp_client_id     = state_data.get("client_id", "")
                st.session_state.gcp_client_secret = state_data.get("client_secret", "")
            exchange_code_for_credentials(params["code"], state)
            st.query_params.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Authentication failed: {e}")

    st.subheader("GCP credentials")

    if is_authenticated():
        st.success("✓ GCP credentials connected", icon="🔑")
    else:
        st.caption(
            "Enter your own GCP OAuth client credentials. "
            "Create one at [console.cloud.google.com](https://console.cloud.google.com) under "
            "APIs & Services → Credentials → OAuth 2.0 Client IDs. "
            f"Add `{get_redirect_uri(page_path)}` as an authorised redirect URI."
        )
        creds_set = bool(
            st.session_state.get("gcp_client_id") and st.session_state.get("gcp_client_secret")
        )
        with st.expander("🔑 Enter credentials", expanded=not creds_set):
            client_id = st.text_input(
                "Client ID",
                value=st.session_state.get("gcp_client_id", ""),
                placeholder="123456789-abc...apps.googleusercontent.com",
                key="gcp_client_id_input",
            )
            client_secret = st.text_input(
                "Client secret",
                value=st.session_state.get("gcp_client_secret", ""),
                type="password",
                key="gcp_client_secret_input",
            )
            if st.button("Save credentials", key="gcp_creds_save_btn"):
                if client_id and client_secret:
                    st.session_state.gcp_client_id     = client_id
                    st.session_state.gcp_client_secret = client_secret
                    st.session_state.pop("bq_token", None)
                    st.rerun()
                else:
                    st.warning("Both Client ID and Client secret are required.")

    if not st.session_state.get("gcp_client_id"):
        return False

    st.divider()
    return render_auth_panel(page_path, extra_state)


# ---------------------------------------------------------------------------
# Auth panel
# ---------------------------------------------------------------------------

def render_auth_panel(page_path: str = "", extra_state: Optional[dict] = None) -> bool:
    """
    Renders sign-in/sign-out. Returns True if authenticated.
    The OAuth callback itself is handled by render_gcp_credentials_gate()
    before this is called — this only renders the button/status.
    """
    client_id     = st.session_state.get("gcp_client_id", "")
    client_secret = st.session_state.get("gcp_client_secret", "")

    if is_authenticated():
        col1, col2 = st.columns([4, 1])
        with col1:
            st.success("✓ Connected to Google")
        with col2:
            if st.button("Sign out", use_container_width=True):
                sign_out()
                st.rerun()
        return True
    else:
        st.info(
            "Sign in with your Google account to access BigQuery. "
            "You'll be taken to Google in a new tab — after signing in, "
            "continue in that tab."
        )
        auth_url = get_auth_url(client_id, client_secret, page_path, extra_state)
        st.link_button(
            "🔐 Sign in with Google",
            auth_url,
            use_container_width=True,
            type="primary",
        )
        return False


# ---------------------------------------------------------------------------
# Connection selectors (project / dataset)
# ---------------------------------------------------------------------------

def render_connection_selectors() -> tuple[Optional[str], Optional[str]]:
    """Renders project + dataset dropdowns. Returns (project_id, dataset_id)."""
    st.subheader("BigQuery connection")

    # --- Project -------------------------------------------------------------
    if "projects_cache" not in st.session_state:
        with st.spinner("Loading projects…"):
            st.session_state["projects_cache"] = list_projects()

    # projects is {project_id: display_name}
    projects: dict[str, str] = st.session_state["projects_cache"]
    if not projects:
        st.warning("No projects found for this account.")
        return None, None

    project_ids = list(projects.keys())

    def _project_label(pid: str) -> str:
        name = projects.get(pid, "")
        return f"{name}  ({pid})" if name else pid

    prior_project = st.session_state.get("selected_project")
    project = st.selectbox(
        "Project",
        options=project_ids,
        index=project_ids.index(prior_project) if prior_project in project_ids else 0,
        format_func=_project_label,
        key="selected_project",
        help="GCP project that owns the BigQuery dataset.",
    )

    # --- Dataset -------------------------------------------------------------
    dataset_cache_key = f"datasets_{project}"
    if dataset_cache_key not in st.session_state:
        with st.spinner(f"Loading datasets for {project}…"):
            st.session_state[dataset_cache_key] = list_datasets(project)

    # datasets is {dataset_id: friendly_name}
    datasets: dict[str, str] = st.session_state[dataset_cache_key]
    if not datasets:
        st.warning(f"No datasets found in {project}.")
        return project, None

    dataset_ids = list(datasets.keys())

    def _dataset_label(did: str) -> str:
        name = datasets.get(did, "")
        return f"{name}  ({did})" if name else did

    dataset = st.selectbox(
        "Dataset",
        options=dataset_ids,
        format_func=_dataset_label,
        key="selected_dataset",
        help="BigQuery dataset containing the GA4 events_* tables.",
    )

    return project, dataset


# ---------------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------------

def render_date_range() -> tuple[str, str]:
    col1, col2 = st.columns(2)
    with col1:
        start = st.date_input("Start date", key="start_date")
    with col2:
        end = st.date_input("End date", key="end_date")
    return str(start), str(end)


# ---------------------------------------------------------------------------
# Variant inputs with auto-detect
# ---------------------------------------------------------------------------

def render_variant_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    key_prefix: str = "main",
    show_multi_experiment: bool = True,
) -> tuple[str, Literal["exact", "like"], str, list[ExperimentConfig]]:
    """
    Returns: (param_key, match_strategy, exp_prefix, experiments)
    exp_prefix is the ID of the first experiment (or empty for multi-experiment mode).
    """
    st.subheader("Experiment configuration")

    PARAM_KEY_OPTIONS = {
        "exp_variant_string": "Standard GA4 experiment integration (Optimizely, Convert.com, VWO, Wingify, AB Tasty)",
        "vwo_exp_variant_string": "VWO — GTM data-layer push variant",
        "varify_abTestShort": "Varify.io",
        "Other (custom)": None,
    }
    
    param_key_choice = st.selectbox(
        "Choose the test parameter key",
        list(PARAM_KEY_OPTIONS.keys()),
        help="The event_params key used to identify experiment variants.",
        key=f"{key_prefix}_param_key_choice",
    )
    
    if param_key_choice == "Other (custom)":
        param_key = st.text_input(
            "Custom variant parameter key",
            value="exp_variant_string",
            help="Enter the event_params key manually if it isn't in the list above.",
            key=f"{key_prefix}_param_key_custom",
        )
    else:
        param_key = param_key_choice

    match_strategy = cast(
        Literal["exact", "like"],
        st.radio(
            "Variant matching strategy",
            options=["exact", "like"],
            format_func=lambda x: "Exact match" if x == "exact" else "Prefix / LIKE match",
            horizontal=True,
            key=f"{key_prefix}_match_strategy",
            help=(
                "Exact match: variant strings must equal the entered value exactly. "
                "Prefix / LIKE match: matches any string starting with the experiment ID — "
                "recommended for Convert and most tag-based platforms."
            ),
        ),
    )

    multi_exp = False
    if show_multi_experiment:
        multi_exp = st.toggle(
            "Multi-experiment mode (queue multiple experiments in one run)",
            key=f"{key_prefix}_multi_exp",
        )

    n_experiments = 1
    if multi_exp:
        n_experiments = st.number_input(
            "Number of experiments",
            min_value=1,
            max_value=20,
            value=st.session_state.get(f"{key_prefix}_n_experiments", 1),
            step=1,
            key=f"{key_prefix}_n_experiments",
        )

    experiments: list[ExperimentConfig] = []
    first_exp_id = ""

    for exp_idx in range(int(n_experiments)):
        exp_label = f"Experiment {exp_idx + 1}" if n_experiments > 1 else "Experiment"
        with st.expander(exp_label, expanded=True):

            # --- Experiment ID (always first, always required for auto-detect) ---
            exp_id = st.text_input(
                "Experiment ID",
                placeholder="e.g. 1004194641",
                help=(
                    "The numerical experiment ID as assigned by your testing tool. "
                    "Used to filter auto-detect results to only this experiment's variant strings — "
                    "any variant string containing this ID will be returned, "
                    "regardless of tool-specific prefixes like 'CONV-' or 'EXP-'."
                ),
                key=f"{key_prefix}_exp_{exp_idx}_id",
            )
            if exp_idx == 0:
                first_exp_id = exp_id

            # Auto-detect button — gated on experiment ID being filled
            can_autodetect = bool(param_key) and bool(exp_id)
            if not can_autodetect:
                st.caption("ℹ️ Enter an experiment ID above to enable auto-detect.")

            autodetect_key = f"{key_prefix}_exp_{exp_idx}_detected"
            if st.button(
                "🔍 Auto-detect variant strings",
                disabled=not can_autodetect or not project or not dataset,
                key=f"{key_prefix}_exp_{exp_idx}_autodetect_btn",
            ):
                with st.spinner("Querying distinct variant strings…"):
                    found = autodetect_variants(
                        project, dataset, start_date, end_date,
                        param_key, exp_id,
                    )
                st.session_state[autodetect_key] = found

            detected = st.session_state.get(autodetect_key, [])
            if detected:
                st.caption(
                    f"{len(detected)} variant string(s) detected. "
                    "Assign a label to each one. Set unused variants to **Skip**."
                )
                _label_opts = ["A — Control", "B", "C", "D", "E", "F", "G", "H", "Skip"]

                variants = []
                seen_labels: set[str] = set()
                has_control = False

                for vi, variant_str in enumerate(detected):
                    default_idx = min(vi, len(_label_opts) - 2)
                    col_str, col_sel = st.columns([3, 1])
                    with col_str:
                        st.text(variant_str)
                    with col_sel:
                        # Scoped by exp_id + the variant string itself, not
                        # just position (vi) -- _label_opts never changes, so
                        # a position-scoped key has no "options changed under
                        # a stale key" fallback to even warn on: switching to
                        # a different experiment ID and re-detecting (e.g.
                        # via "Back to data fetch") silently keeps whatever
                        # label was assigned at that same position before,
                        # attached to whatever string now happens to sit
                        # there. If the two experiments' variant strings
                        # don't happen to sort in the same relative order,
                        # that silently swaps which string means Control (A)
                        # vs Variation (B) -- confirmed via a live Streamlit
                        # test, with labels_present still coming out exactly
                        # {"A", "B"} either way, so the existing "no A
                        # assigned" guard below never catches it. Scoping by
                        # exp_id + variant_str instead means a genuinely new
                        # experiment's detection always starts from fresh
                        # defaults, while re-detecting the SAME experiment
                        # (e.g. after widening the date range) still
                        # correctly remembers prior manual assignments for
                        # strings it already knows about.
                        assigned = st.selectbox(
                            "Label",
                            options=_label_opts,
                            index=default_idx,
                            key=f"{key_prefix}_exp_{exp_idx}_{exp_id}_assign_{variant_str}",
                            label_visibility="collapsed",
                        )

                    if assigned == "Skip":
                        continue

                    label = assigned[0]  # "A — Control" → "A", "B" → "B"
                    if label == "A":
                        has_control = True
                    if label in seen_labels:
                        st.warning(f"Label **{label}** is assigned more than once — each variant needs a unique label.")
                    seen_labels.add(label)
                    variants.append(VariantPair(label=label, string=variant_str))

                if not has_control and variants:
                    st.warning("No variant is assigned as **A (Control)**. Assign at least one variant to A.")

            else:
                # Manual entry — shown when auto-detect hasn't been run or returned nothing
                n_variants = st.number_input(
                    "Number of variants",
                    min_value=2,
                    max_value=26,
                    value=st.session_state.get(f"{key_prefix}_exp_{exp_idx}_n_variants", 2),
                    step=1,
                    key=f"{key_prefix}_exp_{exp_idx}_n_variants",
                )
                label_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                variants = []
                for vi in range(int(n_variants)):
                    v_str = st.text_input(
                        f"Variant {label_chars[vi]} string",
                        key=f"{key_prefix}_exp_{exp_idx}_variant_{vi}",
                    )
                    variants.append(VariantPair(label=label_chars[vi], string=v_str))

            experiments.append(ExperimentConfig(
                experiment_id=exp_id or f"exp_{exp_idx + 1}",
                prefix=exp_id,
                variants=variants,
            ))

    return param_key, match_strategy, first_exp_id, experiments


# ---------------------------------------------------------------------------
# KPI checkboxes
# ---------------------------------------------------------------------------

EVENT_KPI_MAP = {
    "purchase": ["kpi_transactions", "kpi_aov"],
    "add_to_cart": ["kpi_add_to_cart"],
    "add_payment_info": ["kpi_ideal"],
    "page_view": ["kpi_login", "kpi_create_account"],
}

KPI_LABELS = {
    "kpi_transactions": "Transactions",
    "kpi_aov": "Average order value",
    "kpi_add_to_cart": "Add to cart",
    "kpi_ideal": "iDEAL payment",
    "kpi_device_split": "Device split (mobile / desktop)",
    "kpi_login": "⚠️ Login page visits",
    "kpi_create_account": "⚠️ Account creation page visits",
}

COST_WARNING_KPIS = {"kpi_login", "kpi_create_account"}

ZERO_COST_KPIS = {
    "kpi_transactions", "kpi_aov", "kpi_add_to_cart",
    "kpi_ideal", "kpi_device_split"
}


def render_kpi_checkboxes(
    project: Optional[str],
    dataset: Optional[str],
    start_date: str,
    end_date: str,
    key_prefix: str = "kpi",
    show_device_split: bool = True,
) -> dict[str, bool]:
    st.subheader("KPIs")
    st.caption(
        "Checked KPIs are included in the query. "
        "⚠️ items add a page_view scan and meaningfully increase bytes processed."
    )

    # Auto-detect button
    autodetect_key = f"{key_prefix}_detected_events"
    if st.button(
        "🔍 Auto-detect available KPIs",
        disabled=not project or not dataset,
        key=f"{key_prefix}_autodetect_btn",
    ):
        if project and dataset:  # narrows Optional[str] → str for type checker
            with st.spinner("Scanning for available event types…"):
                found_events = autodetect_kpis(project, dataset, start_date, end_date)
                st.session_state[autodetect_key] = found_events

    detected_events = st.session_state.get(autodetect_key, [])
    if detected_events:
        st.success(f"Detected events: {', '.join(detected_events)}")

    def _is_available(kpi_key: str) -> bool:
        if not detected_events:
            return True  # no detection run yet → all enabled
        for event, kpis in EVENT_KPI_MAP.items():
            if kpi_key in kpis and event not in detected_events:
                return False
        return True

    kpis: dict[str, bool] = {}

    st.markdown("**Standard KPIs** (no extra scan cost)")
    for key in ZERO_COST_KPIS:
        if key == "kpi_device_split" and not show_device_split:
            continue
        available = _is_available(key)
        kpis[key] = st.checkbox(
            KPI_LABELS[key],
            value=True,
            disabled=not available,
            help="Not detected in this dataset." if not available else None,
            key=f"{key_prefix}_{key}",
        )

    st.markdown("**Extended KPIs** (adds page_view to scan — increases bytes processed)")
    for key in COST_WARNING_KPIS:
        available = _is_available(key)
        kpis[key] = st.checkbox(
            KPI_LABELS[key],
            value=False,
            disabled=not available,
            help="Not detected in this dataset." if not available else None,
            key=f"{key_prefix}_{key}",
        )

    return kpis


# ---------------------------------------------------------------------------
# User filter (page URL or event) — scopes the population
# ---------------------------------------------------------------------------

def render_user_filter(
    project: Optional[str],
    dataset: Optional[str],
    start_date: str,
    end_date: str,
    key_prefix: str,
) -> tuple[Optional[Literal["contains", "regex", "event"]], str]:
    """
    Renders the optional "scope to a subset of users" block, shared by every
    fetch flow that wants to restrict its population to users who did
    something specific during the date range — either visited a matching
    page (URL contains/regex against page_view's page_location) or fired a
    specific event at least once (exact event_name match). Event mode is
    more robust than a URL match whenever the URL itself can't differentiate
    page types (e.g. everything lives behind one route, or a page type is
    only knowable from an event a click handler fires).

    Returns (filter_type, filter_value) — filter_type is None when disabled
    or when enabled but left without a value (a warning is shown either way).
    """
    st.subheader("User filter")
    st.caption(
        "Optional. Scope the population to users who visited a matching page, "
        "or fired a specific event, at any point during the date range."
    )

    enabled = st.toggle("Enable user filter", value=False, key=f"{key_prefix}_filter_enabled")
    if not enabled:
        return None, ""

    filter_type = cast(
        Literal["contains", "regex", "event"],
        st.radio(
            "Filter by",
            options=["contains", "regex", "event"],
            format_func=lambda x: (
                "Page URL — contains" if x == "contains"
                else "Page URL — regex" if x == "regex"
                else "Event"
            ),
            horizontal=True,
            key=f"{key_prefix}_filter_type",
            help=(
                "Page URL: matches page_view's page_location — works well when the "
                "site's URL structure differentiates page types. Event: matches users "
                "who fired a specific event at least once — more robust when the URL "
                "can't tell page types apart."
            ),
        ),
    )

    if filter_type == "event":
        autodetect_key = f"{key_prefix}_filter_detected_events"
        if st.button(
            "🔍 Discover event names",
            disabled=not project or not dataset,
            key=f"{key_prefix}_filter_autodetect_btn",
        ):
            if project and dataset:  # narrows Optional[str] → str for type checker
                with st.spinner("Scanning for distinct event names…"):
                    st.session_state[autodetect_key] = autodetect_event_names(
                        project, dataset, start_date, end_date,
                    )

        detected = st.session_state.get(autodetect_key, [])
        if detected:
            filter_value = cast(str, st.selectbox(
                "Event name",
                options=detected,
                key=f"{key_prefix}_filter_event_select",
                help="Users who fired this event at least once during the date range are included.",
            ))
        else:
            st.caption("ℹ️ Click 'Discover event names' above, or type one in manually below.")
            filter_value = st.text_input(
                "Event name",
                placeholder="e.g. view_item, sign_up, video_start",
                key=f"{key_prefix}_filter_event_value",
                help="Must exactly match a GA4 event_name value. Case-sensitive.",
            )
    else:
        filter_value = st.text_input(
            "Filter value",
            placeholder=".html  |  /products/  |  \\.html$",
            key=f"{key_prefix}_filter_page_value",
            help=(
                "The string or pattern to match against page_location. "
                "Contains example: '/products/shoes/'. "
                "Regex example: '/(product|category)/'. Matching is case-sensitive."
            ),
        )

    if not filter_value.strip():
        st.warning("Enter a filter value (or event name) above, or disable the filter.")
        return None, ""

    return filter_type, filter_value.strip()


# ---------------------------------------------------------------------------
# Pre-execution gate + query runner
# ---------------------------------------------------------------------------

def render_execution_gate(
    project: str,
    sql: str,
    result_key: str = "query_result",
    allow_preview: bool = True,
    dataset: Optional[str] = None,
):
    """
    Always runs dry-run and shows bytes. When `dataset` is given, also shows
    this project's monthly usage against the 1 TB/month free tier — a single
    query's own scan can look negligible in isolation while still adding to a
    budget that's already mostly spent from earlier runs this month, which a
    per-query estimate alone won't surface.
    Offers optional preview (25 rows).
    Shows confirm button to run full query.
    """
    st.divider()
    st.subheader("Pre-execution check")

    with st.spinner("Estimating query cost…"):
        cost = dry_run(project, sql)

    if cost["error"]:
        st.error(f"Dry-run failed: {cost['error']}")
        return

    usage: Optional[dict] = None
    if dataset:
        with st.spinner("Fetching monthly usage…"):
            usage = get_monthly_usage(project, dataset)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "This query", cost["display"],
            help="Estimated bytes scanned by this query (BigQuery dry-run).",
        )
    with col2:
        if usage is not None:
            st.metric(
                "Used this month",
                usage["used_display"] if not usage["error"] else "Unavailable",
                help=(
                    "Bytes processed by all queries in this project since the 1st of "
                    "the month. Sourced from INFORMATION_SCHEMA.JOBS_BY_PROJECT. "
                    "Cached for 5 minutes."
                ),
            )
        else:
            st.metric("Free tier usage", f"{cost['free_tier_pct']}%", help="Based on 1 TB/month free tier")
    with col3:
        if usage is not None:
            st.metric(
                "Remaining free tier",
                usage["remaining_display"] if not usage["error"] else "Unavailable",
            )

    if usage is not None and not usage["error"]:
        used_pct = usage["used_pct"] / 100  # st.progress expects 0.0-1.0
        st.progress(
            min(used_pct, 1.0),
            text=f"{usage['used_display']} of 1 TB used this month ({usage['used_pct']}%)",
        )
        if usage["remaining_bytes"] > 0:
            query_pct_of_remaining = round((cost["bytes"] / usage["remaining_bytes"]) * 100, 3)
            st.caption(
                f"This query consumes **{query_pct_of_remaining}%** "
                f"of your remaining {usage['remaining_display']} budget."
            )
    elif usage is not None and usage.get("permission_denied"):
        st.caption(
            "ℹ️ Monthly usage unavailable — "
            "the authenticated account needs `bigquery.jobs.list` at project level."
        )
    elif usage is not None:
        st.caption(f"ℹ️ Monthly usage unavailable: {usage['error']}")

    if allow_preview:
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
                st.success(f"Done — {len(df):,} rows returned.")
            except Exception as e:
                st.error(f"Query failed: {e}")

    df = st.session_state.get(result_key)
    if df is not None:
        st.dataframe(df, use_container_width=True)
        render_export_options(df, result_key, project)


# ---------------------------------------------------------------------------
# Combined (shared-scan, two-output) execution gate
# ---------------------------------------------------------------------------

def render_combined_execution_gate(
    project: str,
    dataset: str,
    shared_scan_select: str,
    create_temp_sql: str,
    select_sqls: dict[str, str],
    result_key_prefix: str,
) -> None:
    """
    Pre-execution check + run for the two-output (binomial + continuous)
    shared-scan case — shared by the Data Export "Experiment data" mode and
    the Automation wizard's fetch step. Dry-runs the bare shared-scan probe
    for a real cost estimate (unlike a full script, which BQ can't dry-run
    at all), then runs the shared scan once via a BigQuery session and both
    outputs against it, storing each result under
    f"{result_key_prefix}_{label}_result".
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

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Shared scan (both outputs)",
            cost["display"],
            help="Estimated bytes scanned once and reused for both outputs — this is the whole query cost, not per-output.",
        )
    with col2:
        st.metric(
            "Used this month",
            usage["used_display"] if not usage["error"] else "Unavailable",
        )
    with col3:
        st.metric(
            "Remaining free tier",
            usage["remaining_display"] if not usage["error"] else "Unavailable",
        )

    if not usage["error"]:
        used_pct = usage["used_pct"] / 100
        st.progress(
            min(used_pct, 1.0),
            text=f"{usage['used_display']} of 1 TB used this month ({usage['used_pct']}%)",
        )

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
                st.session_state.pop(f"monthly_usage_{project}", None)
                st.success(", ".join(f"{label}: {len(df):,} rows" for label, df in results.items()))
            except Exception as e:
                st.error(f"Query failed: {e}")

    for label in select_sqls:
        df_result = st.session_state.get(f"{result_key_prefix}_{label}_result")
        if df_result is not None:
            st.subheader(label.capitalize())
            st.dataframe(df_result, use_container_width=True)
            render_export_options(df_result, f"{result_key_prefix}_{label}", project)


# ---------------------------------------------------------------------------
# Export options
# ---------------------------------------------------------------------------

def render_export_options(df, key_prefix: str, project: str):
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


# ---------------------------------------------------------------------------
# SQL viewer (collapsible)
# ---------------------------------------------------------------------------

def render_sql_build_error(error: SqlBuildError) -> None:
    """Shows why the export query couldn't be built from the current inputs."""
    st.error(
        "The query can't be built from these inputs:\n\n"
        + "\n".join(f"- {line}" for line in str(error).splitlines())
    )


def render_sql_viewer(sql: str, key: str = "sql_viewer"):
    with st.expander("View generated SQL", expanded=False):
        st.code(sql, language="sql")
        st.download_button(
            "Download SQL",
            data=sql.encode(),
            file_name="query.sql",
            mime="text/plain",
            key=f"{key}_download",
        )
