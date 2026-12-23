"""Step 1 — Fetch data from BigQuery."""

from datetime import date, datetime, timedelta
from typing import Literal, Optional, cast

import streamlit as st

from utility.bq_ui_components import (
    render_gcp_credentials_gate,
    render_connection_selectors,
    render_date_range,
    render_variant_inputs,
    render_user_filter,
    render_execution_gate,
    render_combined_execution_gate,
    render_sql_viewer,
    render_sql_build_error,
)
from utility.sql_builder import (
    SqlBuildError,
    BaselineParams,
    BinomialParams,
    ContinuousParams,
    experiment_shared_scan_flags,
    build_baseline,
    build_shared_scan_select,
    build_binomial_from_shared_scan,
    build_continuous_from_shared_scan,
    build_experiment_single_output_sql,
    build_experiment_shared_scan_temp_table_sql,
    build_experiment_session_output_sql,
)


PRETEST_KPI_OPTIONS = {
    "Transactions (purchases)": "purchase",
    "Add to cart": "add_to_cart",
}


def _monday_on_or_before(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _pretest_baseline_range(experiment_start: date, weeks_before: int) -> tuple[date, date]:
    """
    Full Monday-Sunday weeks immediately preceding the week the experiment
    starts in. If `experiment_start` isn't itself a Monday, the partial
    week before it is excluded entirely, since only full weeks are wanted.
    """
    baseline_end = _monday_on_or_before(experiment_start) - timedelta(days=1)  # preceding Sunday
    baseline_start = baseline_end - timedelta(days=7 * weeks_before - 1)  # N full weeks, Monday-aligned
    return baseline_start, baseline_end


def render_stage_fetch():
    st.subheader("Step 1 — Fetch data from BigQuery")
    st.caption(
        "Same experiment data as Data Export's binomial/continuous modes, "
        "restricted to exactly one control (A) and one variation (B)."
    )

    # The OAuth redirect starts a fresh Streamlit session with a blank
    # session_state, which would otherwise look logged out of the admin gate
    # even though the user never left it. extra_state carries admin_authenticated
    # across that redirect — see render_gcp_credentials_gate.
    if not render_gcp_credentials_gate("automation", extra_state={"admin_authenticated": True}):
        return

    st.divider()
    project, dataset = render_connection_selectors()
    if not project or not dataset:
        return

    st.divider()
    st.subheader("Date range")
    start_date, end_date = render_date_range()

    want_pretest = _render_pretest_baseline(project, dataset, start_date)

    data_choice = _render_data_choice()
    if data_choice is None:
        return
    want_binomial, want_continuous, custom_kpi_event = data_choice

    st.divider()
    param_key, match_strategy, exp_prefix, experiments = render_variant_inputs(
        project, dataset, start_date, end_date,
        key_prefix="autofetch",
        show_multi_experiment=False,
    )

    labels_present = {
        v.label for v in experiments[0].variants if v.string and v.string.strip()
    }
    if labels_present != {"A", "B"}:
        st.warning(
            "Automation currently supports exactly one control (A) and one "
            "variation (B). Assign exactly those two labels above to continue."
        )
        return

    match_strategy = cast(Literal["exact", "like"], match_strategy)

    st.divider()
    filter_type, filter_value = render_user_filter(
        project, dataset, start_date, end_date, key_prefix="autofetch_exp",
    )

    binomial_params, continuous_params = _experiment_params(
        project, dataset, start_date, end_date, param_key, match_strategy, experiments,
        filter_type, filter_value,
        want_binomial=want_binomial,
        want_continuous=want_continuous,
        custom_kpi_event=custom_kpi_event,
    )

    if not _render_experiment_query(
        project, dataset, start_date, end_date, param_key, binomial_params, continuous_params,
    ):
        return

    # Gated on the current want_binomial/want_continuous checkbox state, not
    # just whether a result happens to be cached under these keys -- without
    # that gate, unchecking one after a previous combined fetch (e.g. after
    # seeing the continuous scan's cost estimate) would silently carry the
    # stale result forward into Step 2/3 with no warning, even mismatched
    # against a since-changed experiment ID, date range, or filter if the
    # user also changed those before re-fetching just the other one.
    df_binomial = st.session_state.get("auto_binomial_result") if want_binomial else None
    df_continuous = st.session_state.get("auto_continuous_result") if want_continuous else None
    if df_binomial is None and df_continuous is None:
        return

    if df_binomial is not None and not {"A", "B"}.issubset(set(df_binomial["experience_variant_label"])):
        st.error("Binomial result is missing rows for control (A) and/or variation (B).")
        return
    if df_continuous is not None and not {"A", "B"}.issubset(set(df_continuous["experience_variant_label"])):
        st.error("Continuous result is missing rows for control (A) and/or variation (B).")
        return

    st.divider()
    if st.button("Continue to choose analysis method(s) →", type="primary"):
        st.session_state["auto_df_binomial"] = df_binomial
        st.session_state["auto_df_continuous"] = df_continuous
        st.session_state["auto_exp_prefix"] = exp_prefix
        # Only meaningful alongside df_binomial (custom_kpi_event is
        # Binomial-only) — labels Step 2's "Other" KPI option with the actual
        # event name instead of just "Other".
        st.session_state["auto_custom_kpi_event"] = custom_kpi_event if want_binomial else ""
        st.session_state["auto_runtime_days"] = _runtime_days(start_date, end_date)

        if not _store_pretest_meta(want_pretest):
            return

        st.session_state["auto_stage"] = 2
        st.rerun()


def _experiment_params(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    match_strategy: Literal["exact", "like"],
    experiments: list,
    filter_type,
    filter_value: str,
    *,
    want_binomial: bool,
    want_continuous: bool,
    custom_kpi_event: str,
) -> tuple[Optional[BinomialParams], Optional[ContinuousParams]]:
    """The experiment query's params for each data set wanted (None otherwise)."""
    binomial_params: Optional[BinomialParams] = None
    if want_binomial:
        binomial_params = BinomialParams(
            project=project,
            dataset=dataset,
            start_date=start_date,
            end_date=end_date,
            param_key=param_key,
            match_strategy=match_strategy,
            experiments=experiments,
            post_exposure_filter=True,
            kpi_transactions=True,
            kpi_aov=True,
            # Fetched unconditionally (not gated on a Step 1 choice) so
            # Step 2's conversion-KPI picker can offer it without a second
            # round-trip to BigQuery — it's the same underlying events scan,
            # just one more CASE-WHEN column on it.
            kpi_add_to_cart=True,
            kpi_ideal=False,
            kpi_device_split=False,
            kpi_login=False,
            kpi_create_account=False,
            custom_kpi_event=custom_kpi_event or None,
            filter_type=filter_type,
            filter_value=filter_value,
        )

    continuous_params: Optional[ContinuousParams] = None
    if want_continuous:
        continuous_params = ContinuousParams(
            project=project,
            dataset=dataset,
            start_date=start_date,
            end_date=end_date,
            param_key=param_key,
            match_strategy=match_strategy,
            experiments=experiments,
            device_filter="all",
            query_mode="all_users",  # RPV — non-buyers included, matches run_continuous_analysis's per-visitor assumption
            post_exposure_filter=True,
            filter_type=filter_type,
            filter_value=filter_value,
        )
    return binomial_params, continuous_params


def _render_pretest_baseline(project: str, dataset: str, start_date: str) -> bool:
    """The optional pre-test baseline section. Returns whether it's wanted."""
    st.divider()
    st.subheader("Pre-test baseline (optional)")
    st.caption(
        "Feeds the Pre-Test Analysis method in the next step — projects the "
        "MDE this experiment's traffic could detect, using site traffic from "
        "before the experiment started as the baseline."
    )
    want_pretest = st.checkbox(
        "Fetch pre-test baseline data",
        value=False,
        key="autofetch_want_pretest",
    )
    if not want_pretest:
        return want_pretest

    pc1, pc2 = st.columns(2)
    with pc1:
        weeks_before = st.number_input(
            "Full weeks (Mon-Sun) of baseline data before the experiment start date",
            min_value=1, max_value=52, value=4, step=1,
            key="autofetch_pretest_weeks",
        )
    with pc2:
        kpi_choice = st.selectbox(
            "Conversion KPI to use as baseline",
            options=list(PRETEST_KPI_OPTIONS.keys()),
            key="autofetch_pretest_kpi",
        )
    use_seasonal_pretest = st.checkbox(
        "Use seasonal forecast (Prophet) instead of a flat weekly average",
        value=False,
        key="autofetch_pretest_seasonal",
        help=(
            "Fits a Prophet model to daily baseline traffic/conversions and "
            "projects the next 6 weeks with weekly/yearly seasonality, instead "
            "of assuming flat traffic — useful around holidays or promo periods "
            "that would otherwise be averaged away. Needs at least 14 days of "
            "daily baseline history (hard minimum), but yearly seasonality is "
            "only meaningfully estimated with several months of history — with "
            "just a few weeks, later forecast weeks can flatten out unreliably. "
            "Prefer 8+ weeks above when this is on."
        ),
    )

    try:
        experiment_start = datetime.strptime(start_date, "%Y-%m-%d").date()
    except ValueError:
        experiment_start = None

    if experiment_start is None:
        st.warning("Set a valid experiment start date above first.")
        return want_pretest

    baseline_start, baseline_end = _pretest_baseline_range(experiment_start, int(weeks_before))
    st.caption(
        f"Baseline period: **{baseline_start}** to **{baseline_end}** "
        f"({int(weeks_before)} full week(s), Monday-Sunday)."
    )
    baseline_days = (baseline_end - baseline_start).days + 1
    if use_seasonal_pretest and baseline_days < 14:
        st.warning(
            "Seasonal forecasting needs at least 14 days of daily baseline "
            "history — pick 2 or more weeks above, or turn it off."
        )
    elif use_seasonal_pretest and baseline_days < 56:
        st.caption(
            "ℹ️ With under ~8 weeks of history, Prophet's yearly-seasonality "
            "component is poorly estimated and later forecast weeks can "
            "flatten out unrealistically — treat this as directional, or "
            "pick more weeks above for a more reliable projection."
        )

    filter_type, filter_value = render_user_filter(
        project, dataset, str(baseline_start), str(baseline_end),
        key_prefix="autofetch_pretest",
    )

    baseline_params = BaselineParams(
        project=project,
        dataset=dataset,
        start_date=str(baseline_start),
        end_date=str(baseline_end),
        output_type="binomial",
        output_shape="daily" if use_seasonal_pretest else "aggregate",
        kpi_add_to_cart=(PRETEST_KPI_OPTIONS[kpi_choice] == "add_to_cart"),
        filter_type=filter_type,
        filter_value=filter_value,
    )
    try:
        baseline_sql = build_baseline(baseline_params)
    except SqlBuildError as e:
        render_sql_build_error(e)
    else:
        render_sql_viewer(baseline_sql, key="auto_pretest_sql")
        pretest_result_key = "auto_pretest_daily_result" if use_seasonal_pretest else "auto_pretest_result"
        render_execution_gate(
            project, baseline_sql, result_key=pretest_result_key, allow_preview=True,
            dataset=dataset,
        )
    return want_pretest


def _render_data_choice() -> Optional[tuple[bool, bool, str]]:
    """Which data sets to fetch, and the optional custom KPI event.

    Returns (want_binomial, want_continuous, custom_kpi_event), or None when
    neither data set is selected.
    """
    st.divider()
    st.subheader("Data to fetch")
    col1, col2 = st.columns(2)
    with col1:
        want_binomial = st.checkbox(
            "Binomial (conversion rate / AOV)",
            value=True,
            key="autofetch_want_binomial",
            help="Enables Frequentist and Bayesian analysis in the next step.",
        )
    with col2:
        want_continuous = st.checkbox(
            "Continuous (revenue per visitor)",
            value=False,
            key="autofetch_want_continuous",
            help="Enables Continuous Analysis in the next step.",
        )
    if not want_binomial and not want_continuous:
        st.warning("Select at least one data set — Binomial, Continuous, or both.")
        return None
    if want_binomial and want_continuous:
        st.info(
            "Both selected — events_* is scanned once and shared between them, "
            "instead of scanning it twice.",
            icon="💡",
        )

    custom_kpi_event = ""
    if want_binomial:
        custom_kpi_event = st.text_input(
            "Custom KPI event (optional)",
            key="autofetch_custom_kpi_event",
            placeholder="e.g. generate_lead, form_submit",
            help="For programs with no ecommerce KPIs at all (e.g. lead-gen) — "
                 "counts users who fired this exact GA4 event name as conversions. "
                 "Fetched alongside Transactions/Add to cart at no extra scan cost, "
                 "and selectable as 'Other' in Step 2.",
        ).strip()
    return want_binomial, want_continuous, custom_kpi_event


def _render_experiment_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    binomial_params: Optional[BinomialParams],
    continuous_params: Optional[ContinuousParams],
) -> bool:
    """The experiment query's SQL and run controls. Returns False when the
    SQL can't be built from these inputs (the reason is shown)."""
    need_page_location, need_payment_type = experiment_shared_scan_flags(binomial_params, continuous_params)
    try:
        shared_scan_select = build_shared_scan_select(
            project, dataset, start_date, end_date, param_key,
            need_page_location, need_payment_type,
        )
        binomial_chain = build_binomial_from_shared_scan(binomial_params) if binomial_params else None
        continuous_chain = build_continuous_from_shared_scan(continuous_params) if continuous_params else None
    except SqlBuildError as e:
        render_sql_build_error(e)
        return False

    if binomial_chain and continuous_chain:
        create_temp_sql = build_experiment_shared_scan_temp_table_sql(shared_scan_select)
        binomial_sql   = build_experiment_session_output_sql(binomial_chain)
        continuous_sql = build_experiment_session_output_sql(continuous_chain)

        render_sql_viewer(
            f"{create_temp_sql}\n{binomial_sql}\n{continuous_sql}",
            key="auto_sql",
        )
        render_combined_execution_gate(
            project, dataset, shared_scan_select, create_temp_sql,
            {"binomial": binomial_sql, "continuous": continuous_sql},
            result_key_prefix="auto",
        )
    else:
        label = "binomial" if binomial_chain else "continuous"
        chain = binomial_chain or continuous_chain
        sql = build_experiment_single_output_sql(shared_scan_select, chain)
        render_sql_viewer(sql, key="auto_sql")
        render_execution_gate(
            project, sql, result_key=f"auto_{label}_result", allow_preview=True, dataset=dataset,
        )
    return True


def _runtime_days(start_date: str, end_date: str) -> int:
    # Computed from the local start_date/end_date (reliable right here,
    # right after render_date_range) and stashed under an auto_-prefixed
    # key rather than re-derived later from the bare start_date/end_date
    # session-state keys — those are plain st.date_input widget state,
    # not carried across an OAuth token-refresh redirect the way
    # admin_authenticated is (see render_gcp_credentials_gate's
    # extra_state above), so re-reading them live in Step 2 could
    # silently reset runtime_days to 1 (today - today) mid-flow and
    # inflate every "effect on revenue" projection by the true runtime.
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()
        return max((end - start).days + 1, 1)
    except ValueError:
        return 1


def _store_pretest_meta(want_pretest: bool) -> bool:
    """Stores auto_df_pretest and auto_pretest_meta for Step 2.

    Returns False when the seasonal forecast is on but its daily baseline
    hasn't been fetched yet (a warning says so).
    """
    # Gated on the current want_pretest checkbox state, same reason as the
    # want_binomial/want_continuous gate in render_stage_fetch: without it,
    # unchecking "Fetch pre-test baseline data" after a previous fetch (e.g.
    # going back and deciding not to use it this run) wouldn't actually drop
    # the stale result -- the elif below would still pick it up and build
    # auto_pretest_meta from it, silently keeping Pre-Test Analysis
    # available with baseline data from a possibly different
    # weeks/KPI/experiment configuration.
    df_pretest = st.session_state.get("auto_pretest_result") if want_pretest else None
    df_pretest_daily = st.session_state.get("auto_pretest_daily_result") if want_pretest else None
    st.session_state["auto_df_pretest"] = df_pretest
    use_seasonal = want_pretest and bool(st.session_state.get("autofetch_pretest_seasonal", False))
    kpi_choice = st.session_state.get("autofetch_pretest_kpi", "Transactions (purchases)")

    # Seasonal mode fetches a separate daily query (auto_pretest_daily_result)
    # from the flat aggregate one -- toggling seasonal on doesn't retroactively
    # fetch it. Without this check, falling through to the elif below would
    # silently build a "seasonal": False result from a stale aggregate fetch
    # (or an earlier experiment's), with no indication the toggle was ignored.
    if use_seasonal and (df_pretest_daily is None or df_pretest_daily.empty):
        st.warning(
            "Seasonal forecast is turned on, but the daily baseline query "
            "above hasn't been run yet — click '✅ Run full query' in the "
            "pre-test section above, or turn off seasonal forecasting, "
            "before continuing."
        )
        return False

    if use_seasonal and df_pretest_daily is not None and not df_pretest_daily.empty:
        weeks = int(st.session_state.get("autofetch_pretest_weeks", 1))
        value_col = (
            "add_to_cart_conversions"
            if PRETEST_KPI_OPTIONS[kpi_choice] == "add_to_cart"
            else "conversions"
        )
        st.session_state["auto_pretest_meta"] = {
            "seasonal": True,
            "weeks": weeks,
            "kpi_label": kpi_choice,
            "daily_df": df_pretest_daily,
            "value_col": value_col,
        }
    elif df_pretest is not None and not df_pretest.empty:
        weeks = int(st.session_state.get("autofetch_pretest_weeks", 1))
        row = df_pretest.iloc[0]
        conversions_col = (
            "total_add_to_cart_conversions"
            if PRETEST_KPI_OPTIONS[kpi_choice] == "add_to_cart"
            else "total_conversions"
        )
        st.session_state["auto_pretest_meta"] = {
            "seasonal": False,
            "weeks": weeks,
            "kpi_label": kpi_choice,
            "total_visitors": float(row["total_visitors"]),
            "total_conversions": float(row[conversions_col]),
        }
    else:
        st.session_state["auto_pretest_meta"] = None
    return True
