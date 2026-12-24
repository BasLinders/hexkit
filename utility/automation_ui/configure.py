"""Step 2 — Choose analysis method(s) and settings."""

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import streamlit as st

from foe.frequentist import risk as foe_risk
from utility.automation_engine import (
    VariantData,
    TAILS,
    central_percentile_label,
    run_frequentist_analysis,
    run_bayesian_analysis,
    run_continuous_analysis,
    run_pretest_analysis,
    run_pretest_analysis_seasonal,
    collapse_to_per_visitor,
)
from utility.sql_builder import CUSTOM_KPI_COLUMN

from .fetch import PRETEST_KPI_OPTIONS


# Step 2's own conversion-KPI picker (see _variant_from_row) — same first two
# options as the pre-test baseline's, plus a third for programs with no
# ecommerce KPIs at all (e.g. lead-gen), which count a user-typed custom GA4
# event instead (see Step 1's "Custom KPI event" input and
# BinomialParams.custom_kpi_event). "Other" only ever appears as selectable
# once that event was actually set and fetched — see CONVERSION_KPI_COLUMNS.
CONVERSION_KPI_OPTIONS = {**PRETEST_KPI_OPTIONS, "Other": "custom"}

# Which df_binomial column each CONVERSION_KPI_OPTIONS value's conversions
# live in.
CONVERSION_KPI_COLUMNS = {
    "purchase": "users_with_transaction",
    "add_to_cart": "add_to_cart",
    "custom": CUSTOM_KPI_COLUMN,
}


@dataclass
class _Methods:
    frequentist: bool
    bayesian: bool
    continuous: bool
    pretest: bool


@dataclass
class _Significance:
    confidence_level: float
    tail: str
    # Only set when the risk inputs are shown (Frequentist or Continuous).
    planned_power_pct: Optional[int] = None
    # Relative planned MDE as a fraction; None when not entered.
    planned_mde: Optional[float] = None
    sensitivity_mode: Optional[str] = None
    custom_prior: Optional[float] = None


@dataclass
class _ContinuousSettings:
    mode: str = "rpv"
    winsorize_method: Optional[str] = None
    winsorize_stdev: Optional[int] = None
    winsorize_percentile: Optional[int] = None


def _variant_from_row(row, label: str, conversion_column: str) -> VariantData:
    aov = row["average_order_value"]
    return VariantData(
        label=label,
        visitors=int(row["visitors"]),
        conversions=int(row[conversion_column]),
        aov=float(aov) if pd.notna(aov) else 0.0,
    )


def render_stage_configure():
    df_binomial = st.session_state.get("auto_df_binomial")
    df_continuous = st.session_state.get("auto_df_continuous")
    pretest_meta = st.session_state.get("auto_pretest_meta")
    if df_binomial is None and df_continuous is None:
        st.session_state["auto_stage"] = 1
        st.rerun()
        return

    # The raw continuous fetch is one row per (visitor, order) pair, not one
    # row per visitor -- see collapse_to_per_visitor's docstring. Computed
    # once here and reused everywhere in this function that needs a visitor
    # count or a per-visitor revenue figure (the preview table below,
    # total_visitors, daily_visitors_continuous), so none of them can drift
    # out of sync on what "visitor" means by re-deriving it locally.
    per_visitor_continuous = (
        collapse_to_per_visitor(df_continuous) if df_continuous is not None else None
    )

    st.subheader("Step 2 — Choose analysis method(s)")

    control = variation = None
    if df_binomial is not None:
        control, variation = _render_binomial_summary(df_binomial)

    if per_visitor_continuous is not None:
        st.markdown("**Continuous data — revenue per visitor**")
        cont_summary = (
            per_visitor_continuous
            .groupby("experience_variant_label")["purchase_revenue"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "revenue per visitor", "count": "visitors"})
        )
        st.dataframe(cont_summary, use_container_width=True)

    use = _render_method_picker(df_binomial, df_continuous, pretest_meta)
    if not (use.frequentist or use.bayesian or use.continuous or use.pretest):
        st.warning("Select at least one analysis method to continue.")
        return

    # Persisted at the Step 1 -> Step 2 transition, not re-derived from the
    # bare start_date/end_date session-state keys here — those can silently
    # reset (e.g. an OAuth token-refresh redirect mid-flow), which would
    # otherwise collapse runtime_days to 1 and inflate every "effect on
    # revenue" projection by a factor equal to the true test runtime.
    runtime_days = st.session_state.get("auto_runtime_days", 1)
    daily_visitors, daily_visitors_continuous = _daily_visitors(
        control, variation, per_visitor_continuous, runtime_days,
    )

    st.divider()
    significance = _render_significance_settings(use)

    if use.bayesian:
        with st.expander("Bayesian settings", expanded=True):
            n_samples = st.select_slider(
                "Monte Carlo samples",
                options=[10_000, 50_000, 100_000, 250_000],
                value=100_000,
                key="auto_n_samples",
            )
    else:
        n_samples = 100_000

    continuous = _render_continuous_settings() if use.continuous else _ContinuousSettings()
    trust_pct = _render_pretest_settings(pretest_meta) if use.pretest else 80

    # Planned power for the risk metrics: the pre-test power target when a
    # pre-test runs (same test plan, not asked twice), else the slider above.
    if use.frequentist or use.continuous:
        planned_power = (trust_pct if use.pretest else significance.planned_power_pct) / 100
        risk_prior = foe_risk.resolve_prior(significance.sensitivity_mode, significance.custom_prior)
    else:
        planned_power, risk_prior = 0.80, foe_risk.DEFAULT_PRIOR

    projection_days, aov_cv = _render_revenue_projection(
        use, runtime_days, daily_visitors, daily_visitors_continuous,
    )

    revenue_source = _render_revenue_source(use)

    st.divider()
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back to data fetch"):
            st.session_state["auto_stage"] = 1
            st.rerun()
    with col_next:
        if st.button("Run analysis →", type="primary"):
            results = _run_analyses(
                use, control, variation, df_continuous, pretest_meta,
                significance=significance,
                continuous=continuous,
                n_samples=n_samples,
                trust_pct=trust_pct,
                planned_power=planned_power,
                risk_prior=risk_prior,
                runtime_days=runtime_days,
                daily_visitors=daily_visitors,
                daily_visitors_continuous=daily_visitors_continuous,
                projection_days=projection_days,
                aov_cv=aov_cv,
            )
            st.session_state["auto_control"] = control
            st.session_state["auto_variation"] = variation
            st.session_state["auto_results"] = results
            st.session_state["auto_revenue_source"] = revenue_source

            # A previously-generated AI conclusion (Step 4) describes a
            # specific set of results -- nothing else invalidates it, so
            # without this it would silently survive a re-run with different
            # settings (confidence level, active methods, revenue source,
            # ...) and get re-attached to a new payload with different
            # numbers, with no indication the text no longer describes them.
            # Dropping it here forces Step 4 to start from "not generated
            # yet" after any change, rather than an explicit regenerate being
            # something the user has to remember to do on their own.
            st.session_state.pop("auto_ai_conclusion", None)
            st.session_state.pop("auto_ai_include", None)

            st.session_state["auto_stage"] = 3
            st.rerun()


def _daily_visitors(control, variation, per_visitor_continuous, runtime_days: int) -> tuple[float, float]:
    """Daily visitors for Frequentist/Bayesian, and for Continuous's own population."""
    if control is not None and variation is not None:
        total_visitors = control.visitors + variation.visitors
    else:
        # per_visitor_continuous is already collapsed to one row per exposed
        # visitor (see collapse_to_per_visitor) -- unlike df_continuous
        # itself, which is one row per (visitor, order) and would over-count
        # any repeat purchaser.
        total_visitors = len(per_visitor_continuous)
    daily_visitors = total_visitors / runtime_days

    # Continuous's own population can differ from Binomial's even for the
    # same experiment/date range: its shared-scan query INNER JOINs against
    # device_data (device_category IN desktop/mobile only), while Binomial's
    # fetch here doesn't split by device at all (kpi_device_split=False) and
    # so isn't restricted by device category. Reusing the Binomial-derived
    # daily_visitors above to scale Continuous's own rate/mean (measured on
    # its own, potentially smaller population) would systematically over- or
    # under-state its monetary projection — so Continuous gets its own,
    # computed from its own fetched rows regardless of whether Binomial was
    # also fetched. Uses per_visitor_continuous's row count, not
    # len(df_continuous), for the same reason as total_visitors above.
    daily_visitors_continuous = (
        len(per_visitor_continuous) / runtime_days if per_visitor_continuous is not None else daily_visitors
    )
    return daily_visitors, daily_visitors_continuous


def _render_revenue_projection(
    use: _Methods, runtime_days: int, daily_visitors: float, daily_visitors_continuous: float,
) -> tuple[int, float]:
    """Returns (projection_days, aov_cv)."""
    with st.expander("Revenue projection", expanded=True):
        rc1, rc2 = st.columns(2)
        with rc1:
            projection_days = st.number_input(
                "Projection period (days)", min_value=1, value=183, key="auto_projection_days",
            )
        with rc2:
            aov_cv = st.slider(
                "AOV variability (CV)", min_value=0.0, max_value=1.5,
                value=0.0, step=0.05, key="auto_aov_cv",
                help=(
                    "How much individual order values vary (std / mean). 0 treats AOV as a known "
                    "constant. Above 0, both methods treat each arm's average AOV as uncertain, "
                    "with SD = AOV x CV / sqrt(conversions): Frequentist widens its CI, Bayesian "
                    "widens the spread of uplift and risk. Neither changes the net estimate."
                ),
            )
        if use.continuous and daily_visitors_continuous != daily_visitors:
            st.caption(
                f"Test runtime: {runtime_days} day(s) · Daily visitors: {daily_visitors:,.0f} "
                f"(Frequentist/Bayesian) · {daily_visitors_continuous:,.0f} (Continuous — own population)"
            )
        else:
            st.caption(f"Test runtime: {runtime_days} day(s) · Daily visitors: {daily_visitors:,.0f}")
    return projection_days, aov_cv


def _run_analyses(
    use: _Methods,
    control: Optional[VariantData],
    variation: Optional[VariantData],
    df_continuous: Optional[pd.DataFrame],
    pretest_meta: Optional[dict],
    *,
    significance: _Significance,
    continuous: _ContinuousSettings,
    n_samples: int,
    trust_pct: int,
    planned_power: float,
    risk_prior: float,
    runtime_days: int,
    daily_visitors: float,
    daily_visitors_continuous: float,
    projection_days: int,
    aov_cv: float,
) -> dict:
    """Runs each selected method. Returns {method: result}."""
    results = {}
    if use.frequentist:
        results["frequentist"] = run_frequentist_analysis(
            control, variation,
            confidence_level=significance.confidence_level,
            tail=significance.tail,
            daily_visitors=daily_visitors,
            projection_days=int(projection_days),
            aov_cv=aov_cv,
            power=planned_power,
            prior=risk_prior,
            planned_mde=significance.planned_mde,
        )
    if use.bayesian:
        results["bayesian"] = run_bayesian_analysis(
            control, variation,
            runtime_days=runtime_days,
            projection_days=int(projection_days),
            n_samples=int(n_samples),
            aov_cv=aov_cv,
        )
    if use.continuous:
        results["continuous"] = run_continuous_analysis(
            df_continuous,
            control_label="A",
            variation_label="B",
            daily_visitors=daily_visitors_continuous,
            projection_days=int(projection_days),
            confidence_level=significance.confidence_level,
            mode=continuous.mode,
            winsorize_method=continuous.winsorize_method,
            winsorize_stdev=continuous.winsorize_stdev,
            winsorize_percentile=continuous.winsorize_percentile,
            power=planned_power,
            prior=risk_prior,
        )
    if use.pretest:
        results["pretest"] = _run_pretest(pretest_meta, significance, trust_pct)
    return results


def _render_binomial_summary(df_binomial: pd.DataFrame) -> tuple[VariantData, VariantData]:
    """The conversion-KPI picker and each arm's metrics. Returns (control, variation)."""
    # "Other" labeled with the actual event name once one was set in
    # Step 1, rather than a bare, unhelpful "Other".
    kpi_options = dict(CONVERSION_KPI_OPTIONS)
    custom_kpi_event_name = st.session_state.get("auto_custom_kpi_event", "")
    if custom_kpi_event_name:
        kpi_options[f"Other ({custom_kpi_event_name})"] = kpi_options.pop("Other")

    # Only offer KPIs this df_binomial actually has a column for — an
    # older cached fetch from before a given KPI was added here (or one
    # fetched without a custom KPI event set) won't have it, and reading
    # a missing column would crash rather than just narrowing the choice.
    kpi_labels = [
        label for label in kpi_options
        if CONVERSION_KPI_COLUMNS[kpi_options[label]] in df_binomial.columns
    ]
    if not kpi_labels:
        kpi_labels = ["Transactions (purchases)"]
    conversion_kpi_choice = st.selectbox(
        "Conversion KPI",
        options=kpi_labels,
        key="auto_conversion_kpi",
        help="Which event this experiment's Binomial/Frequentist/Bayesian "
             "analysis below should treat as a conversion. 'Other' only "
             "appears once a custom KPI event was set and fetched in Step 1 "
             "— for programs with no ecommerce KPIs at all, e.g. lead-gen.",
    )
    if len(kpi_labels) < len(kpi_options):
        st.caption("Only KPIs fetched in Step 1 are selectable here — re-fetch to add more.")
    conversion_column = CONVERSION_KPI_COLUMNS[kpi_options[conversion_kpi_choice]]

    control = _variant_from_row(
        df_binomial[df_binomial["experience_variant_label"] == "A"].iloc[0], "Control", conversion_column,
    )
    variation = _variant_from_row(
        df_binomial[df_binomial["experience_variant_label"] == "B"].iloc[0], "Variation", conversion_column,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Control — visitors", f"{control.visitors:,}")
        rate = control.conversions / control.visitors if control.visitors else 0.0
        st.metric("Control — conversions", f"{control.conversions:,}", help=f"Rate: {rate:.2%}")
        st.metric("Control — AOV", f"€{control.aov:,.2f}")
    with col2:
        st.metric("Variation — visitors", f"{variation.visitors:,}")
        rate = variation.conversions / variation.visitors if variation.visitors else 0.0
        st.metric("Variation — conversions", f"{variation.conversions:,}", help=f"Rate: {rate:.2%}")
        st.metric("Variation — AOV", f"€{variation.aov:,.2f}")
    return control, variation


def _render_method_picker(df_binomial, df_continuous, pretest_meta) -> _Methods:
    st.divider()
    st.markdown("**Analysis method(s)**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        use_frequentist = st.checkbox(
            "Frequentist Analysis", value=df_binomial is not None,
            disabled=df_binomial is None, key="auto_use_frequentist",
            help=None if df_binomial is not None else "Requires binomial data — fetch it in step 1.",
        )
    with c2:
        use_bayesian = st.checkbox(
            "Bayesian Analysis", value=df_binomial is not None,
            disabled=df_binomial is None, key="auto_use_bayesian",
            help=None if df_binomial is not None else "Requires binomial data — fetch it in step 1.",
        )
    with c3:
        use_continuous = st.checkbox(
            "Continuous Analysis", value=df_continuous is not None,
            disabled=df_continuous is None, key="auto_use_continuous",
            help=None if df_continuous is not None else "Requires continuous data — fetch it in step 1.",
        )
    with c4:
        use_pretest = st.checkbox(
            "Pre-Test Analysis", value=pretest_meta is not None,
            disabled=pretest_meta is None, key="auto_use_pretest",
            help=None if pretest_meta is not None else "Requires pre-test baseline data — fetch it in step 1.",
        )

    # Streamlit persists a checkbox's checked state across reruns even while
    # disabled=True, so a method checked before a re-fetch dropped its data
    # would otherwise stay "on" here despite being greyed out in the UI.
    return _Methods(
        frequentist=use_frequentist and df_binomial is not None,
        bayesian=use_bayesian and df_binomial is not None,
        continuous=use_continuous and df_continuous is not None,
        pretest=use_pretest and pretest_meta is not None,
    )


def _render_significance_settings(use: _Methods) -> _Significance:
    if not (use.frequentist or use.continuous or use.pretest):
        return _Significance(confidence_level=0.95, tail="Two-sided")

    with st.expander("Significance settings", expanded=True):
        fc1, fc2 = st.columns(2)
        with fc1:
            confidence_level = st.slider(
                "Confidence level", min_value=0.80, max_value=0.99,
                value=0.95, step=0.01, key="auto_confidence_level",
            )
        with fc2:
            tail = st.radio(
                "Tail", options=TAILS, index=0, horizontal=True, key="auto_tail",
            )
            if use.continuous:
                st.caption(
                    "Applies to Frequentist and Pre-test. Continuous always tests two-sided: "
                    "its test of means has no single direction; the direction comes from the means."
                )
        settings = _Significance(confidence_level=confidence_level, tail=tail)
        if use.frequentist or use.continuous:
            _render_risk_inputs(use, settings)
    return settings


def _render_risk_inputs(use: _Methods, settings: _Significance) -> None:
    """Planned power and prior for the False Positive / Negative Risk; fills them in on settings."""
    st.markdown("**False Positive / Negative Risk**")
    st.caption(
        "Turns the p-value into the chance a winner is a false positive (or a flat result "
        "missed a real effect), using the power the test was planned for and how often "
        "tests like this have a real effect. Both assume any real effect is the size the "
        "test was planned for; real effects are often smaller, which makes both risks higher."
    )
    rk1, rk2 = st.columns(2)
    with rk1:
        if use.pretest:
            st.caption("Planned power: uses the power target from the Pre-test settings below.")
        else:
            settings.planned_power_pct = st.slider(
                "Planned power (%)", min_value=50, max_value=99,
                value=80, step=1, key="auto_planned_power",
                help="The chance the test detects a real effect of the size it was planned for "
                     "(the minimum detectable effect). At 80%, a real effect of that size is "
                     "missed 1 in 5 times.",
            )
    with rk2:
        prior_labels = {
            mode: f"{mode.capitalize()} ({value:.0%})"
            for mode, value in foe_risk.PRIOR_PRESETS.items()
        }
        prior_labels["custom"] = "Historical win rate"
        settings.sensitivity_mode = st.selectbox(
            "Prior belief that the variation has a real effect",
            list(prior_labels),
            index=list(prior_labels).index(foe_risk.DEFAULT_SENSITIVITY_MODE),
            format_func=prior_labels.get,
            key="auto_sensitivity_mode",
            help="How often tests like this one have a real effect. Across the industry roughly "
                 "10-30% of tests have a real positive effect, so Skeptical (10%) is the default. "
                 "It is conservative for the False Positive Risk, but makes the False Negative "
                 "Discovery Rate look low: when few tests have a real effect, few can be missed. "
                 "Use your historical win rate if you track it.",
        )
        if settings.sensitivity_mode == "custom":
            settings.custom_prior = st.number_input(
                "In %, what share of your past tests produced a real winner?",
                min_value=1, max_value=99, step=1, value=20,
                key="auto_custom_prior_pct",
            ) / 100
    if use.frequentist:
        mde_pct = st.number_input(
            "Optional: planned relative MDE (%)",
            min_value=0.0, max_value=500.0, value=0.0, step=0.5,
            key="auto_planned_mde_pct",
            help="The relative lift the test was sized to detect, fixed before the test (e.g. 5 for "
                 "a 5% relative lift). Never the lift you observed. When set, the Frequentist risks "
                 "use the power the test actually reached at this MDE with the visitors collected, "
                 "instead of the planned power. Leave at 0 to skip.",
        )
        settings.planned_mde = mde_pct / 100 if mde_pct > 0 else None


def _render_continuous_settings() -> _ContinuousSettings:
    with st.expander("Continuous settings", expanded=True):
        settings = _ContinuousSettings(mode=st.radio(
            "Metric definition",
            options=["rpv", "rpt"],
            format_func=lambda m: (
                "Revenue per visitor (RPV)" if m == "rpv" else "Revenue per transaction (RPT)"
            ),
            horizontal=True,
            key="auto_continuous_mode",
            help=(
                "RPV: every exposed visitor counts, non-buyers as €0 — captures both "
                "conversion-rate and spend effects together. RPT: only buyers count "
                "(zero-revenue rows stripped before analysis) — isolates the order-value "
                "effect alone, testing revenue per order with a buyer's orders grouped, "
                "so repeat orders don't count as independent. Both use the same fetched "
                "data; only the calculation differs."
            ),
        ))
        winsorize = st.checkbox(
            "Winsorize outliers",
            value=False,
            key="auto_continuous_winsorize",
            help=(
                "Caps extreme revenue values (e.g. a handful of unusually large orders) "
                "at a bound derived from the non-zero values, instead of leaving the raw "
                "data unbounded. Non-buyers (€0) are never affected."
            ),
        )
        if not winsorize:
            return settings
        wc1, wc2 = st.columns(2)
        with wc1:
            settings.winsorize_method = st.selectbox(
                "Outlier detection method",
                ["Standard Deviation", "Percentile"],
                key="auto_continuous_winsorize_method",
            )
        with wc2:
            if settings.winsorize_method == "Standard Deviation":
                settings.winsorize_stdev = st.selectbox(
                    "Standard deviations from the mean",
                    [2, 3, 4, 5], index=1,
                    key="auto_continuous_winsorize_stdev",
                )
            else:
                settings.winsorize_percentile = st.selectbox(
                    "Share of values to keep", [90, 95, 99], index=1,
                    format_func=central_percentile_label,
                    key="auto_continuous_winsorize_percentile",
                    help=(
                        "Caps the values outside the central share, e.g. 'Keep "
                        "central 99%' caps at the 0.5th and 99.5th percentiles of "
                        "the non-zero rows."
                    ),
                )
    return settings


def _render_pretest_settings(pretest_meta: dict) -> int:
    """Returns the power / trustworthiness target in percent."""
    with st.expander("Pre-test settings", expanded=True):
        trust_pct = st.slider(
            "Power / trustworthiness target (%)", min_value=50, max_value=99,
            value=80, step=1, key="auto_pretest_trust",
        )
        if pretest_meta.get("seasonal"):
            st.caption(
                f"Baseline: {pretest_meta['kpi_label']} · {pretest_meta['weeks']} week(s) of "
                "daily history · seasonal (Prophet) forecast, not a flat weekly average."
            )
        else:
            weekly_visitors = pretest_meta["total_visitors"] / pretest_meta["weeks"]
            weekly_conversions = pretest_meta["total_conversions"] / pretest_meta["weeks"]
            st.caption(
                f"Baseline: {pretest_meta['kpi_label']} over {pretest_meta['weeks']} week(s) → "
                f"{weekly_visitors:,.0f} visitors/week, {weekly_conversions:,.1f} conversions/week."
            )
    return trust_pct


def _render_revenue_source(use: _Methods) -> str:
    """Which method's 'effect on revenue' feeds the shared field."""
    active_methods = [
        m for m, using in (
            ("Continuous", use.continuous),
            ("Frequentist", use.frequentist),
            ("Bayesian", use.bayesian),
        ) if using
    ]
    revenue_source = active_methods[0].lower() if active_methods else "frequentist"
    if len(active_methods) > 1:
        # Frequentist/Bayesian default to checked whenever Binomial data was
        # fetched (Streamlit's checkbox `value=` only applies once, on first
        # render — see the checkboxes above), so this radio's options can
        # silently change shape without the user touching either checkbox.
        # If the active set changed since the last run, drop the stale
        # session_state pick instead of carrying over a choice made for a
        # different combination of methods (e.g. "Bayesian" picked back when
        # Continuous wasn't active yet, silently kept once it is).
        if st.session_state.get("auto_revenue_source_methods") != active_methods:
            st.session_state.pop("auto_revenue_source_radio", None)
            st.session_state["auto_revenue_source_methods"] = active_methods

        choice = st.radio(
            "Use for the shared 'effect on revenue' field:",
            options=active_methods,
            horizontal=True,
            key="auto_revenue_source_radio",
        )
        revenue_source = choice.lower()

    st.info(f"💰 'Effect on revenue' will be sent from: **{revenue_source.capitalize()}**.")
    return revenue_source


def _run_pretest(pretest_meta: dict, significance: _Significance, trust_pct: int) -> dict:
    if pretest_meta.get("seasonal"):
        return run_pretest_analysis_seasonal(
            daily_df=pretest_meta["daily_df"],
            value_col=pretest_meta["value_col"],
            kpi_label=pretest_meta["kpi_label"],
            weeks_used=pretest_meta["weeks"],
            confidence_level=significance.confidence_level,
            tail=significance.tail,
            trust_pct=trust_pct,
        )
    return run_pretest_analysis(
        weekly_visitors=pretest_meta["total_visitors"] / pretest_meta["weeks"],
        weekly_conversions=pretest_meta["total_conversions"] / pretest_meta["weeks"],
        weeks_used=pretest_meta["weeks"],
        kpi_label=pretest_meta["kpi_label"],
        confidence_level=significance.confidence_level,
        tail=significance.tail,
        trust_pct=trust_pct,
    )
