"""The ad-hoc Revenue Impact overlay, via FOE's BayesianEngine.

Ad-hoc monetary lens on top of the locked mSPRT test: delegates the Beta
posterior CR sampling, mean-AOV uncertainty sampling, lift-plausibility weighting,
and monetary projection to the shared FOE BayesianEngine (foe.bayesian.operations)
rather than re-implementing it here. Never feeds back into alpha/beta/tau or
the LLR decision itself. Requires a real Control group, so it only applies
to Multi-sample tests -- the engine has no concept of a fixed baseline CR.
"""

import logging
from dataclasses import dataclass

import streamlit as st
from pydantic import ValidationError

from foe.bayesian import BayesianEngine, get_lift_prior
from foe.core.models import BusinessCaseInput, ExperimentInput
from utility.lift_prior_ui import PRIOR_WIDTHS, default_prior_note, normalize_width, width_label

from .constants import BUSINESS_PROJECTION_DAYS, TEST_TYPE_MULTI_SAMPLE, TEST_TYPE_ONE_SAMPLE

logger = logging.getLogger(__name__)


@dataclass
class RevenueSettings:
    """The Revenue Impact settings; enabled when an AOV is set on a multi-sample test."""
    aov_value: float
    aov_cv: float
    expected_lift_pct: float
    skepticism: str | None  # None: FOE's default lift prior
    enabled: bool


def get_deduped_variant_df(df, variant_name):
    """
    Returns variant_name's rows collapsed to one row per date (last write
    wins for duplicate dates). Shared by the LLR/decision-card path and the
    Revenue Impact batch precompute so "what counts as latest" has exactly
    one implementation.
    """
    variant_df = df[df["variant_name"] == variant_name].copy()
    return variant_df.groupby("measurement_date").last().reset_index()


@st.cache_data(ttl=60, show_spinner="Simulating revenue impact...")
def _compute_revenue_impact(
    batch_visitors, batch_conversions, batch_labels,
    aov_value, aov_cv, runtime_days,
    expected_lift_pct, skepticism,
):
    """
    Runs the FOE BayesianEngine Monte Carlo simulation once per unique
    combination of inputs (cached across Streamlit reruns triggered by
    unrelated widgets). Takes hashable primitives only -- the lift prior is
    rebuilt from its (expected_lift_pct, skepticism) inputs inside the cache
    boundary rather than passed in as an object, so caching doesn't depend on
    how the foe package's dataclass happens to hash. skepticism=None means FOE's
    default lift prior, N(0, 1) on the log lift (get_lift_prior(0, "wide")).
    """
    lift_prior = (
        None if skepticism is None
        else get_lift_prior(expected_lift_pct=expected_lift_pct, skepticism=skepticism)
    )
    engine = BayesianEngine(seed=42)

    # Validates the counts (raises ValidationError, handled by the caller);
    # run_monetary_projection itself does not check them.
    ExperimentInput(
        visitors=list(batch_visitors),
        conversions=list(batch_conversions),
        labels=list(batch_labels),
    )
    biz_case = BusinessCaseInput(
        aovs={label: aov_value for label in batch_labels},
        runtime_days=runtime_days,
        projection_period=BUSINESS_PROJECTION_DAYS,
    )
    monetary_results = engine.run_monetary_projection(
        visitors=list(batch_visitors),
        conversions=list(batch_conversions),
        biz_case=biz_case,
        variant_labels=list(batch_labels),
        lift_prior=lift_prior,
        aov_cv=aov_cv,
    )
    return {r["variant_label"]: r for r in monetary_results}


def render_revenue_settings(test_type) -> RevenueSettings:
    """The Revenue Impact settings expander (ad-hoc; does not affect the locked test)."""
    # --- BUSINESS IMPACT SETTINGS (ad-hoc, does not affect the locked test) ---
    with st.expander("💰 Revenue Impact Settings (optional)", expanded=False):
        st.caption(
            "Ad-hoc monetary overlay on top of the locked mSPRT test. Entering an AOV "
            "translates the current evidence into an estimated revenue impact — it never "
            "changes alpha/beta/tau or the LLR decision itself."
        )
        aov_value = st.number_input(
            "Average Order Value (€)",
            min_value=0.0, step=0.01,
            value=st.session_state.get("seq_aov", 0.0),
            key="seq_aov",
            help="Leave at 0 to hide the revenue impact section.",
        )
        aov_cv = st.slider(
            "AOV Variability",
            min_value=0.1, max_value=2.0, step=0.1,
            value=st.session_state.get("seq_aov_cv", 0.5),
            key="seq_aov_cv",
            help="How much individual order values vary (std / mean). It sets how uncertain "
                 "the average AOV is, which matters less the more conversions there are. It "
                 "doesn't change the value if you stop now, but higher values widen the range "
                 "of outcomes, so Expected Uplift and Expected Risk both grow.",
        )

        use_lift_prior = st.checkbox(
            "Set a custom lift prior?",
            value=st.session_state.get("seq_use_lift_prior", False),
            key="seq_use_lift_prior",
            help="Express a belief about the lift before seeing the data. "
                 + default_prior_note()
                 + " A narrow or medium prior centred on 0% guards against implausibly "
                 "large lifts on small samples.",
        )
        if use_lift_prior:
            lp_col1, lp_col2 = st.columns(2)
            expected_lift_pct = lp_col1.number_input(
                "Expected Lift (%)", min_value=-99.0, max_value=1000.0, step=0.1,
                value=st.session_state.get("seq_expected_lift_pct", 0.0),
                key="seq_expected_lift_pct",
            )
            # Settings saved under the old width names ("skeptical", ...) map onto
            # the current options; FOE accepts both, the dropdown only the new ones.
            st.session_state["seq_skepticism"] = normalize_width(
                st.session_state.get("seq_skepticism")
            )
            skepticism = lp_col2.selectbox(
                "Prior width", PRIOR_WIDTHS,
                format_func=width_label,
                key="seq_skepticism",
                help="The range of lifts the prior treats as plausible before seeing data, "
                     "shown for an expected lift of 0%. Only a prior centred on 0% is "
                     "skeptical: a narrow prior around a non-zero lift is a confident belief "
                     "in that direction.",
            )
        else:
            expected_lift_pct = 0.0
            skepticism = None  # FOE's default prior (wide, centred on 0%)

    revenue_enabled = aov_value > 0 and test_type == TEST_TYPE_MULTI_SAMPLE
    if aov_value > 0 and test_type == TEST_TYPE_ONE_SAMPLE:
        st.caption(
            "💡 Revenue Impact needs a real Control group with its own posterior, so it "
            "isn't available for One-sample tests (the baseline here is a fixed historical "
            "rate, not measured data)."
        )

    return RevenueSettings(aov_value, aov_cv, expected_lift_pct, skepticism, revenue_enabled)


def compute_revenue_by_label(df, variants_to_test, settings: RevenueSettings):
    """(results per variant label, reason they are unavailable or None) for every variant at once.

    Computed once for every variant together (not per-variant) because the
    engine's monetary projection and "probability of being best" are inherently
    multi-arm comparisons. revenue_unavailable_reason distinguishes *why* the
    per-variant fallback caption applies, so it never contradicts a real error
    shown above it.
    """
    aov_value, aov_cv = settings.aov_value, settings.aov_cv
    expected_lift_pct, skepticism = settings.expected_lift_pct, settings.skepticism
    revenue_by_label = {}
    revenue_unavailable_reason = None  # None | "no_traffic" | "misaligned_dates" | "error"

    ctrl_dedup = get_deduped_variant_df(df, "Control")

    if ctrl_dedup.empty:
        revenue_unavailable_reason = "no_traffic"
    else:
        latest_shared_date = ctrl_dedup["measurement_date"].max()
        ctrl_latest = ctrl_dedup[ctrl_dedup["measurement_date"] == latest_shared_date].iloc[-1]

        batch_labels = ["Control"] + variants_to_test
        batch_visitors = [int(ctrl_latest["visitors"])]
        batch_conversions = [int(ctrl_latest["conversions"])]

        if batch_visitors[0] <= 0:
            revenue_unavailable_reason = "no_traffic"
        else:
            for v in variants_to_test:
                v_dedup = get_deduped_variant_df(df, v)
                if v_dedup.empty:
                    revenue_unavailable_reason = "no_traffic"
                    break
                if v_dedup["measurement_date"].max() != latest_shared_date:
                    # Same guarantee the main per-variant loop gets from its
                    # pd.merge(..., on="measurement_date") below -- Control and
                    # every variant must share their latest date before their
                    # cumulative counts are combined into one revenue figure.
                    revenue_unavailable_reason = "misaligned_dates"
                    break
                v_latest = v_dedup.iloc[-1]
                vis = int(v_latest["visitors"])
                if vis <= 0:
                    revenue_unavailable_reason = "no_traffic"
                    break
                batch_visitors.append(vis)
                batch_conversions.append(int(v_latest["conversions"]))

    if revenue_unavailable_reason is None:
        try:
            overall_first = df["measurement_date"].min()
            overall_last = df["measurement_date"].max()
            runtime_days = max((overall_last - overall_first).days, 1)

            revenue_by_label = _compute_revenue_impact(
                tuple(batch_visitors), tuple(batch_conversions), tuple(batch_labels),
                aov_value, aov_cv, runtime_days,
                expected_lift_pct, skepticism,
            )
        except (ValidationError, ValueError) as e:
            st.warning(f"Could not compute revenue impact — the current data doesn't fit the model: {e}")
            revenue_unavailable_reason = "error"
        except Exception:
            logger.exception("Unexpected error computing revenue impact")
            st.warning(
                "Could not compute revenue impact due to an unexpected error. "
                "This has been logged for investigation."
            )
            revenue_unavailable_reason = "error"

    return revenue_by_label, revenue_unavailable_reason


def render_revenue_impact(revenue_enabled, revenue_result, revenue_unavailable_reason, est_days):
    """One variant's Revenue Impact block, or why it isn't shown."""
    if revenue_enabled and revenue_result is not None:
        st.divider()
        st.markdown("##### 💰 Revenue Impact")

        rev_col1, rev_col2, rev_col3 = st.columns(3)
        rev_col1.metric(
            f"Value if you stop now ({BUSINESS_PROJECTION_DAYS}d)",
            f"€{revenue_result['expected_total_contribution']:,.0f}",
        )
        rev_col2.metric("Expected Uplift", f"€{revenue_result['expected_uplift']:,.0f}")
        # expected_risk is always a non-negative magnitude (see
        # BayesianEngine.run_monetary_projection) -- displayed as a plain
        # positive figure, matching the "cost of waiting" caption below and
        # the engine's own conclusion text, both of which use the word
        # "risk"/"downside" to carry the negative connotation instead of a sign.
        rev_col3.metric("Expected Risk", f"€{revenue_result['expected_risk']:,.0f}")
        st.caption(revenue_result["conclusion"])

        if est_days is not None:
            # expected_uplift/risk scale linearly with the projection period, so
            # rescaling by est_days/BUSINESS_PROJECTION_DAYS recovers the same
            # per-day rate the engine used, without re-simulating.
            scale = est_days / BUSINESS_PROJECTION_DAYS
            waiting_gain = revenue_result["expected_uplift"] * scale
            waiting_risk = revenue_result["expected_risk"] * scale
            st.info(
                f"⏳ **Cost of waiting:** continuing for the estimated **{est_days:.1f} more "
                f"days** to reach a decision puts roughly **€{waiting_gain:,.0f} of upside** "
                f"and **€{waiting_risk:,.0f} of downside** on the table before you know the "
                f"outcome."
            )
    elif revenue_enabled:
        if revenue_unavailable_reason == "misaligned_dates":
            st.caption(
                "💡 Revenue Impact is paused: Control and this variant's latest "
                "entries are on different dates. Add matching data points for both "
                "to re-enable it."
            )
        elif revenue_unavailable_reason == "error":
            st.caption(
                "💡 Revenue Impact couldn't be computed this time — see the message "
                "above."
            )
        else:
            st.caption(
                "💡 Revenue Impact needs at least one visitor recorded for every "
                "variant (including Control) to compute a posterior."
            )
