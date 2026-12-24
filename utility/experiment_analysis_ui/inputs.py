"""The input forms for both analysis methods."""

import string
from typing import Optional

import streamlit as st

from foe.bayesian import LiftPrior, get_lift_prior, prior_prob_positive_lift
from foe.frequentist import risk as foe_risk
from utility.lift_prior_ui import PRIOR_WIDTHS, default_prior_note, prior_range_pct, width_label

from .variance_reduction import render_variance_reduction_ui


def initialize_session_state():
    st.session_state.setdefault("num_variants", 2)
    num_variants = st.session_state.num_variants
    st.session_state.setdefault("visitor_counts", [0] * num_variants)
    st.session_state.setdefault("conversion_counts", [0] * num_variants)
    st.session_state.setdefault("aovs", [None] * num_variants)
    st.session_state.setdefault("aov_cv", 0.5)
    st.session_state.setdefault("confidence_level", 95)
    st.session_state.setdefault("desired_power", 80)
    st.session_state.setdefault("planned_mde_pct", 0.0)
    st.session_state.setdefault("test_duration", 7)
    st.session_state.setdefault("tail", "Greater")
    st.session_state.setdefault("probability_winner", 80.0)
    st.session_state.setdefault("runtime_days", 0)


def _sync_variant_lists(num_variants: int) -> None:
    """Grows or trims the per-variant input lists to num_variants."""
    for key, default_value in [("visitor_counts", 0), ("conversion_counts", 0), ("aovs", 0.0)]:
        if len(st.session_state[key]) != num_variants:
            current_len = len(st.session_state[key])
            if num_variants > current_len:
                st.session_state[key].extend([default_value] * (num_variants - current_len))
            else:
                st.session_state[key] = st.session_state[key][:num_variants]


def get_bayesian_inputs():
    st.session_state.num_variants = st.number_input(
        "How many variants did your experiment have (including control)?",
        min_value=2, max_value=10, step=1,
        value=st.session_state.num_variants,
        key="bayesian_num_variants"
    )

    num_variants = st.session_state.num_variants

    _sync_variant_lists(num_variants)

    alphabet = string.ascii_uppercase
    st.write("---")

    col1, col2 = st.columns(2)

    with col1:
        st.write("#### Visitors")
    with col2:
        st.write("#### Conversions")

    for i in range(num_variants):
        with col1:
            st.session_state.visitor_counts[i] = st.number_input(
                f"Visitors for variant {alphabet[i]}",
                min_value=0, step=1,
                value=st.session_state.visitor_counts[i],
                key=f"b_visitors_{i}",
                label_visibility="visible"
            )
        with col2:
            st.session_state.conversion_counts[i] = st.number_input(
                f"Conversions for variant {alphabet[i]}",
                min_value=0, step=1,
                value=st.session_state.conversion_counts[i],
                key=f"b_conversions_{i}",
                label_visibility="visible"
            )

    st.write("---")
    st.write("#### Average Order Value (€)")

    for i in range(num_variants):
        st.session_state.aovs[i] = st.number_input(
            f"Average Order Value for Variant {alphabet[i]}",
            min_value=0.0, step=0.01,
            value=st.session_state.aovs[i] if st.session_state.aovs[i] is not None else 0.0,
            key=f"b_aov_{i}"
        )

    st.session_state.aov_cv = st.slider(
        "AOV Variability",
        min_value=0.1, max_value=2.0, step=0.1,
        value=st.session_state.get("aov_cv", 0.5),
        help="How much individual order values vary (std / mean): lower = stable pricing, "
             "higher = wide price range. It sets how uncertain each variant's average AOV is, "
             "which matters less the more conversions a variant has. It doesn't change the "
             "Expected Total Contribution, but higher values widen the range of outcomes, so "
             "Expected Uplift and Expected Risk both grow."
    )

    st.write("---")
    st.write("### General Test Settings")

    st.session_state.probability_winner = st.number_input(
        "Minimum probability for a winner?",
        min_value=0.0, max_value=100.0, step=0.01,
        value=st.session_state.probability_winner,
        help="Enter the success rate that determines if your test has a winner."
    )

    st.session_state.runtime_days = st.number_input(
        "How many days did your test run?",
        min_value=0, step=1,
        value=st.session_state.runtime_days
    )

    lift_prior = _render_lift_prior()

    return (
        st.session_state.visitor_counts,
        st.session_state.conversion_counts,
        st.session_state.aovs,
        st.session_state.aov_cv,
        lift_prior,
        st.session_state.probability_winner,
        st.session_state.runtime_days
    )


def _render_lift_prior() -> Optional[LiftPrior]:
    """The optional custom lift prior. None means FOE's default prior."""
    use_priors = st.checkbox(
        "Set a custom lift prior?",
        help="Express a belief about the lift before seeing the data. "
             + default_prior_note()
             + " A narrow or medium prior centred on 0% guards against implausibly large "
             "lifts on small samples. Recommended for most experiments."
    )

    if use_priors:
        st.write("##### Prior Beliefs")
        col1, col2 = st.columns(2)
        with col1:
            expected_lift_pct = st.number_input(
                "Expected Lift (%)",
                min_value=-99.0, max_value=1000.0, step=0.1, value=0.0,
                help="Your best guess at the relative lift before seeing results. Use 0 if you have no directional expectation."
            )
        with col2:
            prior_width = st.selectbox(
                "Prior width",
                PRIOR_WIDTHS,
                index=0,
                format_func=width_label,
                help="The range of lifts the prior treats as plausible before seeing data. "
                     "The ranges shown are for an expected lift of 0%; the text below shows "
                     "the range for your expected lift. Only a prior centred on 0% is skeptical: "
                     "a narrow prior around a non-zero lift is a confident belief in that direction."
            )

        lift_prior: Optional[LiftPrior] = get_lift_prior(
            expected_lift_pct=expected_lift_pct, skepticism=prior_width
        )
        prior_only = prior_prob_positive_lift(lift_prior)

        low_pct, high_pct = prior_range_pct(lift_prior)
        strength_note = {
            "narrow": "Observed lifts outside this range are pulled back noticeably, especially on small samples.",
            "medium": "Only clearly extreme observed lifts are pulled back.",
        }[prior_width]
        if abs(prior_only - 0.5) < 0.005:
            direction_note = "It is neutral about direction: on its own, it gives a challenger a 50% chance to beat control."
        else:
            direction_note = (
                f"It leans {'positive' if prior_only > 0.5 else 'negative'}: on its own, it gives a challenger "
                f"a **{prior_only:.0%}** chance to beat control."
            )

        st.caption(
            f"A **{prior_width}** prior centred on **{expected_lift_pct:+.1f}%** treats lifts between roughly "
            f"**{low_pct:+.0f}%** and **{high_pct:+.0f}%** as plausible before seeing any data. "
            f"{strength_note} {direction_note}"
        )
        if abs(prior_only - 0.5) > 0.10:
            st.warning(
                f"This prior is directional: on its own it moves the chance to beat control to "
                f"{prior_only:.0%}, and it can push an inconclusive test past your winner threshold. "
                f"Only use a non-zero expected lift when it is backed by earlier experiments."
            )
    else:
        # FOE applies its default prior, N(0, 1) on the log lift (wide, 0%).
        lift_prior = None
        st.caption(default_prior_note())
    return lift_prior


def get_frequentist_inputs():
    st.session_state.num_variants = st.number_input(
        "How many variants did your experiment have (including control)?",
        min_value=2, max_value=10, step=1,
        value=st.session_state.num_variants,
        key="frequentist_num_variants"
    )

    st.write("---")
    num_variants = st.session_state.num_variants

    _sync_variant_lists(num_variants)

    alphabet = string.ascii_uppercase
    col1, col2 = st.columns(2)

    with col1:
        st.write("### Visitors")
    with col2:
        st.write("### Conversions")

    for i in range(st.session_state.num_variants):
        with col1:
            st.session_state.visitor_counts[i] = st.number_input(
                f"Visitors for variant {alphabet[i]}",
                min_value=0, step=1,
                value=st.session_state.visitor_counts[i],
                key=f"f_visitors_{i}"
            )
        with col2:
            st.session_state.conversion_counts[i] = st.number_input(
                f"Conversions for variant {alphabet[i]}",
                min_value=0, step=1,
                value=st.session_state.conversion_counts[i],
                key=f"f_conversions_{i}"
            )

    st.write("---")
    st.session_state.confidence_level = st.number_input(
        "In %, how confident do you want to be in the results?",
        min_value=1, max_value=99, step=1,
        value=st.session_state.get("confidence_level", 95),
        help="Set the confidence level for which you want to test (enter 90, 95, etc). "
             "Must be strictly between 0 and 100 -- at 100% the interval always spans "
             "the entire real line (unbounded in both directions), which is a degenerate, "
             "not a stricter, result."
    )
    st.session_state.desired_power = st.number_input(
        "What is the power level your test was planned for?",
        min_value=50, max_value=99, step=1,
        value=st.session_state.get("desired_power", 80),
        help="Power is the chance that your test detects a real effect of the size you planned for "
             "(the minimum detectable effect). At 80%, a real effect of that size is missed 1 in 5 times. "
             "Enter it in %, usually 80. Used for the False Positive / Negative Risk below."
    )
    st.session_state.planned_mde_pct = st.number_input(
        "Optional: in %, what relative minimum detectable effect (MDE) was the test planned for?",
        min_value=0.0, max_value=500.0, step=0.5,
        value=float(st.session_state.get("planned_mde_pct", 0.0)),
        help="The relative lift the test was sized to detect, fixed before the test (e.g. 5 for a 5% "
             "relative lift). Never the lift you observed. When set, the power the test actually "
             "reached at this MDE is computed from the visitors collected and the control rate, and "
             "used for the False Positive / Negative Risk instead of the power above. Leave at 0 to skip."
    )
    sensitivity_mode, custom_prior = _render_risk_prior()
    st.session_state.test_duration = st.number_input(
        "How many days has this test been running?",
        min_value=1,
        value=st.session_state.get("test_duration", 7),
        help="Enter the number of days the experiment has been running. Used to estimate potential time savings from variance adjustment, and to project daily traffic for the business case below."
    )

    _render_business_case_inputs(num_variants, alphabet)

    _render_overdispersion_intro()
    reduction_factor = render_variance_reduction_ui()

    return (
        st.session_state.visitor_counts,
        st.session_state.conversion_counts,
        st.session_state.confidence_level,
        reduction_factor,
        st.session_state.test_duration,
        sensitivity_mode,
        custom_prior,
        st.session_state.aovs,
        st.session_state.desired_power,
        st.session_state.planned_mde_pct / 100 if st.session_state.planned_mde_pct > 0 else None,
    )


def _render_risk_prior() -> tuple[str, Optional[float]]:
    """How the power and prior are used, and the prior picker.
    Returns (sensitivity_mode, custom_prior)."""
    with st.expander("How the power level and prior are used"):
        st.markdown(r"""
        Together with the confidence level, these two inputs drive the **False Positive / Negative Risk** in the results.
        A p-value tells you P(data | no effect), not P(no effect | data). These metrics flip that around using
        the power your test was planned for and your prior belief that the variant has a real effect.

        | | Significant result | Non-significant result |
        |---|---|---|
        | **Greater** | **FPR**: probability the apparent improvement is false | **FNDR**: probability a real improvement was missed |
        | **Less** | **FPR**: probability the apparent harm is false | **FNDR**: probability real harm was missed |
        | **Two-sided** | **FPR**: probability the detected difference (either direction) is false | **FNDR**: probability a real difference (either direction) was missed |

        The prior is how often tests like this one have a real effect:
        - **Skeptical** (10%, default): most experiments don't move the needle. Across the industry, roughly 10-30% of tests have a real positive effect.
          Conservative for the False Positive Risk, but it makes the False Negative Discovery Rate look low: when few tests have a real effect, few can be missed.
        - **Neutral** (50%): no expectation either way. Makes the False Positive Risk look better than it usually is.
        - **Optimistic** (90%): strong belief the variant has a real effect.
        - **Historical win rate**: the share of your own past tests that produced a real winner. The most honest choice if you track it.

        For significant results, a second metric shows the **False Positive Risk at the observed p-value**. The first metric treats every
        p-value below alpha the same; this one weighs how strong the evidence actually is, so p = 0.049 carries a much higher risk than p = 0.001.

        For a **Less** test, the prior is the share of tests that cause real harm, not real improvement.

        The False Negative Discovery Rate does not use the test's data at all: every non-significant result at the same
        settings gets the same number.

        Both risks assume any real effect is exactly the size the test was planned for (the MDE). Real effects are often
        smaller, which makes both risks higher than shown. The planned power you enter is taken at face value unless you
        also enter the planned MDE: then the power actually reached with the collected visitors is used instead.
        """)

    prior_labels = {
        mode: f"{mode.capitalize()} ({value:.0%})" for mode, value in foe_risk.PRIOR_PRESETS.items()
    }
    prior_labels["custom"] = "Historical win rate"
    sensitivity_mode = st.selectbox(
        "Prior belief that the variant has a real effect",
        list(prior_labels),
        index=list(prior_labels).index(foe_risk.DEFAULT_SENSITIVITY_MODE),
        format_func=lambda mode: prior_labels[mode],
        key="f_sensitivity_mode",
        help="How often tests like this one have a real effect. Skeptical (10%) is the safe default for the "
             "False Positive Risk, but it makes the False Negative Discovery Rate look low. "
             "Use your historical win rate if you know it."
    )
    custom_prior = None
    if sensitivity_mode == "custom":
        custom_prior = st.number_input(
            "In %, what share of your past tests produced a real winner?",
            min_value=1, max_value=99, step=1, value=20,
            key="f_custom_prior_pct",
        ) / 100
    return sensitivity_mode, custom_prior


def _render_business_case_inputs(num_variants: int, alphabet: str) -> None:
    """Per-variant AOVs and their variability, stored in session state."""
    st.write("---")
    st.write("### Business Case (Optional)")
    st.caption(
        "Leave every AOV at 0 to skip the monetary translation. Unlike the Bayesian business "
        "case, this is a deterministic scaling of each variant's own conversion rate and "
        "standard error -- no simulation, no probability of being best -- so the range never "
        "claims more than the confidence interval itself licenses. AOV is entered per variant "
        "because it may legitimately differ (e.g. a pricing or merchandising test); if your "
        "test doesn't change what a conversion is worth, just enter the same value everywhere."
    )
    for i in range(num_variants):
        st.session_state.aovs[i] = st.number_input(
            f"Average Order Value for Variant {alphabet[i]} (€)",
            min_value=0.0, step=0.01,
            value=st.session_state.aovs[i] if st.session_state.aovs[i] is not None else 0.0,
            key=f"f_aov_{i}",
        )
    st.session_state.aov_cv = st.slider(
        "AOV Variability (CV)",
        min_value=0.0, max_value=2.0, step=0.1,
        value=st.session_state.get("aov_cv", 0.5),
        help="AOV above is a point estimate, not a known constant -- it has its own sampling "
             "uncertainty. Set this to the coefficient of variation of order value (std / mean; "
             "0.5 is a common e-commerce assumption) so that uncertainty is propagated into the "
             "confidence range too, not just the conversion-rate uncertainty. Leave at 0 only if "
             "your AOVs are truly known, fixed constants (e.g. a deliberate price difference), "
             "not estimates from order data -- otherwise the range will look more confident than "
             "the data supports, especially when AOV differs by variant."
    )


def _render_overdispersion_intro() -> None:
    st.write("---")
    st.write("### Overdispersion Correction (Optional)")
    with st.expander("Why this matters & how it works", expanded=False):
        st.markdown(r"""
            ### Protecting Against Real-World Noise

            Standard A/B testing calculators assume your traffic behaves like independent, identical coin flips (a pure **binomial distribution**). In reality, conversion rates fluctuate due to macro trends, marketing blasts, and day-of-week seasonality.

            Because naive calculators ignore this environmental noise, their confidence intervals are artificially narrow, leading to rampant false positives. This tool uses historical aggregate data to measure your true baseline noise and corrects the math.

            **How it works**

            We compare the *observed* day-to-day residual variance of your historical conversion rate (after stripping out typical day-of-week seasonality) to what pure theoretical binomial sampling would predict. Because the day-of-week baselines are fit from the same data, a degrees-of-freedom correction is applied so short windows do not understate the noise.

            The dispersion ratio is:
            $$\varphi = \frac{\sigma^2_{\text{observed}}}{\sigma^2_{\text{binomial}}}$$

            - $\varphi \approx 1$ - **Ideal Conditions:** Your traffic is incredibly clean and behaves almost identically to textbook theory.
            - $\varphi > 1$ - **Overdispersion Detected:** Typical real-world behavior. Standard errors are *inflated* proportionally to protect your false positive rate and prevent you from calling a winner on pure noise.

            The standard error is scaled safely as:
            $$SE_{\text{adjusted}} = \sqrt{\frac{p(1-p)\,\varphi}{n}}$$

            **What to upload**

            A daily aggregate CSV with at least 14 rows (one per day) and three columns:
            date, visitors, conversions. Any analytics tool can produce this without a complex user-level join.
        """)


def validate_inputs(visitors, conversions, aovs=None) -> bool:
    visitors_list = visitors if isinstance(visitors, list) else [visitors]
    conversions_list = conversions if isinstance(conversions, list) else [conversions]

    aovs_list = []
    if aovs is not None:
        aovs_list = aovs if isinstance(aovs, list) else [aovs]

    for i in range(len(visitors_list)):
        v = visitors_list[i]
        c = conversions_list[i]
        variant_name = chr(65 + i)

        if not isinstance(v, int) or not isinstance(c, int):
            st.error(f"Error for Variant {variant_name}: Visitors and conversions must be whole numbers.")
            return False
        if v < 0 or c < 0:
            st.error(f"Error for Variant {variant_name}: Visitors and conversions cannot be negative.")
            return False
        if c > v:
            st.error(f"Error for Variant {variant_name}: The amount of conversions ({c}) cannot exceed the amount of visitors ({v}).")
            return False

        if aovs_list and i < len(aovs_list):
            a = aovs_list[i]
            if not isinstance(a, (int, float)) or a < 0:
                st.error(f"Error for Variant {variant_name}: AOV must be a non-negative number.")
                return False

    return True
