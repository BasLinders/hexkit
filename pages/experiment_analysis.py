"""
Experiment Analysis — Streamlit app (Bayesian + Frequentist A/B testing).
"""

import streamlit as st
import pandas as pd
import numpy as np
import string
import io
import altair as alt
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib import colormaps
from scipy.stats import norm
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

from foe.frequentist import FrequentistEngine, apply_sidak
from foe.frequentist import compute_non_inferiority
from foe.frequentist import risk as foe_risk
from foe.srm import SRMEngine
from foe.core.models import AlternativeHypothesis, BusinessCaseInput, ExperimentInput
from foe.bayesian import (
    BayesianEngine,
    LiftPrior,
    get_lift_prior,
    mc_margin,
    prior_prob_positive_lift,
)

from utility.lift_prior_ui import PRIOR_WIDTHS, default_prior_note, prior_range_pct, width_label

from utility.small_sample import BOSCHLOO_MAX_PER_ARM

_TAIL_TO_ALTERNATIVE = {
    "Greater": AlternativeHypothesis.GREATER,
    "Less": AlternativeHypothesis.LESS,
    "Two-sided": AlternativeHypothesis.TWO_SIDED,
}


st.set_page_config(
    page_title="Experiment Analysis",
    page_icon="🔢",
    layout="wide",
)


def initialize_session_state():
    st.session_state.setdefault("num_variants", 2)
    num_variants = st.session_state.num_variants
    st.session_state.setdefault("visitor_counts", [0] * num_variants)
    st.session_state.setdefault("conversion_counts", [0] * num_variants)
    st.session_state.setdefault("aovs", [None] * num_variants)
    st.session_state.setdefault("aov_cv", 0.5)
    st.session_state.setdefault("confidence_level", 95)
    st.session_state.setdefault("desired_power", 80)
    st.session_state.setdefault("test_duration", 7)
    st.session_state.setdefault("tail", "Greater")
    st.session_state.setdefault("probability_winner", 80.0)
    st.session_state.setdefault("runtime_days", 0)


# --- Information / documentation ---
def display_dynamic_documentation(analysis_method):
    st.subheader(f"Documentation: {analysis_method}")

    if analysis_method == "Frequentist Analysis":
        with st.expander("Frequentist Analysis: What it provides"):
            st.markdown("""
            This engine focuses on **Null Hypothesis Statistical Testing (NHST)** to determine if the observed difference between variants is statistically significant.

            * **Fixed-Horizon Testing:** Ideal for tests where you have a pre-determined sample size.
            * **Error Control:** Strictly controls for **Type I Errors** (False Positives) via $p$-values.
            * **Dual-Gate Evaluation:** First, it checks for a traditional superior win ($p < 0.05$). If that isn't met, it automatically pivots to a **Non-Inferiority Test**.
            * **Risk Mitigation:** Specifically designed for feature parity tests or migrations where the primary goal is "Do No Harm."
            * **Overdispersion Correction (Safety Net):** Uses historical daily aggregate data to detect environmental traffic noise, safely inflating confidence intervals to protect against false positives that standard A/B testing calculators miss.
            """)

        with st.expander("Frequentist: How it works"):
            st.markdown(r"""
            1.  **Metric Calculation:** Calculates the standard conversion rates and uses a $z$-test for proportions.
            2.  **Standard Error Calculation:** The engine uses an **unpooled standard error** $(SE_{unpooled})$ that incorporates the variance adjustment factor ($\varphi$):
                $$SE = \sqrt{\frac{p_c(1-p_c)\varphi}{n_c} + \frac{p_v(1-p_v)\varphi}{n_v}}$$
            3.  **Non-Inferiority Z-Score:** We calculate the $Z$-stat by adding the **Non-Inferiority Margin ($\Delta$)** back into the observed difference:
                $$Z_{NI} = \frac{(CR_v - CR_c) + \Delta}{SE_{unpooled}}$$
            4.  **Lower Bound Estimation:** The engine calculates the lower bound of the difference. If this bound stays above $-\Delta$, the variant is considered "safe."
            5.  **Overdispersion Correction:** Real-world web traffic is never as perfectly stable as a theoretical coin flip. If historical daily data is provided, the engine compares your actual day-to-day variance against the pure binomial minimum, after stripping day-of-week seasonality and correcting for the degrees of freedom consumed by that fit. The ratio $\varphi = \sigma^2_{observed} / \sigma^2_{binomial}$ is used to scale the standard error.
            """)

        with st.expander("Frequentist: Interpretation"):
            st.markdown(r"""
            * **p-value (Z-test):** If $p < 0.05$, we reject the null hypothesis. There is less than a 5% chance the observed lift is due to random noise.
            * **Confidence Intervals (CI):** The difference CI uses the family-wise (Šidák) level when 3+ variants are present, so it agrees with the significance verdict. If the CI for the *relative lift* does not cross $0\%$, the result is statistically significant.
            * **P-value (Non-Inferiority):** Tests the null hypothesis that the Variant is worse than the Control by more than the margin. If $p \le \alpha$, we reject the idea that the variant is a "loser" and label it non-inferior.
            * **Lower Bound of Difference:** Represents the "worst-case scenario" for the variant's performance. If the bound is $-0.5\%$ and your limit is $-1.0\%$, the test passes.
            * **Success Status:** A green success message indicates that while the variant might not be a "winner," it is statistically unlikely to cause a regression beyond your defined tolerance.
            """)

    else:  # Bayesian
        with st.expander("Bayesian Analysis: What it provides"):
            st.markdown("""
            This engine provides a **probabilistic** view of the experiment, moving away from "significant/not significant" to "how much better is it?"

            * **Risk-Aware Decisioning:** Quantifies the **Expected Monetary Risk**: the literal monetary amount you stand to lose if the variant is actually worse.
            * **Business Impact:** Translates the result into a **6-month revenue projection**, valuing each variant at its own AOV and treating that AOV as an uncertain average.
            * **Direct Probabilities:** Gives you a clear "Chance to Beat Control" percentage, plus a "Chance of Higher Revenue" once AOVs are entered.
            """)

        with st.expander("Bayesian: How it works"):
            st.markdown(r"""
            1.  **Prior & Posterior:** Each variant's conversion rate starts from a flat **Beta-Binomial conjugate prior** ($\alpha=1, \beta=1$) and is updated with the observed visitors and conversions.
            2.  **Lift prior:** A normal prior on the log relative lift of every challenger vs control reweights the simulations. By default it is *wide* and centred on 0% (95% of prior mass within roughly −86% to +610%): it favours neither variant and has practically no effect on realistic lifts. A custom prior is centred on your expected lift, with a *narrow* (roughly −18% to +22% at 0%) or *medium* (−39% to +63%) width. Only a prior centred on 0% is skeptical: a narrow prior around a non-zero expected lift is a confident belief in that direction.
            3.  **Monte Carlo Simulation:** 100,000 simulations for the winning probabilities, 20,000 for the uplift distribution and 50,000 for the business case. A warning appears when the lift prior makes the Monte Carlo error of the probabilities visible.
            4.  **Uplift Distribution:** The relative difference in conversion rate between each challenger and the control, across all simulations.
            5.  **Revenue Modeling:** In each simulation, the revenue difference between challenger and control (each variant's conversion rate times its own AOV) at the average daily visitors per variant, over a **183-day horizon**. Each variant's AOV is treated as an uncertain average that becomes more precise the more conversions it has. Using the same traffic for every variant means an uneven traffic split cannot decide the result.

            All calculations run in the First Order Engine (FOE) Bayesian engine.
            """)

        with st.expander("Bayesian: Interpretation"):
            st.markdown(r"""
            * **Chance to win:** The probability that a variant has the highest conversion rate of all variants (bar chart and Results Summary). The verdict compares it with your minimum probability for a winner: at or above it, the challenger is a winner; if the control reaches it, a loss is averted; otherwise the test is inconclusive.
            * **Chance to Beat Control:** The probability that a challenger's conversion rate is higher than the control's. With two variants, this equals the chance to win.
            * **Chance of Higher Revenue:** The probability that a challenger earns more than the control once each variant's AOV is included. It differs from the Chance to Beat Control whenever the AOVs differ.
            * **Expected Total Contribution:** The net expected monetary gain over 6 months. This accounts for both the upside and the downside risk.
            * **Uplift distribution:** One histogram per challenger, showing the relative conversion-rate uplift vs control across all simulations. Green bars are simulations where the challenger is better, red where the control is better, and the dashed line is the observed uplift. A narrower distribution means more certainty.
            """)


# -- Data input functions
def get_bayesian_inputs():
    st.session_state.num_variants = st.number_input(
        "How many variants did your experiment have (including control)?",
        min_value=2, max_value=10, step=1,
        value=st.session_state.num_variants,
        key="bayesian_num_variants"
    )

    num_variants = st.session_state.num_variants

    for key, default_value in [("visitor_counts", 0), ("conversion_counts", 0), ("aovs", 0.0)]:
        if len(st.session_state[key]) != num_variants:
            current_len = len(st.session_state[key])
            if num_variants > current_len:
                st.session_state[key].extend([default_value] * (num_variants - current_len))
            else:
                st.session_state[key] = st.session_state[key][:num_variants]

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

    return (
        st.session_state.visitor_counts,
        st.session_state.conversion_counts,
        st.session_state.aovs,
        st.session_state.aov_cv,
        lift_prior,
        st.session_state.probability_winner,
        st.session_state.runtime_days
    )


def get_frequentist_inputs():
    st.session_state.num_variants = st.number_input(
        "How many variants did your experiment have (including control)?",
        min_value=2, max_value=10, step=1,
        value=st.session_state.num_variants,
        key="frequentist_num_variants"
    )

    st.write("---")
    num_variants = st.session_state.num_variants

    for key, default_value in [("visitor_counts", 0), ("conversion_counts", 0), ("aovs", 0.0)]:
        if len(st.session_state[key]) != num_variants:
            current_len = len(st.session_state[key])
            if num_variants > current_len:
                st.session_state[key].extend([default_value] * (num_variants - current_len))
            else:
                st.session_state[key] = st.session_state[key][:num_variants]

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
        - **Neutral** (50%): no expectation either way. Makes the False Positive Risk look better than it usually is.
        - **Optimistic** (90%): strong belief the variant has a real effect.
        - **Historical win rate**: the share of your own past tests that produced a real winner. The most honest choice if you track it.

        For significant results, a second metric shows the **False Positive Risk at the observed p-value**. The first metric treats every
        p-value below alpha the same; this one weighs how strong the evidence actually is, so p = 0.049 carries a much higher risk than p = 0.001.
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
        help="How often tests like this one have a real effect. Skeptical (10%) is the safe default; "
             "use your historical win rate if you know it."
    )
    custom_prior = None
    if sensitivity_mode == "custom":
        custom_prior = st.number_input(
            "In %, what share of your past tests produced a real winner?",
            min_value=1, max_value=99, step=1, value=20,
            key="f_custom_prior_pct",
        ) / 100
    st.session_state.test_duration = st.number_input(
        "How many days has this test been running?",
        min_value=1,
        value=st.session_state.get("test_duration", 7),
        help="Enter the number of days the experiment has been running. Used to estimate potential time savings from variance adjustment, and to project daily traffic for the business case below."
    )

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
    )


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


# -- Bayesian helper functions --
#
# All Bayesian math (posteriors, lift-prior weighting, P(best), uplift
# distributions, monetary projection) lives in FOE's BayesianEngine. This
# page only builds the inputs and renders the outputs.

BAYES_SEED = 42
# Monte Carlo margin (95%, in percentage points) of a probability to be best
# above which the page warns. With equal weights and 100,000 simulations the
# margin is at most about 0.3 pp; past 1 pp the lift prior and the data
# disagree enough that the error shows in the output.
MC_MARGIN_WARN_PP = 1.0
# Below this share of effectively-used simulations the weights have collapsed
# onto a handful of draws. The standard error is then unreliable too: if those
# few draws agree it reads 0, so the page warns regardless of the margin.
MIN_ESS_FRACTION = 0.01


@dataclass(frozen=True)
class BayesianOutput:
    probabilities_to_be_best: List[float]  # index 0 = control
    # Monte Carlo SE of each challenger's prob_being_best (index 0 = variant B).
    prob_being_best_mc_se: List[float]
    uplift_distributions: List[np.ndarray]  # one per challenger
    effective_sample_size: float
    n_samples: int
    business_case: Optional[pd.DataFrame]


def run_bayesian_analysis(
    visitor_counts,
    conversion_counts,
    aovs,
    aov_cv: float,
    runtime_days: int,
    lift_prior: Optional[LiftPrior],
) -> BayesianOutput:
    """
    Runs the full Bayesian flow through FOE. lift_prior=None means FOE's
    default prior, DEFAULT_LIFT_PRIOR: N(0, 1) on the log lift, the same as
    get_lift_prior(0, "wide"). There is no way to run without a lift prior.
    """
    num_variants = len(visitor_counts)
    labels = list(string.ascii_uppercase[:num_variants])
    data = ExperimentInput(
        visitors=list(visitor_counts),
        conversions=list(conversion_counts),
        labels=labels,
    )
    engine = BayesianEngine(seed=BAYES_SEED)

    results = engine.run_probability_analysis(data, lift_prior=lift_prior)
    challenger_best = [r.prob_being_best for r in results]
    probabilities_to_be_best = [max(0.0, 1.0 - sum(challenger_best))] + challenger_best

    uplift_distributions = engine.simulate_uplift_distributions(data, lift_prior=lift_prior)

    business_case = None
    if runtime_days > 0 and all((a or 0) > 0 for a in aovs):
        monetary = engine.run_monetary_projection(
            visitors=list(visitor_counts),
            conversions=list(conversion_counts),
            biz_case=BusinessCaseInput(
                aovs={label: float(aovs[i]) for i, label in enumerate(labels)},
                runtime_days=runtime_days,
                projection_period=183,
            ),
            variant_labels=labels,
            lift_prior=lift_prior,
            aov_cv=aov_cv,
        )
        business_case = pd.DataFrame([
            {
                "Variant": r["variant_label"],
                "Chance to Beat Control": round(r["prob_beat_control"] * 100, 2),
                "Chance of Higher Revenue": round(r["prob_revenue_better"] * 100, 2),
                # Same 100k-draw estimate as the chart and results summary, so the
                # page shows one number (the projection's own draws differ by ~0.01).
                "Chance to be Best Overall": round(probabilities_to_be_best[r["variant_index"]] * 100, 2),
                "Expected Monetary Uplift": r["expected_uplift"],
                # FOE reports risk as a non-negative magnitude; this page shows it as a loss.
                "Expected Monetary Risk": -r["expected_risk"],
                "Expected Total Contribution": r["expected_total_contribution"],
            }
            for r in monetary
        ])

    # FOE types these as Optional, but run_probability_analysis always sets them.
    ess, n_samples = results[0].effective_sample_size, results[0].n_samples
    mc_se = [r.prob_being_best_mc_se for r in results]
    if ess is None or n_samples is None or any(se is None for se in mc_se):
        raise ValueError("FOE returned no simulation precision for the Bayesian analysis.")

    return BayesianOutput(
        probabilities_to_be_best=probabilities_to_be_best,
        prob_being_best_mc_se=mc_se,
        uplift_distributions=uplift_distributions,
        effective_sample_size=ess,
        n_samples=n_samples,
        business_case=business_case,
    )


def display_monte_carlo_precision(output: BayesianOutput):
    """
    Warns when the Monte Carlo error of a probability to be best is large
    enough to matter, using FOE's per-result standard error (prob_being_best_mc_se).

    The margin is that of the challenger with the least precise probability.
    With two variants the control's probability (1 - p) has the same margin;
    with more, FOE reports no standard error for the control's.
    """
    ess, n = output.effective_sample_size, output.n_samples
    margins = [mc_margin(se=se) * 100 for se in output.prob_being_best_mc_se]
    worst = int(np.argmax(margins))
    margin = margins[worst]
    if ess < MIN_ESS_FRACTION * n:
        st.warning(
            f"The lift prior and the data disagree strongly: only about {ess:,.0f} of "
            f"{n:,} simulations carry meaningful weight, too few to estimate the "
            f"probabilities or their precision reliably. Collect more data, or choose a "
            f"wider prior."
        )
    elif margin >= MC_MARGIN_WARN_PP:
        label = string.ascii_uppercase[worst + 1]
        st.warning(
            f"The lift prior and the data disagree: Variant {label}'s chance to be best "
            f"is only accurate to roughly ±{margin:.1f} percentage points (simulation "
            f"error). Treat results within that distance of your winner threshold as "
            f"undecided. Collect more data, or choose a wider prior."
        )


def plot_uplift_histograms(uplift_distributions, observed_uplifts):
    num_challengers = len(uplift_distributions)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    fig, axes = plt.subplots(
        nrows=num_challengers,
        ncols=1,
        figsize=(14, 8 * num_challengers),
        squeeze=False
    )
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        diffs_percentage = uplift_distributions[i] * 100
        observed_uplift = float(observed_uplifts[i] * 100)

        challenger_label = alphabet[i + 1]
        control_label = alphabet[0]

        def calculate_optimal_bins(data):
            n = len(data)
            iqr = np.percentile(data, 75) - np.percentile(data, 25)
            if iqr == 0:
                return int(1 + np.log2(n))
            bin_width_fd = 2 * iqr * (n ** (-1 / 3))
            if bin_width_fd == 0:
                return int(1 + np.log2(n))
            return min(int(np.ceil((np.max(data) - np.min(data)) / bin_width_fd)), 200)

        num_bins = calculate_optimal_bins(diffs_percentage)
        _, _, patches = ax.hist(diffs_percentage, bins=num_bins, edgecolor='black', alpha=0.6)

        for patch in patches:
            if patch.get_x() < 0:
                patch.set_facecolor('lightcoral')
            else:
                patch.set_facecolor('lightgreen')

        mean_diff = np.mean(diffs_percentage)
        std_diff = np.std(diffs_percentage)
        range_min, range_max = mean_diff - 3.5 * std_diff, mean_diff + 3.5 * std_diff
        ax.set_xlim(range_min, range_max)

        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.2f}%'))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        line_label = f'Observed Uplift ({challenger_label} vs {control_label}): {observed_uplift:.2f}%'
        line_observed_uplift = ax.axvline(x=observed_uplift, color='red', linestyle='--', linewidth=2, label=line_label)

        patch_a = mpatches.Patch(color='lightcoral', label=f'{control_label} is better')
        patch_b = mpatches.Patch(color='lightgreen', label=f'{challenger_label} is better')

        ax.set_title(f'Distribution of Simulated Uplift: Variant {challenger_label} vs. Variant {control_label}')
        ax.set_xlabel('Percentage Uplift in Conversion Rate (%)')
        ax.set_ylabel('Frequency')
        ax.legend(handles=[line_observed_uplift, patch_a, patch_b])
        ax.grid(True, linestyle='--', alpha=0.6)

    fig.tight_layout(pad=3.0, rect=(0, 0, 1, 1))
    st.pyplot(fig)
    plt.close(fig)


def plot_winner_probabilities_chart(probabilities_to_be_best):
    num_variants = len(probabilities_to_be_best)
    alphabet = string.ascii_uppercase
    variant_labels = [f"Variant {alphabet[i]}" for i in range(num_variants)]
    cmap = colormaps['viridis']
    colors = cmap(np.linspace(0, 1, num_variants))

    fig_height = 2 + num_variants * 0.8
    fig, ax = plt.subplots(figsize=(10, fig_height))

    ax.barh(variant_labels, probabilities_to_be_best, color=colors, edgecolor='black', alpha=0.8)
    ax.set_xlabel('Chance for Variants to be the Best')
    ax.set_title('Chance per Variant to generate the most Conversions')
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    def get_contrast_color(rgb):
        r, g, b = rgb[:3]
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return 'black' if luminance > 0.5 else 'white'

    for index, (value, color) in enumerate(zip(probabilities_to_be_best, colors)):
        text_color = get_contrast_color(color)
        if value > 0.9:
            ax.text(value - 0.02, index, f"{value:.2%}", ha='right', va='center',
                    color=text_color, fontweight='bold', fontsize=12)
        else:
            ax.text(value + 0.01, index, f"{value:.2%}",
                    ha='left', va='center', color='black', fontsize=11)

    st.pyplot(fig)
    plt.close(fig)


def display_results_per_variant(
    probabilities_to_be_best,
    observed_uplifts,
    probability_winner,
    aovs,
    runtime_days,
    df=None
):
    num_variants = len(probabilities_to_be_best)
    alphabet = string.ascii_uppercase

    st.write("### Results Summary")
    st.write("")

    for i in range(1, num_variants):
        challenger_index = i
        control_index = 0

        challenger_label = alphabet[challenger_index]
        probability_challenger_better = probabilities_to_be_best[challenger_index]
        probability_control_better = probabilities_to_be_best[control_index]
        observed_uplift_challenger = observed_uplifts[i - 1] * 100

        if round(probability_challenger_better * 100, 2) >= probability_winner:
            bayesian_result = "a <span style='color: green; font-weight: bold;'>winner</span>"
        elif round(probability_control_better * 100, 2) >= probability_winner:
            bayesian_result = "a <span style='color: red; font-weight: bold;'>loss averted</span>"
        else:
            bayesian_result = "<span style='color: black; font-weight: bold;'>inconclusive</span>. There is no real effect to be found, or you need to collect more data"

        st.write(f"#### Variant {challenger_label} vs Control (A)")
        st.markdown(
            f"Variant {challenger_label} has a {round(probability_challenger_better * 100, 2)}% chance to win with a relative change of {round(observed_uplift_challenger, 2)}%. "
            f"Because your winning threshold was set to {int(probability_winner)}%, this experiment is {bayesian_result}.",
            unsafe_allow_html=True
        )

        # Conversion rate and revenue can point in opposite directions when the AOVs differ.
        if df is not None and "Chance of Higher Revenue" in df.columns:
            row = df.loc[df["Variant"] == challenger_label]
            if not row.empty:
                p_rate = float(row["Chance to Beat Control"].iloc[0])
                p_revenue = float(row["Chance of Higher Revenue"].iloc[0])
                if (p_rate - 50) * (p_revenue - 50) < 0:
                    if p_rate > 50:
                        st.info(
                            f"Variant {challenger_label} likely converts better than control "
                            f"({p_rate:.1f}% chance), but is likely to earn **less** "
                            f"({p_revenue:.1f}% chance of higher revenue) because of its AOV. "
                            f"Check the Business Risk Assessment before shipping it."
                        )
                    else:
                        st.info(
                            f"Variant {challenger_label} likely converts worse than control "
                            f"({p_rate:.1f}% chance to beat it), but is likely to earn **more** "
                            f"({p_revenue:.1f}% chance of higher revenue) because of its AOV. "
                            f"Check the Business Risk Assessment before discarding it."
                        )

        if num_variants > 2:
            st.write("---")

    if all(aov > 0 for aov in aovs) and runtime_days > 0:
        if df is not None:
            st.write("#### Business Risk Assessment")
            st.write("""
                The table below shows the potential contribution to revenue over 6 months, with
                each variant valued at its own AOV. The AOVs you entered are averages over a
                limited number of orders, so they are treated as uncertain too: the fewer
                conversions a variant has, the more its average AOV can vary.
                On smaller datasets of < 1000 conversions, interpret with care.
            """)
            with st.expander("How is the business case calculated?"):
                st.markdown(r"""
                    The business risk assessment translates the Bayesian simulation into a 6-month monetary projection.
                    It runs 50,000 simulations and applies the following logic:

                    **Conversion rate sampling**
                    In each simulation, every variant's conversion rate is drawn from its posterior Beta distribution,
                    updated with the observed visitors and conversions.

                    **AOV sampling**
                    The AOV you enter is an average over the variant's orders, so it is uncertain. In each simulation,
                    every variant's average AOV is drawn from a log-normal distribution whose expected value equals your
                    input exactly, with standard deviation
                    $$\text{SD} = \frac{\text{AOV} \times \text{CV}}{\sqrt{\text{Conversions}}}$$
                    where CV is the AOV Variability slider (how much individual order values vary: std / mean). A variant
                    with many conversions has a precisely known average AOV; one with few conversions does not.

                    **Revenue difference**
                    Each simulation compares revenue at the same traffic for every variant, so an uneven traffic split
                    cannot decide the result, and values each variant at its own AOV:
                    $$\text{Daily Revenue Difference} = (CR_{challenger} \times AOV_{challenger} - CR_{control} \times AOV_{control}) \times \frac{\text{Average visitors per variant}}{\text{Runtime (days)}}$$
                    A variant with the same conversion rate but a higher AOV therefore shows a gain, and one with a
                    lower AOV shows a loss.

                    **Lift prior**
                    Importance weights are computed for each simulation based on how plausible its simulated lifts
                    (every challenger vs control) are under the lift prior: the default wide prior, or your custom
                    one. These weights adjust all monetary figures without discarding any simulations. Under the
                    default prior the weights are nearly equal.

                    **Uplift and risk**
                    The daily revenue difference is split into its positive and negative parts across all simulations:

                    | | Formula |
                    |---|---|
                    | Expected Monetary Uplift | 183 days × average of the revenue difference over all simulations, counting losses as 0 |
                    | Expected Monetary Risk | 183 days × average of the revenue difference over all simulations, counting gains as 0 |
                    | Expected Total Contribution | Monetary Uplift + Monetary Risk |
                    | Chance of Higher Revenue | Share of simulations in which the challenger earns more than the control |
                    | Chance to Beat Control | Share of simulations in which the challenger's conversion rate is higher (AOV not included) |

                    **Interpretation**
                    - Chance to Beat Control is about conversion rate only; Chance of Higher Revenue also includes AOV.
                    When they point in different directions, the variant converts differently from how it earns, and a
                    note appears in the Results Summary.
                    - A positive Total Contribution means the expected gain outweighs the expected loss over 6 months.
                    - Monetary Risk is always negative or zero. It represents the downside if the variant underperforms.
                    - The AOV Variability slider doesn't change the Total Contribution, but a higher value widens the range
                    of outcomes, so Uplift and Risk both grow.
                    - On datasets with fewer than 1,000 conversions, the simulation may surface more extreme values.
                    Treat projections on small samples as directional, not precise.

                    _This table is a measurement of potential impact only; not a guarantee of future revenue._
                """)
            st.dataframe(df)
    else:
        st.write("")
        st.warning("Business case data is missing or incomplete. Skipping monetary calculations.")


# -- Frequentist helper functions --

# ─────────────────────────────────────────────────────────────────────────────
# AGGREGATE TIME-SERIES VARIANCE ADJUSTMENT
#
# Core idea:
#   The standard frequentist test assumes binomial variance p*(1-p)/n.
#   We compare the *observed* day-to-day variance of the historical conversion
#   rate against what pure binomial sampling would predict.
#
#   Dispersion φ = observed_variance / expected_binomial_variance
#     φ < 1  ->  the rate is MORE stable than binomial theory assumes
#     φ ≈ 1  ->  binomial assumption is accurate -> no adjustment
#     φ > 1  ->  the rate is NOISIER than binomial -> SE is inflated (conservative)
#
#   The day-of-week baseline is fit from the same rows whose residuals
#   we then measure. Fitting k DoW means from n days shrinks each in-sample
#   residual, biasing φ DOWNWARD on short windows (the anti-conservative
#   direction). A degrees-of-freedom correction n/(n-k) restores an unbiased
#   estimate of the residual variance under the null.
#
#   The estimate itself (DoW baseline, dof correction, clipping and regime)
#   runs in FOE: FrequentistEngine.calculate_aggregate_variance_factor.
# ─────────────────────────────────────────────────────────────────────────────

PHI_LOWER_CLIP = 0.10  # FOE's fixed lower clip; only used in the UI message.
PHI_UPPER_CLIP = 5.0  # Guard a single bad data day from spiking SE unboundedly.


def get_timeseries_template() -> str:
    """
    Returns a minimal CSV template: one row per day with total visitors
    and total conversions. Easily exported from any analytics tool without
    requiring a user-level join across periods.
    """
    template_df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=14).strftime("%Y-%m-%d"),
        "visitors": [1200, 980, 1100, 1350, 900, 800, 1050,
                     1180, 1020, 1090, 1300, 950, 820, 1070],
        "conversions": [48, 39, 44, 54, 36, 32, 42,
                        47, 41, 43, 52, 38, 33, 43],
    })
    buffer = io.StringIO()
    template_df.to_csv(buffer, index=False)
    return buffer.getvalue()


def validate_timeseries_data(
    df: pd.DataFrame,
    visitors_col: str,
    conversions_col: str,
    date_col: str
) -> Tuple[bool, str, int]:
    """
    Validates uploaded aggregate time-series data before computing the
    dispersion ratio.

    Returns:
        is_valid bool - whether the data passes all checks
        message str - human-readable status or error description
        n_periods int - number of rows (days) in the upload
    """
    n_periods = len(df)

    # A valid mapping requires three distinct columns.
    if len({visitors_col, conversions_col, date_col}) < 3:
        return False, "Date, visitors and conversions must be three different columns.", n_periods

    if n_periods < 14:
        return (
            False,
            f"Too few periods ({n_periods} rows). At least 14 days are needed "
            "for a reliable dispersion estimate.",
            n_periods,
        )

    if (df[visitors_col] <= 0).any():
        return False, "Some rows have zero or negative visitor counts.", n_periods

    if (df[conversions_col] < 0).any():
        return False, "Conversion column contains negative values.", n_periods

    if (df[conversions_col] > df[visitors_col]).any():
        return (
            False,
            "Some rows show more conversions than visitors - check your column mapping.",
            n_periods,
        )

    rates = df[conversions_col] / df[visitors_col]
    if rates.std() == 0:
        return False, "Conversion rate is identical across all periods (zero variance).", n_periods

    return True, "Data quality looks good.", n_periods


def parse_uploaded_timeseries(uploaded_file) -> pd.DataFrame:
    """
    Pure parsing step, separated from the Streamlit rendering logic so
    it can be unit-tested without a Streamlit runtime.
    """
    return pd.read_csv(uploaded_file)


def render_variance_reduction_ui() -> float:
    """
    Renders the variance adjustment section and returns a reduction_factor
    to be passed into calculate_frequentist_statistics().

    reduction_factor < 1.0 -> SE shrunk (process more stable than binomial)
    reduction_factor = 1.0 -> no adjustment
    reduction_factor > 1.0 -> SE inflated (overdispersion detected)
    """
    template_csv = get_timeseries_template()
    st.download_button(
        label="Download CSV Template",
        data=template_csv,
        file_name="timeseries_template.csv",
        mime="text/csv",
        help=(
            "One row per day: date, visitors, conversions. "
            "Export this from GA4, Piano, or any BI tool; "
            "no user-level join required."
        ),
    )

    use_vr = st.checkbox("Apply Overdispersion Safety Net via Historical Benchmark")
    reduction_factor = 1.0

    if not use_vr:
        return reduction_factor

    st.info(
        "**How this works:** Upload a daily aggregate export from a comparable "
        "historical period (e.g., the 4-8 weeks before your experiment). "
        "We compare the observed day-to-day volatility of your conversion rate "
        "to the theoretical minimum (pure coin flips). The standard error will be adjusted "
        "to reflect the true noise of your traffic stream."
    )

    uploaded_file = st.file_uploader(
        "Upload Historical Daily Aggregate CSV",
        type="csv",
        help="Columns required: a date column, a visitors column, a conversions column.",
    )

    if not uploaded_file:
        return reduction_factor

    df_hist = parse_uploaded_timeseries(uploaded_file)
    cols = df_hist.columns.tolist()

    # Detect a sensible default where possible, but use index=None +
    # placeholder when nothing matches so we never silently grab column 0.
    def detect(col_keywords) -> Optional[int]:
        match = next(
            (i for i, c in enumerate(cols)
             if any(k in c.lower() for k in col_keywords)),
            None
        )
        return match

    st.write("### Map your columns")
    c1, c2, c3 = st.columns(3)
    with c1:
        date_col = st.selectbox(
            "Date column", cols, index=detect(["date", "day", "period"]),
            placeholder="Select date column…", key="ts_date"
        )
    with c2:
        visitors_col = st.selectbox(
            "Visitors column", cols, index=detect(["visit", "session", "traffic"]),
            placeholder="Select visitors column…", key="ts_visitors"
        )
    with c3:
        conversions_col = st.selectbox(
            "Conversions column", cols, index=detect(["conv", "purchas", "order"]),
            placeholder="Select conversions column…", key="ts_conversions"
        )

    if date_col is None or visitors_col is None or conversions_col is None:
        st.warning("Please select the date, visitors and conversions columns.")
        return reduction_factor

    is_valid, message, n_periods = validate_timeseries_data(
        df_hist, visitors_col, conversions_col, date_col
    )

    if not is_valid:
        st.warning(message)
        return reduction_factor

    # φ is always day-of-week controlled here (date_col is passed). Row-level
    # checks were done above, so FOE's own ValueErrors aren't expected.
    dispersion = FrequentistEngine.calculate_aggregate_variance_factor(
        df_hist,
        visitors_col=visitors_col,
        conversions_col=conversions_col,
        date_col=date_col,
        phi_upper=PHI_UPPER_CLIP,
    )
    reduction_factor = dispersion["reduction_factor"]
    phi = dispersion["phi"]
    regime = dispersion["regime"]
    was_clipped = dispersion["clipped"]

    with st.expander("Data Quality & Adjustment Details", expanded=False):
        regime_labels = {
            # FOE regimes: stable < 0.80 <= neutral < 1.05 <= noisy < 1.50 <= high_noise.
            "stable": ("**Stable / Underdispersed**", "green", "Your conversion rate is more stable than pure binomial theory predicts, which is rarely seen in the wild."),
            "neutral": ("**Neutral**", "blue", "Your conversion rate behaves very closely to pure binomial theory."),
            "noisy": ("**Noisy / Overdispersed**", "orange", "Typical real-world noise detected. SE safely inflated to protect your false positive rate."),
            "high_noise": ("**High Noise / Highly Overdispersed**", "red", "Strong environmental noise detected. SE inflated substantially. Ensure no tracking errors are present."),
        }
        label, _, advice = regime_labels[regime]

        st.markdown(f"""
        | Metric | Value |
        | :--- | :--- |
        | **Historical periods** | {n_periods} days |
        | **Dispersion φ (raw)** | `{phi:.3f}` |
        | **φ applied (clipped)** | `{reduction_factor:.3f}` |
        | **Process regime** | {label} |
        | **Advice** | {advice} |
        """)

        st.caption(
            "φ = observed residual variance ÷ theoretical binomial minimum, "
            "after a degrees-of-freedom correction for the day-of-week fit. "
            "φ > 1 indicates real-world noise and triggers an honest inflation of confidence intervals."
        )

        if was_clipped:
            st.warning(
                f"Raw φ = {phi:.2f} fell outside the safe range "
                f"[{PHI_LOWER_CLIP}, {PHI_UPPER_CLIP}] and was clipped to "
                f"{reduction_factor:.2f}. Check for outlier days (tracking gaps, "
                f"campaign spikes) before relying on this adjustment."
            )

    if regime in ("stable", "neutral"):
        pct_change = abs(1 - reduction_factor) * 100
        st.success(f"**φ = {phi:.2f}**: Traffic is clean and highly predictable.")
        st.metric(
            "Standard Error Adjustment",
            f"{pct_change:.1f}% change applied",
            delta=None
        )
    else:
        pct_inflation = (reduction_factor - 1) * 100
        st.warning(
            f"**φ = {phi:.2f}**: Real-world overdispersion detected. "
            f"SE securely inflated by {pct_inflation:.1f}%."
        )
        st.metric(
            "Standard Error Adjustment",
            f"+{pct_inflation:.1f}% (Conservative Inflation)",
            delta=f"+{pct_inflation:.1f}% caution added",
            delta_color="inverse",
        )

    return reduction_factor


def calculate_time_savings(reduction_factor, days_running) -> float:
    """
    Estimates how many additional days would have been needed to achieve
    the same precision without variance adjustment.

    Only meaningful when reduction_factor < 1.0 (i.e. SE was shrunk).
    Returns 0 for neutral or inflated cases.
    """
    if reduction_factor >= 1.0 or days_running <= 0:
        return 0
    total_days_required_without_adjustment = days_running / reduction_factor
    days_saved = total_days_required_without_adjustment - days_running
    return round(days_saved, 1)


def display_ci_chart(results, current_variant_idx, alphabet) -> alt.LayerChart | alt.FacetChart:
    indices = [0, current_variant_idx]
    names = [f"({alphabet[0]}) Control", f"({alphabet[current_variant_idx]}) Challenger"]

    data = pd.DataFrame({
        'Variant': names,
        'CR': [results['conversion_rates'][i] * 100 for i in indices],
        'Lower': [results['confidence_intervals'][i][0] * 100 for i in indices],
        'Upper': [results['confidence_intervals'][i][1] * 100 for i in indices]
    })

    points = alt.Chart(data).mark_point(
        filled=True, size=100, color='#009900'
    ).encode(
        x=alt.X('CR:Q', scale=alt.Scale(zero=False), title='Conversion Rate (%)'),
        y=alt.Y('Variant:N', title=None),
        tooltip=['Variant', alt.Tooltip('CR:Q', format='.2f')]
    )

    error_bars = alt.Chart(data).mark_errorbar(thickness=3, color='#b7e1cd').encode(
        x='Lower:Q',
        x2='Upper:Q',
        y='Variant:N'
    )

    chart = (error_bars + points).properties(width='container', height=150)
    return chart


def calculate_frequentist_statistics(
    visitor_counts,
    conversion_counts,
    confidence_level,
    tail,
    reduction_factor=1.0,
    non_inferiority_margin: float = 0.01,
    confidence_noninf: int = 95,
) -> Dict[str, Any]:
    if any(v <= 0 for v in visitor_counts):
        # FOE's ExperimentInput rejects zero-visitor variants; fail here with a
        # readable message instead of a raw pydantic validation error.
        raise ValueError("Every variant needs at least 1 visitor.")
    if not (0 < confidence_level < 100):
        raise ValueError(
            f"confidence_level must be strictly between 0 and 100 (got {confidence_level}). "
            "At 0% or 100%, norm.ppf returns 0 or +inf, producing a degenerate "
            "(zero-width or fully unbounded) confidence interval."
        )

    num_variants = len(visitor_counts)
    alpha = 1 - (confidence_level / 100)

    # Šidák family-wise alpha for 3+ variants (FOE returns alpha unchanged
    # for a single comparison).
    sidak_alpha = apply_sidak(alpha, num_variants)

    conversion_rates = [c / v if v > 0 else 0 for c, v in zip(conversion_counts, visitor_counts)]
    standard_errors = [
        np.sqrt(cr * (1 - cr) * reduction_factor / v) if v > 0 else 0
        for cr, v in zip(conversion_rates, visitor_counts)
    ]

    # Marginal per-variant CIs stay two-sided regardless of tail -- a
    # variant's own conversion rate has no directional hypothesis of its
    # own; only the CONTROL-VS-CHALLENGER comparison does.
    z_critical = norm.ppf(1 - (alpha / 2))

    margins_of_error = [z_critical * se for se in standard_errors]
    confidence_intervals = [
        (cr - moe, cr + moe)
        for cr, moe in zip(conversion_rates, margins_of_error)
    ]

    lower_boundaries = [interval[0] for interval in confidence_intervals]
    upper_boundaries = [interval[1] for interval in confidence_intervals]
    lowest_interval = min(lower_boundaries)
    highest_interval = max(upper_boundaries)

    # Control-vs-challenger test, p-values, significance and difference CI all
    # come from FOE's run_synthesis: Laud's skewness-corrected score test on
    # the difference of rates (variance under the null from the pooled rate,
    # scaled by the variance factor φ), Šidák-corrected alpha at 3+ variants,
    # and a difference CI that inverts the same statistic in the selected tail
    # (one-sided tests leave the other side at +/-inf), so it excludes 0
    # exactly when the result is significant. When both arms sit at 0% or 100%
    # the score is 0 and p = 1 (opposite arms, 0% vs 100%, are significant);
    # the CI stays defined and FOE sets a warning.
    synthesis = FrequentistEngine().run_synthesis(
        ExperimentInput(
            visitors=[int(v) for v in visitor_counts],
            conversions=[int(c) for c in conversion_counts],
            alternative=_TAIL_TO_ALTERNATIVE[tail],
            confidence_level=confidence_level / 100,
            reduction_factor=reduction_factor,
        )
    )
    p_values = [r.p_value for r in synthesis]
    significant_results = [r.is_significant for r in synthesis]
    confidence_intervals_diff = [tuple(r.ci_diff) for r in synthesis]
    synthesis_warnings = [r.warning for r in synthesis]

    # SRM check against an equal split (alpha = 0.01), via FOE's SRMEngine.
    srm = SRMEngine.calculate_chi_squared(
        observed=list(visitor_counts), expected=[1.0] * num_variants, alpha=0.01
    )
    srm_p_value = srm.p_value

    # One-sided non-inferiority test for every challenger, via FOE. The SEs
    # already include the overdispersion reduction_factor. A zero SE returns
    # p = 1.0 / not non-inferior.
    alpha_noninf = 1 - (confidence_noninf / 100)
    non_inferiority = [
        compute_non_inferiority(
            p_ctrl=conversion_rates[0],
            p_chal=conversion_rates[i],
            se_diff=math.sqrt(standard_errors[0] ** 2 + standard_errors[i] ** 2),
            margin=non_inferiority_margin,
            alpha=alpha_noninf,
        )
        for i in range(1, num_variants)
    ]

    # A zero standard error for the difference (e.g. 0 conversions in both
    # arms, or 100% in both) means the data carry no information about the
    # effect, so FPR / FNDR are not meaningful for that comparison.
    insufficient_data = [
        (standard_errors[i] ** 2 + standard_errors[0] ** 2) == 0
        for i in range(1, num_variants)
    ]

    results = {
        "num_variants": num_variants,
        "tail": tail,
        "confidence_intervals": confidence_intervals,
        "confidence_intervals_diff": confidence_intervals_diff,
        "conversion_rates": conversion_rates,
        "lowest boundary": lowest_interval,
        "highest boundary": highest_interval,
        "standard_errors": standard_errors,
        "p_values": p_values,
        "is_significant": significant_results,
        "non_inferiority": non_inferiority,
        "insufficient_data": insufficient_data,
        "synthesis_warnings": synthesis_warnings,
        "srm_p_value": srm_p_value,
        "srm_mismatch": srm.is_mismatch,
        "sidak_alpha": sidak_alpha,
        "alpha": alpha,
        "confidence_level": confidence_level,
        "reduction_factor": reduction_factor,
    }

    return results


# Shared size of the two side-by-side Frequentist result charts.
RESULT_CHART_SIZE = (9, 6)


def plot_conversion_distributions(results, reduction_factor=1.0):
    if not results:
        st.warning("Cannot generate visualization because calculation results are missing.")
        return

    conversion_rates = results['conversion_rates']
    se_list = results['standard_errors']
    num_variants = results['num_variants']
    significant_results = results['is_significant']
    sidak_alpha = results['sidak_alpha']

    st.write("")
    st.write("### Conversion Rate Distributions")

    # A variant at 0% or 100% conversion has SE = 0: no density to draw, only a
    # point. Plotting it with a clamped tiny SE creates a ~1e8 spike that hides
    # the other curves, and with every variant at SE = 0 the near-zero-width
    # axis pushes the labels so far out that the figure can't be rendered.
    has_variance = [se > 0 for se in se_list]
    if not any(has_variance):
        st.info(
            "No distribution to plot: no variant's conversion rate has any variance "
            "(for example, 0% or 100% conversion in every variant)."
        )
        return

    fig, ax = plt.subplots(figsize=RESULT_CHART_SIZE)

    all_means = np.array(conversion_rates)
    all_ses = np.array(se_list)
    plot_min = min(np.min(all_means), np.min((all_means - 4 * all_ses)[has_variance]))
    plot_max = max(np.max(all_means), np.max((all_means + 4 * all_ses)[has_variance]))
    x_min = max(0, plot_min)
    x_max = min(1, plot_max)
    # Keep the axis at least 0.1 percentage point wide so labels stay inside it.
    min_width = 0.001
    if x_max - x_min < min_width:
        centre = (x_min + x_max) / 2
        x_min = max(0.0, centre - min_width / 2)
        x_max = min(1.0, x_min + min_width)
        x_min = max(0.0, x_max - min_width)
    x_range = np.linspace(x_min, x_max, 1000)

    colors = ['#808080', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    shade_colors = {'better': '#90EE90', 'worse': '#F08080'}
    base_alpha = 0.9
    shade_alpha = 0.3

    pdfs = []
    for i in range(num_variants):
        variant_label = f'Variant {string.ascii_uppercase[i]}' if i > 0 else 'Control (A)'
        line_color = colors[i % len(colors)]

        if has_variance[i]:
            pdf = norm.pdf(x_range, conversion_rates[i], se_list[i])
            ax.plot(x_range * 100, pdf, label=variant_label, color=line_color, alpha=base_alpha, linewidth=1.5)
            ax.axvline(conversion_rates[i] * 100, color=line_color, linestyle='--', alpha=base_alpha * 0.8)
        else:
            pdf = None
            ax.axvline(conversion_rates[i] * 100, color=line_color, linestyle='--', linewidth=2,
                       alpha=base_alpha, label=f'{variant_label} (no variance)')
        pdfs.append(pdf)

        text_left_margin = 0.005
        ax.text(conversion_rates[i] * 100 + text_left_margin,
                ax.get_ylim()[1] * 0.03,
                f' {string.ascii_uppercase[i]}: {conversion_rates[i]*100:.2f}%',
                color=line_color, ha='left', rotation=90, va='bottom', fontsize=9)

    control_cr = conversion_rates[0]
    control_se = max(se_list[0], 1e-9)

    for i in range(1, num_variants):
        # No density to shade for a variant without variance.
        if significant_results[i - 1] and pdfs[i] is not None:
            variant_cr = conversion_rates[i]
            variant_se = max(se_list[i], 1e-9)
            pdf_variant = pdfs[i]
            is_better = variant_cr > control_cr
            shade_color = shade_colors['better'] if is_better else shade_colors['worse']
            variant_label_char = string.ascii_uppercase[i]
            control_label_char = string.ascii_uppercase[0]

            mean_diff = variant_cr - control_cr
            se_diff = math.sqrt(variant_se ** 2 + control_se ** 2)
            prob_variant_better = 0.5
            if se_diff > 1e-9:
                z_score = mean_diff / se_diff
                prob_variant_better = norm.cdf(z_score)
            prob_control_better = 1 - prob_variant_better

            if is_better:
                lower_bound = norm.ppf(sidak_alpha, loc=variant_cr, scale=variant_se)
                fill_condition = (x_range >= lower_bound)
                bound_line_value = lower_bound * 100
            else:
                upper_bound = norm.ppf(1 - sidak_alpha, loc=variant_cr, scale=variant_se)
                fill_condition = (x_range <= upper_bound)
                bound_line_value = upper_bound * 100

            if prob_variant_better > prob_control_better:
                label_text = f'{variant_label_char} vs {control_label_char} (Significant)'
            elif prob_control_better > prob_variant_better:
                label_text = f'{control_label_char} vs {variant_label_char} (Significant)'
            else:
                label_text = ''

            ax.fill_between(x_range * 100, pdf_variant, 0, where=fill_condition.tolist(),
                            color=shade_color, alpha=shade_alpha, label=label_text)

            prob_text_display = f"P({variant_label_char}>{control_label_char}): {prob_variant_better*100:.1f}%"
            ax.axvline(float(bound_line_value), color='grey', linestyle=':', linewidth=1, alpha=0.7)

            mid_point_cr = (control_cr + variant_cr) / 2.0
            current_ylim = ax.get_ylim()
            y_pos_text = current_ylim[1] * 0.85
            ax.text(mid_point_cr * 100, y_pos_text, prob_text_display,
                    color='black', ha='center', va='center', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7, ec='none'))
            ax.set_ylim(current_ylim)

    ax.set_xlabel('Conversion rate (%)')
    ax.set_ylabel('Probability density')

    if reduction_factor < 1.0:
        pct = (1 - reduction_factor) * 100
        adjustment_note = f" | SE reduced {pct:.1f}% (φ = {reduction_factor:.2f})"
    elif reduction_factor > 1.0:
        pct = (reduction_factor - 1) * 100
        adjustment_note = f" | SE inflated {pct:.1f}% (φ = {reduction_factor:.2f})"
    else:
        adjustment_note = ""

    ax.set_title(f'Comparison of Estimated Conversion Rate Distributions{adjustment_note}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.set_ylim(bottom=0)
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_uplift_vs_control(results):
    """
    Observed difference vs control per challenger, with the difference CI from
    run_synthesis (same tail, Šidák level and φ as the test itself). The open
    side of a one-sided interval is drawn as an arrow.
    """
    if not results:
        return

    rates = results['conversion_rates']
    diffs = [(rate - rates[0]) * 100 for rate in rates[1:]]
    intervals = [(low * 100, high * 100) for low, high in results['confidence_intervals_diff']]

    st.write("")
    st.write("### Uplift vs Control")

    finite = [0.0, *diffs, *(b for ci in intervals for b in ci if math.isfinite(b))]
    # Keep the axis at least 0.1 percentage point wide, as in the density chart.
    pad = max(max(finite) - min(finite), 0.1) * 0.25
    x_min, x_max = min(finite) - pad, max(finite) + pad

    fig, ax = plt.subplots(figsize=RESULT_CHART_SIZE)
    ax.set_xlim(x_min, x_max)
    ax.axvline(0, color='black', linestyle='--', linewidth=1.2, alpha=0.7)

    styles = {
        'better': ('#2ca02c', 'Significantly better'),
        'worse': ('#d62728', 'Significantly worse'),
        'none': ('#808080', 'Not significant'),
    }
    used = []
    has_open_side = False
    for row, (diff, (low, high)) in enumerate(zip(diffs, intervals)):
        if results['is_significant'][row]:
            outcome = 'better' if diff > 0 else 'worse'
        else:
            outcome = 'none'
        if outcome not in used:
            used.append(outcome)
        color = styles[outcome][0]

        for bound, edge in ((low, x_min), (high, x_max)):
            if math.isfinite(bound):
                ax.plot([diff, bound], [row, row], color=color, linewidth=3, solid_capstyle='butt')
                ax.plot(bound, row, marker='|', color=color, markersize=16, markeredgewidth=3)
            else:
                has_open_side = True
                ax.annotate(
                    '', xy=(edge, row), xytext=(diff, row),
                    arrowprops=dict(arrowstyle='-|>', color=color, linewidth=3,
                                    mutation_scale=22, shrinkA=0, shrinkB=0),
                )
        ax.plot(diff, row, marker='o', color=color, markersize=11, zorder=3)
        ax.annotate(f'{diff:+.2f} pp', xy=(diff, row), xytext=(0, 14), textcoords='offset points',
                    ha='center', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8, ec='none'))

    alphabet = string.ascii_uppercase
    ax.set_yticks(range(len(diffs)), [f'{alphabet[i + 1]} vs {alphabet[0]}' for i in range(len(diffs))])
    ax.set_ylim(len(diffs) - 0.4, -0.9)  # first challenger on top
    ax.set_xlabel('Difference in conversion rate (percentage points)')
    level = (1 - results['sidak_alpha']) * 100
    ax.set_title(f'Observed Difference with {level:.4g}% Confidence Interval')
    ax.grid(True, axis='x', linestyle='--', linewidth=0.5, alpha=0.3)
    ax.legend(
        handles=[mpatches.Patch(color=styles[o][0], label=styles[o][1]) for o in used],
        loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False,
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if has_open_side:
        st.caption("An arrow means the interval has no limit on that side, because the test is one-sided.")


def display_frequentist_summary(
    results,
    visitor_counts,
    conversion_counts,
    reduction_factor=1.0,
    prior=foe_risk.DEFAULT_PRIOR,
    test_duration=None,
    aovs=None,
    aov_cv=0.0,
    power=0.8,
):
    if not results:
        st.error("Calculation results are missing, cannot display summary.")
        return

    num_variants = results['num_variants']
    srm_mismatch = results['srm_mismatch']
    is_significant = results['is_significant']
    p_values = results['p_values']
    insufficient_data = results['insufficient_data']
    conversion_rates = results['conversion_rates']
    alpha_unadjusted = results['alpha']
    tail = results['tail']
    non_inferiority = results['non_inferiority']
    alphabet = string.ascii_uppercase

    st.write("### SRM Check")
    if not srm_mismatch:
        st.write("This test is <span style='color: #009900; font-weight: 600;'>valid</span>. The distribution is as expected.", unsafe_allow_html=True)
    else:
        st.write("This test is <span style='color: #FF6600; font-weight: 600;'>invalid</span>: The distribution of traffic shows a statistically significant deviation...", unsafe_allow_html=True)

    if num_variants >= 3:
        st.write("### Šidák Correction applied")
        st.info(f"The Šidák correction was applied due to 3 or more variants in the test. The alpha threshold has been set to **{results['sidak_alpha']:.4f}** instead of {alpha_unadjusted:.4f}. Difference confidence intervals use this same family-wise level.")

    st.write("## Results summary")
    st.write("---")

    if reduction_factor < 1.0:
        pct_reduced = (1 - reduction_factor) * 100
        st.info(
            f"**Safety Net Active:** Standard error scaled down by {pct_reduced:.1f}% "
            f"(φ = {reduction_factor:.3f}). Your traffic behaves even cleaner than standard models predict."
        )
    elif reduction_factor > 1.0:
        pct_inflated = (reduction_factor - 1) * 100
        st.info(
            f"**Safety Net Active:** Standard error inflated by {pct_inflated:.1f}% "
            f"(φ = {reduction_factor:.3f}). True real-world noise has been accounted for, keeping your false positive rate honest."
        )

    for i in range(1, num_variants):
        challenger_index_in_lists = i - 1

        st.write(f"### Test results for {alphabet[i]} vs {alphabet[0]}")

        synthesis_warning = results['synthesis_warnings'][challenger_index_in_lists]
        if synthesis_warning:
            st.warning(synthesis_warning)

        control_ci = results['confidence_intervals'][0]
        challenger_ci = results['confidence_intervals'][i]
        ci_difference = results['confidence_intervals_diff'][challenger_index_in_lists]
        observed_diff = conversion_rates[i] - conversion_rates[0]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label=f"Conversion Rate Control ({alphabet[0]})",
                value=f"{results['conversion_rates'][0]*100:.2f}%",
                help=f"The {results['confidence_level']}% confidence interval is [{control_ci[0]*100:.2f}% - {control_ci[1]*100:.2f}%]"
            )
        with col2:
            st.metric(
                label=f"Conversion Rate Challenger ({alphabet[i]})",
                value=f"{results['conversion_rates'][i]*100:.2f}%",
                help=f"The {results['confidence_level']}% confidence interval is [{challenger_ci[0]*100:.2f}% - {challenger_ci[1]*100:.2f}%]"
            )
        with col3:
            def _fmt_pct_bound(x):
                return "unbounded" if math.isinf(x) else f"{x*100:+.2f}%"

            ci_help = (
                f"The confidence interval for the uplift is from "
                f"{_fmt_pct_bound(ci_difference[0])} to {_fmt_pct_bound(ci_difference[1])}."
            )
            if num_variants >= 3:
                ci_help += " (Šidák family-wise level.)"
            st.metric(
                label=f"Uplift CI ({alphabet[i]} vs {alphabet[0]})",
                value=f"{observed_diff*100:+.2f}%",
                help=ci_help
            )

        st.write("#### Confidence Interval Comparison")
        fig = display_ci_chart(results, i, alphabet)
        st.altair_chart(fig, width='stretch')
        st.write("")

        if is_significant[challenger_index_in_lists]:
            st.markdown(f" * **Statistically significant result** for {alphabet[i]} with p-value: {p_values[challenger_index_in_lists]:.4f}!")
            if conversion_rates[0] > 0:
                rel_change = ((conversion_rates[i] - conversion_rates[0]) / conversion_rates[0]) * 100
                st.markdown(f" * **Conversion rate change** for {alphabet[i]}: {rel_change:.2f}%")
            if conversion_rates[i] > conversion_rates[0]:
                st.success(f"Variant **{alphabet[i]}** is a **winner**, congratulations!")
            else:
                st.warning(f"**Loss averted** with variant **{alphabet[i]}**! Congratulations with this valuable insight.")

        else:
            st.markdown(f" * The Z-test is not statistically significant (p = {p_values[challenger_index_in_lists]:.4f}).")
            if conversion_rates[0] > 0:
                rel_change = ((conversion_rates[i] - conversion_rates[0]) / conversion_rates[0]) * 100
                st.markdown(f" * **Conversion rate change for {alphabet[i]}:** {rel_change:.2f}%")

            if tail in ('Greater', 'Two-sided'):
                ni = non_inferiority[challenger_index_in_lists]
                st.markdown(f" * **P-value (non-inferiority test):** {ni['p_value']:.4f} (margin: {ni['margin_used']*100:.1f}%)")
                st.markdown(f" * **Lower Bound of Difference:** {ni['lower_bound_diff']*100:.2f}% (Limit: {-ni['margin_used']*100:.2f}%)")

                if ni['is_non_inferior']:
                    st.success(f"Although not a winner, the non-inferiority test suggests that {alphabet[i]} is **not significantly worse** than {alphabet[0]} within the predefined margin.")
                else:
                    st.warning(f"The non-inferiority test does not provide sufficient evidence to conclude that {alphabet[i]} performs at least as well as {alphabet[0]}.")
            else:
                st.info("There is no strong evidence of a difference, and the effect size remains uncertain.")

        st.write("#### False Positive / Negative Risk")
        assumptions = f" (prior {prior:.0%}, power {power:.0%})"
        fpr_alpha = results['sidak_alpha']

        if tail == 'Greater':
            fpr_label = "False Positive Risk"
            fpr_help = "Probability this apparent improvement is a false positive, given your prior and power" + assumptions + "."
            fpr_warning_suffix = "Consider replication before acting."
            fndr_label = "False Negative Discovery Rate"
            fndr_help = "Probability a real improvement was missed, given your prior and power" + assumptions + "."
            fndr_warning_suffix = "Power may be insufficient to detect a real improvement."
            fndr_success = "False Negative Risk is low: If a real improvement exists, this test was likely sensitive enough to find it."
        elif tail == 'Less':
            fpr_label = "False Positive Risk (Harm Detection)"
            fpr_help = "Probability this apparent harm is a false positive, given your prior and power" + assumptions + "."
            fpr_warning_suffix = "Review before concluding the variant is worse."
            fndr_label = "False Negative Discovery Rate (Missed Harm)"
            fndr_help = "Probability real harm was missed, given your prior and power" + assumptions + "."
            fndr_warning_suffix = "Power may be insufficient to detect real harm."
            fndr_success = "False Negative Risk is low: If the variant truly underperforms, this test was likely sensitive enough to detect it."
        else:
            fpr_label = "False Positive Risk"
            fpr_help = "Probability this detected difference (in either direction) is a false positive, given your prior and power" + assumptions + "."
            fpr_warning_suffix = "Direction is uncertain: Treat with caution before acting."
            fndr_label = "False Negative Discovery Rate"
            fndr_help = "Probability a real difference in either direction was missed, given your prior and power" + assumptions + "."
            fndr_warning_suffix = "Power may be insufficient to detect a real difference in either direction."
            fndr_success = "False Negative Risk is low: If a real difference exists in either direction, this test was likely sensitive enough to find it."

        if insufficient_data[challenger_index_in_lists]:
            st.info(
                "Not enough data to estimate the False Positive / Negative Risk: "
                f"the difference between {alphabet[i]} and {alphabet[0]} has no measurable variance "
                "(for example, 0 conversions in both variants)."
            )
        elif is_significant[challenger_index_in_lists]:
            # Significance comes from run_synthesis (p < alpha), the same rule
            # foe_risk.assess_risk uses.
            fpr = foe_risk.false_positive_risk(alpha=fpr_alpha, power=power, prior=prior)
            fpr_at_p = foe_risk.fpr_at_p_value(
                p_value=p_values[challenger_index_in_lists],
                alpha=fpr_alpha,
                power=power,
                prior=prior,
                alternative=_TAIL_TO_ALTERNATIVE[tail],
            )
            fpr_col1, fpr_col2 = st.columns(2)
            with fpr_col1:
                st.metric(label=fpr_label, value=f"{fpr:.1%}", help=fpr_help)
            with fpr_col2:
                st.metric(
                    label="False Positive Risk at observed p-value",
                    value=f"{fpr_at_p:.1%}",
                    help=f"Same prior and power{assumptions}, but uses the exact p-value instead of only 'p is below alpha'.",
                )
            st.caption(
                f"The first metric treats every significant result alike. The second weighs how strong this result is "
                f"(p = {p_values[challenger_index_in_lists]:.4f}): results just under the threshold carry a much higher "
                "risk than very small p-values."
            )
            # Warn on the p-value-based FPR: the standard FPR is the same for every
            # significant result at a given prior/power, so it can't tell strong
            # evidence from borderline evidence.
            if fpr_at_p > 0.20:
                st.warning(f"With a {prior:.0%} prior and {power:.0%} power, there's a {fpr_at_p:.1%} chance this result is a false positive, given its p-value. {fpr_warning_suffix}")
            else:
                st.success(f"False Positive Risk at the observed p-value is low at {fpr_at_p:.1%}.")
        else:
            fndr = foe_risk.false_negative_discovery_rate(alpha=fpr_alpha, power=power, prior=prior)
            st.metric(label=fndr_label, value=f"{fndr:.1%}", help=fndr_help)
            if fndr > 0.20:
                st.warning(f"With a {prior:.0%} prior and {power:.0%} power, there's a {fndr:.1%} chance a real effect was missed. {fndr_warning_suffix}")
            else:
                st.success(fndr_success)

        aov_ctrl = aovs[0] if aovs and len(aovs) > 0 and aovs[0] is not None else 0.0
        aov_chal = aovs[i] if aovs and len(aovs) > i and aovs[i] is not None else 0.0

        if test_duration and (aov_ctrl > 0 or aov_chal > 0):
            st.write("#### Business Case")
            with st.expander("How is this calculated?"):
                st.markdown(
                    "Unlike the Bayesian business case, this is **deterministic** — no "
                    "simulation, no probability of being best. Each variant's own conversion "
                    "rate and standard error are combined into a value-weighted difference "
                    "(Control and Challenger may carry different AOVs), scaled by expected "
                    "daily traffic (total visitors across all variants ÷ test duration):\n\n"
                    "$$X = p_{\\text{challenger}} \\times \\text{AOV}_{\\text{challenger}} - "
                    "p_{\\text{control}} \\times \\text{AOV}_{\\text{control}}$$\n\n"
                    "$$\\text{Impact} = X \\times \\text{daily visitors} \\times "
                    "\\text{projection days}$$\n\n"
                    "The confidence range reflects the same tail (Greater/Less/Two-sided) as "
                    "the statistical result above, propagated through both variants' "
                    "conversion-rate uncertainty **and**, if an AOV Variability (CV) is set, "
                    "each AOV's own sampling uncertainty too — since AOV is itself normally an "
                    "estimate, not a known constant. Skipping that (CV=0) can make the range "
                    "look confidently positive purely from a 'certain' AOV gap, even when the "
                    "underlying conversion-rate difference alone is nowhere near significant. "
                    "On a non-significant result, the range spans zero (or is otherwise "
                    "inconclusive) and should be read as illustrative, not a business case to "
                    "act on."
                )

            daily_visitors = sum(visitor_counts) / test_duration
            se_aov_ctrl = (
                (aov_ctrl * aov_cv) / math.sqrt(conversion_counts[0])
                if aov_cv > 0 and conversion_counts[0] > 0 else 0.0
            )
            se_aov_chal = (
                (aov_chal * aov_cv) / math.sqrt(conversion_counts[i])
                if aov_cv > 0 and conversion_counts[i] > 0 else 0.0
            )
            monetary = FrequentistEngine.estimate_monetary_impact_per_variant(
                p_ctrl=conversion_rates[0],
                se_ctrl=results['standard_errors'][0],
                aov_ctrl=aov_ctrl,
                p_chal=conversion_rates[i],
                se_chal=results['standard_errors'][i],
                aov_chal=aov_chal,
                daily_visitors=daily_visitors,
                alpha=results['sidak_alpha'],
                alternative=_TAIL_TO_ALTERNATIVE[tail],
                se_aov_ctrl=se_aov_ctrl,
                se_aov_chal=se_aov_chal,
            )

            def _fmt_money(x):
                return "Unbounded" if math.isinf(x) else f"€{x:,.0f}"

            bc_col1, bc_col2 = st.columns(2)
            bc_col1.metric(
                f"Projected Impact ({monetary['projection_period']}d)",
                _fmt_money(monetary["point_estimate"]),
            )
            bc_col2.metric(
                "Confidence Range",
                f"{_fmt_money(monetary['ci_low'])} to {_fmt_money(monetary['ci_high'])}",
            )
            if aov_ctrl != aov_chal:
                st.caption(
                    f"AOV used: €{aov_ctrl:,.2f} (Control) vs €{aov_chal:,.2f} ({alphabet[i]})."
                )
            st.caption(
                FrequentistEngine.generate_monetary_conclusion(
                    alphabet[i],
                    monetary,
                    is_significant[challenger_index_in_lists],
                    # Must match the alternative passed to
                    # estimate_monetary_impact_per_variant, or the wording
                    # misdescribes a one-sided (unbounded) range.
                    alternative=_TAIL_TO_ALTERNATIVE[tail],
                )
            )


# Main logic

def suggest_small_sample_analysis(visitor_counts, conversion_counts, confidence_level):
    """
    Points users to Small Sample Analysis when every arm is small enough for
    Boschloo's exact test, where the z-test's normal approximation is weakest.
    The button hands the inputs over through session state.
    """
    if not visitor_counts or any(v <= 0 for v in visitor_counts):
        return
    if max(visitor_counts) > BOSCHLOO_MAX_PER_ARM:
        return
    col_msg, col_btn = st.columns([4, 1], vertical_alignment="center")
    with col_msg:
        st.info(
            f"Every variant has at most {BOSCHLOO_MAX_PER_ARM:,} visitors. The "
            "z-test can be unreliable at this size, especially with few conversions. "
            "**Small Sample Analysis** runs an exact test instead."
        )
    with col_btn:
        if st.button("Use exact test", width="stretch"):
            st.session_state.ssa_prefill = {
                "visitors": list(visitor_counts),
                "conversions": list(conversion_counts),
                "confidence_level": confidence_level,
                "tail": st.session_state.tail,
            }
            st.switch_page("pages/small_sample_analysis.py")


def run():
    st.title("Experiment Analysis")
    st.markdown("""
    This app provides methods for Bayesian (beta RVS) and Frequentist analysis (z-test). Choose the appropriate method for your case.
    """)
    st.write("---")
    initialize_session_state()

    analysis_method = st.radio(
        "Choose your analysis method:",
        ("Frequentist Analysis", "Bayesian Analysis"),
        horizontal=True,
        help="Frequentist analysis uses z-tests and confidence intervals to assess statistical significance. Bayesian analysis uses simulations to estimate probabilities and potential business impact."
    )
    st.write("---")
    display_dynamic_documentation(analysis_method)
    st.write("---")

    # ==========================================================================
    #                             BAYESIAN ANALYSIS FLOW
    # ==========================================================================
    if analysis_method == "Bayesian Analysis":
        st.header("Bayesian Analysis Inputs")

        (
            visitor_counts,
            conversion_counts,
            aovs,
            aov_cv,
            lift_prior,
            probability_winner,
            runtime_days
        ) = get_bayesian_inputs()

        st.write("")
        if st.button("Calculate Bayesian Results", type="primary"):
            if validate_inputs(visitor_counts, conversion_counts, aovs):
                st.write("---")
                try:
                    cr_control = conversion_counts[0] / visitor_counts[0] if visitor_counts[0] > 0 else 0
                    observed_uplifts = [
                        ((conversion_counts[i] / visitor_counts[i]) - cr_control) / cr_control if cr_control > 0 and visitor_counts[i] > 0 else 0.0
                        for i in range(1, len(visitor_counts))
                    ]

                    output = run_bayesian_analysis(
                        visitor_counts, conversion_counts, aovs,
                        aov_cv=aov_cv, runtime_days=runtime_days, lift_prior=lift_prior,
                    )

                    display_monte_carlo_precision(output)

                    col1, col2 = st.columns(2)
                    with col1:
                        plot_winner_probabilities_chart(output.probabilities_to_be_best)
                    with col2:
                        plot_uplift_histograms(output.uplift_distributions, observed_uplifts)
                    display_results_per_variant(
                        output.probabilities_to_be_best, observed_uplifts,
                        probability_winner, aovs, runtime_days, df=output.business_case
                    )

                except Exception as e:
                    st.error(f"An error occurred during calculation: {e}")

    # ==========================================================================
    #                           FREQUENTIST ANALYSIS FLOW
    # ==========================================================================
    elif analysis_method == "Frequentist Analysis":
        st.header("Frequentist Analysis Inputs")
        (
            visitor_counts,
            conversion_counts,
            confidence_level,
            reduction_factor,
            test_duration,
            sensitivity_mode,
            custom_prior,
            aovs,
            desired_power,
        ) = get_frequentist_inputs()
        st.write("---")
        st.session_state.tail = st.radio(
            "Select the test hypothesis (tail):",
            ('Greater', 'Less', 'Two-sided'),
            horizontal=True,
            help="'Two-sided' (A != B), 'Greater' (B > A), 'Less' (B < A)."
        )
        suggest_small_sample_analysis(visitor_counts, conversion_counts, confidence_level)
        non_inferiority_margin = st.number_input(
            "Non-inferiority margin (absolute %)",
            # FOE's compute_non_inferiority requires 0 < margin < 1; a 0%
            # margin would just be a one-sided superiority test.
            min_value=0.1, max_value=10.0, value=1.0, step=0.1,
            help="Set the acceptable negative performance margin for non-significant results."
        ) / 100
        st.write("")

        if st.button("Calculate Frequentist Results", type="primary"):
            if validate_inputs(visitor_counts, conversion_counts):
                prior = foe_risk.resolve_prior(sensitivity_mode, custom_prior)
                st.write("---")
                try:
                    with st.spinner("Analysis in progress..."):
                        test_results = calculate_frequentist_statistics(
                            visitor_counts,
                            conversion_counts,
                            confidence_level,
                            st.session_state.tail,
                            reduction_factor=reduction_factor,
                            non_inferiority_margin=non_inferiority_margin,
                            confidence_noninf=confidence_level,
                        )

                    rf = test_results['reduction_factor']

                    if rf < 1.0:
                        pct_reduced = (1 - rf) * 100
                        days_saved = calculate_time_savings(rf, test_duration)
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric(
                                "Variance Reduction",
                                f"{pct_reduced:.1f}%",
                                help="How much noise was removed relative to the binomial baseline."
                            )
                        with col2:
                            st.metric(
                                "Estimated Time Saved",
                                f"{days_saved} Days",
                                delta="Faster Significance",
                                delta_color="normal",
                            )
                        st.success(
                            f"**Variance Adjustment:** Your historical conversion rate is more stable "
                            f"than pure binomial sampling predicts (φ = {rf:.2f}). "
                            f"Confidence intervals tightened - equivalent to running the experiment "
                            f"**{days_saved} days longer** without the adjustment."
                        )

                    elif rf > 1.0:
                        pct_inflated = (rf - 1) * 100
                        st.warning(
                            f"⚠️ **Overdispersion detected (φ = {rf:.2f}):** Your historical conversion "
                            f"rate varies more than binomial theory predicts - likely due to "
                            f"campaign bursts, seasonality, or other structural noise. "
                            f"Standard errors have been inflated by {pct_inflated:.1f}% to keep "
                            f"your false positive rate honest. Consider a quieter baseline period."
                        )

                    if test_results:
                        density_col, uplift_col = st.columns(2)
                        with density_col:
                            plot_conversion_distributions(test_results, reduction_factor=rf)
                        with uplift_col:
                            plot_uplift_vs_control(test_results)
                        display_frequentist_summary(
                            test_results,
                            visitor_counts,
                            conversion_counts,
                            reduction_factor=reduction_factor,
                            prior=prior,
                            test_duration=test_duration,
                            aovs=aovs,
                            aov_cv=st.session_state.get("aov_cv", 0.0),
                            power=desired_power / 100,
                        )

                except Exception as e:
                    st.error(f"Analysis failed: {e}")


if __name__ == "__main__":
    run()
