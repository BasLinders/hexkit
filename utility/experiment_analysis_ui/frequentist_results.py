"""The Frequentist results summary, per challenger."""

import math
import string

import streamlit as st

from foe.frequentist import FrequentistEngine
from foe.frequentist import risk as foe_risk

from utility import decision_risk_copy
from utility.small_sample import BOSCHLOO_MAX_PER_ARM

from .frequentist import _TAIL_TO_ALTERNATIVE, calculate_frequentist_statistics
from .frequentist_charts import display_ci_chart, plot_conversion_distributions, plot_uplift_vs_control
from .inputs import get_frequentist_inputs, validate_inputs
from .variance_reduction import calculate_time_savings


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
    planned_mde=None,
):
    if not results:
        st.error("Calculation results are missing, cannot display summary.")
        return

    num_variants = results['num_variants']
    alphabet = string.ascii_uppercase

    _render_validity_checks(results)
    _render_safety_net_note(reduction_factor)

    for i in range(1, num_variants):
        challenger_index_in_lists = i - 1

        st.write(f"### Test results for {alphabet[i]} vs {alphabet[0]}")

        synthesis_warning = results['synthesis_warnings'][challenger_index_in_lists]
        if synthesis_warning:
            st.warning(synthesis_warning)

        _render_rate_metrics(results, i)

        st.write("#### Confidence Interval Comparison")
        fig = display_ci_chart(results, i, alphabet)
        st.altair_chart(fig, width='stretch')
        st.write("")

        _render_verdict(results, i)

        _render_decision_risk(
            results, i, prior, power, visitor_counts, conversion_counts, planned_mde,
        )

        _render_business_case(
            results, i, visitor_counts, conversion_counts, test_duration, aovs, aov_cv,
        )


def _render_validity_checks(results) -> None:
    """SRM check, the Šidák note for 3+ variants, and the summary heading."""
    num_variants = results['num_variants']
    srm_mismatch = results['srm_mismatch']
    alpha_unadjusted = results['alpha']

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


def _render_safety_net_note(reduction_factor) -> None:
    """Says how the overdispersion correction changed the standard errors, if at all."""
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


def _render_rate_metrics(results, i) -> None:
    """Control and challenger conversion rates, and the uplift with its CI."""
    num_variants = results['num_variants']
    conversion_rates = results['conversion_rates']
    alphabet = string.ascii_uppercase
    control_ci = results['confidence_intervals'][0]
    challenger_ci = results['confidence_intervals'][i]
    ci_difference = results['confidence_intervals_diff'][i - 1]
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


def _render_verdict(results, i) -> None:
    """Winner / loss averted, or for a non-significant result the non-inferiority test."""
    is_significant = results['is_significant']
    p_values = results['p_values']
    conversion_rates = results['conversion_rates']
    tail = results['tail']
    non_inferiority = results['non_inferiority']
    alphabet = string.ascii_uppercase
    challenger_index_in_lists = i - 1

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


def _resolve_risk_power(results, i, planned_power, visitor_counts, conversion_counts, planned_mde):
    """
    The power the risks use: the power reached at the planned MDE with the
    visitors collected, when an MDE was entered and it can be computed; the
    entered planned power otherwise. Returns (power, mde_used). Never uses
    the observed difference or the p-value.
    """
    if planned_mde is None:
        return planned_power, None
    reached = decision_risk_copy.power_at_planned_mde(
        control_visitors=visitor_counts[0],
        control_conversions=conversion_counts[0],
        challenger_visitors=visitor_counts[i],
        mde_relative=planned_mde,
        alpha=results['sidak_alpha'],
        alternative=_TAIL_TO_ALTERNATIVE[results['tail']],
        reduction_factor=results['reduction_factor'],
    )
    if reached is None:
        st.info(
            "Couldn't compute the power reached at the planned MDE (for example, a control rate of 0% "
            "or 100%), so the planned power you entered is used."
        )
        return planned_power, None
    # FOE's risk formulas need power strictly between 0 and 1.
    return min(max(reached, 1e-6), 1 - 1e-6), planned_mde


def _render_decision_risk(
    results, i, prior, planned_power, visitor_counts, conversion_counts, planned_mde=None,
) -> None:
    """False Positive Risk for a significant result, False Negative Discovery Rate otherwise."""
    is_significant = results['is_significant']
    p_values = results['p_values']
    insufficient_data = results['insufficient_data']
    tail = results['tail']
    alphabet = string.ascii_uppercase
    challenger_index_in_lists = i - 1

    st.write("#### False Positive / Negative Risk")
    if insufficient_data[challenger_index_in_lists]:
        st.info(
            "Not enough data to estimate the False Positive / Negative Risk: "
            f"the difference between {alphabet[i]} and {alphabet[0]} has no measurable variance "
            "(for example, 0 conversions in both variants)."
        )
        return

    power, mde_used = _resolve_risk_power(
        results, i, planned_power, visitor_counts, conversion_counts, planned_mde,
    )
    if mde_used is not None:
        shortfall = decision_risk_copy.power_shortfall_warning(planned_power, power, mde_used)
        if shortfall:
            st.warning(shortfall)
    assumptions = f" (prior {prior:.0%}, power {power:.0%})"
    fpr_alpha = results['sidak_alpha']

    if tail == 'Greater':
        fpr_label = "False Positive Risk"
        fpr_help = "Probability this apparent improvement is a false positive, given your prior and power" + assumptions + "."
        fpr_warning_suffix = "Consider replication before acting."
        fndr_label = "False Negative Discovery Rate"
        fndr_missed = "a real improvement was missed"
        fndr_warning_suffix = "Power may be insufficient to detect a real improvement."
    elif tail == 'Less':
        fpr_label = "False Positive Risk (Harm Detection)"
        fpr_help = "Probability this apparent harm is a false positive, given your prior and power" + assumptions + "."
        fpr_warning_suffix = "Review before concluding the variant is worse."
        fndr_label = "False Negative Discovery Rate (Missed Harm)"
        fndr_missed = "real harm was missed"
        fndr_warning_suffix = "Power may be insufficient to detect real harm."
    else:
        fpr_label = "False Positive Risk"
        fpr_help = "Probability this detected difference (in either direction) is a false positive, given your prior and power" + assumptions + "."
        fpr_warning_suffix = "Direction is uncertain: Treat with caution before acting."
        fndr_label = "False Negative Discovery Rate"
        fndr_missed = "a real difference in either direction was missed"
        fndr_warning_suffix = "Power may be insufficient to detect a real difference in either direction."

    if is_significant[challenger_index_in_lists]:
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
        st.metric(
            label=fndr_label,
            value=f"{fndr:.1%}",
            help=decision_risk_copy.fndr_help(prior, power, fndr_missed),
        )
        if fndr > 0.20:
            st.warning(f"With a {prior:.0%} prior and {power:.0%} power, there's a {fndr:.1%} chance a real effect was missed. {fndr_warning_suffix}")
        else:
            st.info(decision_risk_copy.fndr_low_message(prior, power))

    st.caption(
        decision_risk_copy.power_basis_note(power, planned_power, mde_used)
        + " " + decision_risk_copy.MDE_ASSUMPTION_NOTE
    )


def _render_business_case(results, i, visitor_counts, conversion_counts, test_duration, aovs, aov_cv) -> None:
    """The deterministic monetary projection, when AOVs and a test duration are given."""
    is_significant = results['is_significant']
    conversion_rates = results['conversion_rates']
    tail = results['tail']
    alphabet = string.ascii_uppercase
    challenger_index_in_lists = i - 1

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


def render_frequentist_analysis():
    """The Frequentist flow: inputs, then results once Calculate is clicked."""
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
        planned_mde,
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

    if not st.button("Calculate Frequentist Results", type="primary"):
        return
    if not validate_inputs(visitor_counts, conversion_counts):
        return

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
        _render_variance_outcome(rf, test_duration)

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
                planned_mde=planned_mde,
            )

    except Exception as e:
        st.error(f"Analysis failed: {e}")


def _render_variance_outcome(rf, test_duration) -> None:
    """What the overdispersion correction did: time saved, or noise accounted for."""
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
