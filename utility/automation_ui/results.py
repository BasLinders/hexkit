"""Step 3 — Review results."""

import math

import pandas as pd
import streamlit as st

from utility import decision_risk_copy

from utility.automation_engine import (
    MONETARY_METHOD_NOTES,
    MONETARY_METHOD_GUIDANCE,
    build_airtable_payload,
)


def _fmt_money(x: float) -> str:
    return "Unbounded" if math.isinf(x) else f"€{x:,.0f}"


# Risk flags the continuous block already explains in its own words.
HANDLED_RISK_FLAGS = {"orders_not_clustered", "relative_interval_unbounded"}


def mean_comparison_caption(mc: dict) -> str:
    """One line for the continuous result's MeanComparison (lognormal or ratio test)."""
    if math.isinf(mc["ratio_ci_low"]) or math.isinf(mc["ratio_ci_high"]):
        ratio_ci = "CI unbounded: the control's value is too imprecise to bound a ratio"
    else:
        ratio_ci = f"CI {mc['ratio_ci_low']:.3f} to {mc['ratio_ci_high']:.3f}"
    level = f"{mc['confidence_level']:.0%}"
    if mc.get("method") == "delta":
        return (
            f"Ratio of totals: {mc['variant']} vs {mc['control']}, revenue per order "
            f"€{mc['mean_variant']:,.2f} vs €{mc['mean_control']:,.2f}, ratio "
            f"{mc['ratio']:.3f} ({level} {ratio_ci}, Fieller). Orders grouped by buyer."
        )
    return (
        f"Lognormal test of means: {mc['variant']} vs {mc['control']}, mean "
        f"€{mc['mean_variant']:,.2f} vs €{mc['mean_control']:,.2f}, ratio "
        f"{mc['ratio']:.3f} ({level} {ratio_ci}). Means estimated under the lognormal model."
    )


# Above this, a risk gets a warning instead of a success message.
_RISK_WARNING_THRESHOLD = 0.20


def _render_decision_risk(result: dict):
    """
    FPR / FNDR block for one frequentist or continuous result, mirroring the
    Experiment Analysis page: FPR (+ FPR at the observed p-value) for a
    significant result, FNDR otherwise. The warning is based on the FPR at
    the observed p-value, since the standard FPR is the same for every
    significant result at a given prior and power. A low FNDR gets a neutral
    note, not a success message: it mostly reflects a low prior.
    """
    risk = result.get("decision_risk")
    if not risk:
        st.info(
            "Not enough data to estimate the False Positive / Negative Risk "
            "(the difference has no measurable variance)."
        )
        return

    power = risk["power"]
    planned_power = risk.get("planned_power", power)
    mde = risk.get("mde_relative")
    if mde is not None:
        shortfall = decision_risk_copy.power_shortfall_warning(planned_power, power, mde)
        if shortfall:
            st.warning(shortfall)
    elif risk.get("mde_unavailable"):
        st.info(
            "Couldn't compute the power reached at the planned MDE (for example, a control rate of 0% "
            "or 100%), so the planned power is used."
        )

    assumptions = f"prior {risk['prior']:.0%}, power {power:.0%}"
    if result["is_significant"]:
        fpr_at_p = risk.get("fpr_at_p")
        c1, c2 = st.columns(2)
        c1.metric(
            "False Positive Risk",
            f"{risk['fpr']:.1%}",
            help=f"Chance a significant result is a false positive, given your {assumptions}. "
                 "The same for every significant result at these settings.",
        )
        if fpr_at_p is not None:
            c2.metric(
                "False Positive Risk at observed p-value",
                f"{fpr_at_p:.1%}",
                help=f"Same {assumptions}, but uses this test's exact p-value, so it weighs how strong the evidence is.",
            )
            if fpr_at_p > _RISK_WARNING_THRESHOLD:
                st.warning(
                    f"With a {risk['prior']:.0%} prior and {power:.0%} power, there's a {fpr_at_p:.1%} "
                    "chance this result is a false positive, given its p-value. Consider replication before acting."
                )
            else:
                st.success(f"False Positive Risk at the observed p-value is low at {fpr_at_p:.1%}.")
    else:
        fndr = risk["fndr"]
        st.metric(
            "False Negative Discovery Rate",
            f"{fndr:.1%}",
            help=decision_risk_copy.fndr_help(risk["prior"], power),
        )
        if fndr > _RISK_WARNING_THRESHOLD:
            st.warning(
                f"With a {risk['prior']:.0%} prior and {power:.0%} power, there's a {fndr:.1%} "
                "chance a real effect was missed. Power may be insufficient."
            )
        else:
            st.info(decision_risk_copy.fndr_low_message(risk["prior"], power))

    st.caption(
        decision_risk_copy.power_basis_note(
            power, planned_power, mde,
            # The power check at a planned MDE exists for conversion rates only.
            can_check=result.get("method") == "frequentist",
        )
        + " " + decision_risk_copy.MDE_ASSUMPTION_NOTE
    )


def _render_two_part(tp: dict | None) -> None:
    """Conversion and spend per buyer, from FOE's two-part breakdown (a dict).

    Shown only for mostly-zero per-visitor data. Context for the test of
    means; it never names a winner.
    """
    if not tp:
        return

    def verdict(sig, p):
        if sig is None or p is None:
            return "could not be tested"
        return f"p = {p:.4f} ({'differs' if sig else 'does not differ significantly'})"

    rates = ", ".join(f"{k}: {v:.2%}" for k, v in tp["conversion_rates"].items())
    means = ", ".join(f"{k}: €{v:,.2f}" for k, v in tp["spend_means"].items())
    spend_stat = (
        f"{tp['spend_test_statistic_name']} = {tp['spend_statistic']:.4f}, "
        if tp.get("spend_statistic") is not None else ""
    )
    st.caption(
        f"Two-part breakdown ({tp['zero_share']:.0%} of visitors have no revenue). "
        f"Conversion ({rates}): {tp['conversion_test_name']}, "
        f"χ² = {tp['conversion_statistic']:.4f}, "
        f"{verdict(tp['conversion_is_significant'], tp['conversion_p_value'])}. "
        f"Spend per buyer ({means}): {tp['spend_test_name']}, {spend_stat}"
        f"{verdict(tp.get('spend_is_significant'), tp.get('spend_p_value'))}. "
        "This shows where a difference comes from; it never names a winner."
    )


def _render_monetary_notes(method: str):
    notes = MONETARY_METHOD_NOTES.get(method)
    if not notes:
        return
    with st.expander(f"Pros & cons of {method.capitalize()}'s monetary estimate"):
        st.markdown("**Pros**")
        for point in notes["pros"]:
            st.markdown(f"- {point}")
        st.markdown("**Cons**")
        for point in notes["cons"]:
            st.markdown(f"- {point}")


def render_stage_results():
    results = st.session_state.get("auto_results")
    control = st.session_state.get("auto_control")
    variation = st.session_state.get("auto_variation")
    if not results:
        st.session_state["auto_stage"] = 2
        st.rerun()
        return

    st.subheader("Step 3 — Review results")

    freq = results.get("frequentist")
    bayes = results.get("bayesian")
    cont = results.get("continuous")
    pretest = results.get("pretest")

    # Which method's effect_on_revenue actually feeds the shared Airtable
    # field — decided back in Step 2 (see the radio there), surfaced again
    # here per-method so it's never ambiguous which number is really used,
    # even if the three methods' monetary estimates disagree substantially.
    revenue_source = st.session_state.get("auto_revenue_source", "frequentist")

    def revenue_tag(method: str) -> str:
        return " 💰 *(used for shared 'effect on revenue')*" if revenue_source == method else ""

    active_monetary_methods = [m for m in ("frequentist", "bayesian", "continuous") if results.get(m)]
    if len(active_monetary_methods) > 1:
        st.info(f"💡 {MONETARY_METHOD_GUIDANCE}", icon="💡")

    if freq:
        _render_frequentist(freq, revenue_tag("frequentist"))
    if bayes:
        _render_bayesian(bayes, revenue_tag("bayesian"))
    if cont:
        _render_continuous(cont, revenue_tag("continuous"))
    if pretest:
        _render_pretest(pretest)

    start_dt = st.session_state.get("start_date")
    end_dt = st.session_state.get("end_date")
    payload = build_airtable_payload(
        control, variation, freq, bayes, cont, revenue_source=revenue_source,
        start_date=str(start_dt) if start_dt else None,
        end_date=str(end_dt) if end_dt else None,
        pretest_result=pretest,
    )
    st.session_state["auto_payload"] = payload

    st.markdown("**Result summary**")
    st.caption(
        f"💰 'effect_on_revenue' below is sourced from **{revenue_source.capitalize()}** "
        "— change the source in Step 2 if that's not what you expected. "
        "Airtable field names are chosen in the next step, based on the base/table you send to."
    )
    st.json(payload)

    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back to configuration"):
            st.session_state["auto_stage"] = 2
            st.rerun()
    with col_next:
        if st.button("Continue to conclusion →", type="primary"):
            st.session_state["auto_stage"] = 4
            st.rerun()


def _render_frequentist(freq: dict, revenue_tag: str):
    st.markdown(f"### Frequentist{revenue_tag}")
    c1, c2, c3 = st.columns(3)
    c1.metric("P-value", f"{freq['p_value']:.4f}")
    c2.metric("Significant?", "Yes" if freq["is_significant"] else "No")
    c3.metric("Uplift", f"{freq['uplift']:+.2%}")
    ci_low, ci_high = freq["effect_on_revenue_ci"]
    st.metric(
        f"Effect on revenue ({freq['projection_days']}d)",
        _fmt_money(freq["effect_on_revenue"]),
        help=f"CI: {_fmt_money(ci_low)} to {_fmt_money(ci_high)}",
    )
    st.caption(freq["conclusion"])
    if freq.get("monetary_conclusion"):
        st.caption(freq["monetary_conclusion"])
    _render_decision_risk(freq)
    _render_monetary_notes("frequentist")
    st.divider()


def _render_bayesian(bayes: dict, revenue_tag: str):
    st.markdown(f"### Bayesian{revenue_tag}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability to beat control", f"{bayes['probability_pct']:.1f}%")
    c2.metric("Probability to be best", f"{bayes['prob_being_best']:.1%}")
    c3.metric(
        f"Effect on revenue ({bayes['projection_days']}d)",
        _fmt_money(bayes["effect_on_revenue"]),
        help=(
            f"Expected uplift {_fmt_money(bayes['expected_revenue_uplift'])} / "
            f"expected risk {_fmt_money(bayes['expected_revenue_risk'])}"
        ),
    )
    st.caption(bayes["conclusion"])
    if bayes.get("monetary_conclusion"):
        st.caption(bayes["monetary_conclusion"])
    _render_monetary_notes("bayesian")
    st.divider()


def _render_continuous(cont: dict, revenue_tag: str):
    mode_label = "RPV" if cont.get("mode", "rpv") == "rpv" else "RPT"
    st.markdown(f"### Continuous ({mode_label}){revenue_tag}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Test used", cont["test_name"], help=cont.get("test_reason"))
    c2.metric("P-value (test of means)", f"{cont['p_value']:.4f}")
    c3.metric("Significant?", "Yes" if cont["is_significant"] else "No")
    if cont.get("route_note"):
        st.caption(cont["route_note"])
    mc = cont.get("mean_comparison")
    if mc:
        st.caption(mean_comparison_caption(mc))
    if cont.get("heavy_tail_note"):
        st.warning(cont["heavy_tail_note"])
    if cont.get("orders_note"):
        st.warning(cont["orders_note"])
    other_flags = [f for f in cont.get("risk_flags", []) if f not in HANDLED_RISK_FLAGS]
    if other_flags:
        st.caption(f"FOE risk flags: {', '.join(other_flags)}.")
    if cont.get("distribution_test_name") and cont.get("distribution_p_value") is not None:
        differ = "differ" if cont.get("distribution_is_significant") else "do not differ significantly"
        st.caption(
            f"Distribution test (secondary): {cont['distribution_test_name']}, "
            f"p = {cont['distribution_p_value']:.4f} — the revenue distributions {differ} "
            "in shape or spread. This never names a winner."
        )
        if cont.get("distribution_is_significant") and not cont["is_significant"]:
            st.warning(
                "The revenue distributions differ in shape or spread, but the means do "
                "not differ significantly: no variant changes the average, so there is "
                "no winner."
            )
    _render_two_part(cont.get("two_part"))
    if cont.get("gof_p_values"):
        fit = ", ".join(f"{k}: p = {v:.4f}" for k, v in cont["gof_p_values"].items())
        st.caption(f"Gamma goodness of fit (Kolmogorov-Smirnov): {fit}")
    for warning in cont.get("warnings", []):
        st.warning(warning)
    ci_low, ci_high = cont["effect_on_revenue_ci"]
    ci_source = {
        "lognormal": " (from the lognormal test's interval)",
        "delta": " (normal approximation, delta method)",
    }.get(cont.get("interval_method"), "")
    st.metric(
        f"Effect on revenue ({cont['projection_days']}d)",
        _fmt_money(cont["effect_on_revenue"]),
        help=f"CI{ci_source}: {_fmt_money(ci_low)} to {_fmt_money(ci_high)}",
    )
    st.caption(cont["conclusion"])
    if cont.get("monetary_conclusion"):
        st.caption(cont["monetary_conclusion"])
    _render_decision_risk(cont)
    if cont.get("winsorize_info"):
        wi = cont["winsorize_info"]
        if wi["lower_cap"] is not None:
            st.caption(
                f"Winsorized ({wi['method']}): capped at {wi['description']} "
                f"— bounds {wi['lower_cap']:.2f} to {wi['upper_cap']:.2f}."
            )
        else:
            st.caption(f"Winsorizing requested but not applied: {wi['description']}.")
    _render_monetary_notes("continuous")
    st.divider()


def _render_pretest(pretest: dict):
    st.markdown("### Pre-Test Analysis")
    if pretest.get("seasonal"):
        st.caption(
            f"Baseline: {pretest['kpi']} · {pretest['weeks_used']} week(s) of daily "
            f"history · seasonal (Prophet) forecast. {pretest.get('forecast_summary', '')}"
        )
    else:
        st.caption(
            f"Baseline: {pretest['kpi']} · {pretest['weeks_used']} week(s) · "
            f"{pretest['weekly_visitors']:,.0f} visitors/week, "
            f"{pretest['weekly_conversions']:,.1f} conversions/week."
        )
    if pretest["table"]:
        mde_df = pd.DataFrame(pretest["table"])
        st.dataframe(mde_df, use_container_width=True)
    st.caption(pretest["conclusion"])
    st.divider()
