"""
Frequentist (z-test) and Bayesian analysis of a control/variation pair of
(visitors, conversions, AOV).
"""
from __future__ import annotations

import math
from typing import Literal, Optional

from foe.core.models import BusinessCaseInput, ExperimentInput
from foe.frequentist import FrequentistEngine
from foe.frequentist import risk as foe_risk
from foe.bayesian import BayesianEngine

from utility.decision_risk_copy import power_at_planned_mde

from .common import _TAIL_MAP, VariantData, assess_decision_risk


def run_frequentist_analysis(
    control: VariantData,
    variation: VariantData,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    daily_visitors: float,
    projection_days: int,
    aov_cv: float = 0.0,
    power: float = 0.80,
    prior: float = foe_risk.DEFAULT_PRIOR,
    planned_mde: Optional[float] = None,
) -> dict:
    """
    Runs the FOE FrequentistEngine (z-test) on a single control/variation pair.

    `power` is the planned power. With a `planned_mde` (relative, fixed before
    the test), the risks use the power reached at that MDE with the visitors
    collected instead: computed from the sample sizes and the control rate
    only, never from the observed difference or the p-value.
    """
    alternative = _TAIL_MAP[tail]
    alpha = 1.0 - confidence_level

    data = ExperimentInput(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        alternative=alternative,
        confidence_level=confidence_level,
        labels=[control.label, variation.label],
    )
    result = FrequentistEngine().run_synthesis(data)[0]

    p_ctrl = control.conversions / control.visitors
    p_var = variation.conversions / variation.visitors
    se_ctrl = math.sqrt(p_ctrl * (1 - p_ctrl) / control.visitors)
    se_var = math.sqrt(p_var * (1 - p_var) / variation.visitors)
    se_aov_ctrl = (control.aov * aov_cv) / math.sqrt(control.conversions) if aov_cv > 0 and control.conversions > 0 else 0.0
    se_aov_var = (variation.aov * aov_cv) / math.sqrt(variation.conversions) if aov_cv > 0 and variation.conversions > 0 else 0.0

    monetary = FrequentistEngine.estimate_monetary_impact_per_variant(
        p_ctrl=p_ctrl, se_ctrl=se_ctrl, aov_ctrl=control.aov,
        p_chal=p_var, se_chal=se_var, aov_chal=variation.aov,
        daily_visitors=daily_visitors,
        alpha=alpha,
        alternative=alternative,
        projection_period=projection_days,
        se_aov_ctrl=se_aov_ctrl,
        se_aov_chal=se_aov_var,
    )

    monetary_conclusion = FrequentistEngine.generate_monetary_conclusion(
        variant_name=variation.label,
        monetary_result=monetary,
        is_significant=result.is_significant,
        alternative=alternative,
    )

    # Zero variance in the difference (e.g. 0 conversions in both arms): the
    # data carry no information about the effect, so no risk is reported.
    reached_power = (
        power_at_planned_mde(
            control_visitors=control.visitors,
            control_conversions=control.conversions,
            challenger_visitors=variation.visitors,
            mde_relative=planned_mde,
            alpha=alpha,
            alternative=alternative,
        )
        if planned_mde else None
    )
    risk_power, risk_mde = (
        # FOE's risk formulas need power strictly between 0 and 1.
        (min(max(reached_power, 1e-6), 1 - 1e-6), planned_mde)
        if reached_power is not None else (power, None)
    )
    decision_risk = (
        None if se_ctrl == 0 and se_var == 0
        else assess_decision_risk(
            result.p_value, alternative, alpha, risk_power, prior,
            planned_power=power, mde_relative=risk_mde,
        )
    )
    if decision_risk and planned_mde and risk_mde is None:
        # An MDE was entered but power at it couldn't be computed (e.g. a
        # control rate of 0% or 100%): the planned power is used instead.
        decision_risk["mde_unavailable"] = True

    return {
        "method": "frequentist",
        "p_value": result.p_value,
        "is_significant": result.is_significant,
        "uplift": result.uplift,
        "ci_diff": result.ci_diff,
        "conclusion": result.conclusion,
        "monetary_conclusion": monetary_conclusion,
        "effect_on_revenue": monetary["point_estimate"],
        "effect_on_revenue_ci": (monetary["ci_low"], monetary["ci_high"]),
        "projection_days": projection_days,
        "decision_risk": decision_risk,
    }


def run_bayesian_analysis(
    control: VariantData,
    variation: VariantData,
    runtime_days: int,
    projection_days: int,
    n_samples: int = 100_000,
    aov_cv: float = 0.5,
) -> dict:
    """
    Runs the FOE BayesianEngine (Beta-Binomial Monte Carlo) on a control/variation pair.

    No lift prior is passed, so FOE applies DEFAULT_LIFT_PRIOR, N(0, 1) on the
    log lift (get_lift_prior(0, "wide")). Since FOE 3.3.0 that is applied as
    importance weights rather than meaning "no prior", so the figures differ
    slightly from FOE 3.2.0's plain Beta-Binomial posterior.

    aov_cv is the same "AOV variability (CV)" the UI collects for Frequentist,
    passed through to BayesianEngine.run_monetary_projection instead of letting
    it fall back to its 0.5 default. Both methods now treat it the same way: as
    uncertainty in each arm's mean AOV, SD = AOV * cv / sqrt(conversions)
    (Frequentist as an estimation SE, Bayesian by sampling each arm's mean AOV
    from a log-normal with that SD).
    """
    data = ExperimentInput(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        labels=[control.label, variation.label],
    )
    engine = BayesianEngine()
    prob_result = engine.run_probability_analysis(data, n_samples=n_samples)[0]

    # A missing AOV (VariantData.aov is 0.0 when a variant has no conversions
    # yet) is passed as 0.0: FOE's _sample_aov returns zeros for a
    # non-positive AOV, so that arm simply contributes no revenue.
    biz_case = BusinessCaseInput(
        aovs={
            control.label: control.aov or 0.0,
            variation.label: variation.aov or 0.0,
        },
        runtime_days=runtime_days,
        projection_period=projection_days,
    )
    monetary = engine.run_monetary_projection(
        visitors=[control.visitors, variation.visitors],
        conversions=[control.conversions, variation.conversions],
        biz_case=biz_case,
        variant_labels=[control.label, variation.label],
        aov_cv=aov_cv,
        n_simulations=n_samples,
    )[0]

    return {
        "method": "bayesian",
        "probability_pct": prob_result.prob_beat_control * 100,
        "prob_being_best": prob_result.prob_being_best,
        "expected_uplift": prob_result.expected_uplift,
        "expected_loss": prob_result.expected_loss,
        "conclusion": prob_result.conclusion,
        # generate_bayesian_conclusion's output, already computed inside
        # run_monetary_projection (Strong Winner / Clear Loser / Asymmetric
        # Bet / Inconclusive framing) — prob_result.conclusion above is
        # probability-only and never mentions money at all.
        "monetary_conclusion": monetary["conclusion"],
        "effect_on_revenue": monetary["expected_total_contribution"],
        "expected_revenue_uplift": monetary["expected_uplift"],
        "expected_revenue_risk": monetary["expected_risk"],
        "projection_days": projection_days,
    }
