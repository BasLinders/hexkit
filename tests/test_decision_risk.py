"""False Positive / Negative Risk: the power the risks rest on, and how a low FNDR is communicated."""

import pytest

from utility import decision_risk_copy
from utility.automation_engine import VariantData, run_frequentist_analysis
from utility.automation_ui import results as automation_results
from utility.experiment_analysis_ui import frequentist_results
from utility.experiment_analysis_ui.frequentist import calculate_frequentist_statistics


def _run(control_conv, variation_conv, visitors=2_000, planned_mde=None, power=0.80):
    return run_frequentist_analysis(
        VariantData("A", visitors, control_conv, aov=50.0),
        VariantData("B", visitors, variation_conv, aov=50.0),
        confidence_level=0.95,
        tail="Greater",
        daily_visitors=1_000,
        projection_days=30,
        power=power,
        planned_mde=planned_mde,
    )


# ---------------------------------------------------------------------------
# Power reached at the planned MDE
# ---------------------------------------------------------------------------

def test_without_mde_the_entered_power_is_used():
    risk = _run(100, 105)["decision_risk"]
    assert risk["power"] == pytest.approx(0.80)
    assert risk["planned_power"] == pytest.approx(0.80)
    assert risk["mde_relative"] is None


def test_with_mde_the_reached_power_is_used_and_planned_power_is_kept():
    # 2,000 visitors per arm at a 5% rate cannot reach 80% power for a 5% relative lift.
    risk = _run(100, 105, planned_mde=0.05)["decision_risk"]
    assert risk["power"] < 0.30
    assert risk["planned_power"] == pytest.approx(0.80)
    assert risk["mde_relative"] == pytest.approx(0.05)


@pytest.mark.parametrize("variation_conv", [80, 100, 130, 160])
def test_reached_power_does_not_depend_on_the_challenger_result(variation_conv):
    # Power at the MDE must never be observed power: changing the challenger's
    # conversions (and so the p-value) must leave it unchanged.
    baseline = _run(100, 100, planned_mde=0.10)["decision_risk"]["power"]
    assert _run(100, variation_conv, planned_mde=0.10)["decision_risk"]["power"] == pytest.approx(baseline)


def test_mde_power_unavailable_falls_back_to_planned_power():
    # A 0% control rate has no baseline to put an MDE on.
    risk = _run(0, 5, planned_mde=0.05)["decision_risk"]
    assert risk["power"] == pytest.approx(0.80)
    assert risk["mde_relative"] is None
    assert risk["mde_unavailable"] is True


def test_shortfall_warning_only_when_clearly_below_planned():
    assert decision_risk_copy.power_shortfall_warning(0.80, 0.78, 0.05) is None
    assert "only **40%**" in decision_risk_copy.power_shortfall_warning(0.80, 0.40, 0.05)


# ---------------------------------------------------------------------------
# Communication of a low FNDR
# ---------------------------------------------------------------------------

def test_low_fndr_message_credits_the_prior_not_the_test():
    message = decision_risk_copy.fndr_low_message(prior=0.10, power=0.30)
    assert "sensitive enough" not in message
    assert "10% prior" in message
    assert "missed 70% of the time" in message


def test_experiment_analysis_flat_result_gets_a_neutral_note(st_log):
    results = calculate_frequentist_statistics([2_000, 2_000], [100, 102], 95, "Greater")
    frequentist_results._render_decision_risk(
        results, 1, prior=0.10, planned_power=0.80,
        visitor_counts=[2_000, 2_000], conversion_counts=[100, 102], planned_mde=0.05,
    )
    assert not [c for c in st_log if c.method == "success"]
    assert "sensitive enough" not in st_log.texts()
    assert "only **" in st_log.texts("warning")  # power reached at the 5% MDE is far below 80%
    assert "mainly because of the 10% prior" in st_log.texts("info")


def test_experiment_analysis_without_mde_says_power_is_unchecked(st_log):
    results = calculate_frequentist_statistics([2_000, 2_000], [100, 102], 95, "Greater")
    frequentist_results._render_decision_risk(
        results, 1, prior=0.10, planned_power=0.80,
        visitor_counts=[2_000, 2_000], conversion_counts=[100, 102],
    )
    captions = st_log.texts("caption")
    assert "isn't checked against the visitors" in captions
    assert "Enter the planned MDE" in captions


def test_automation_flat_result_gets_a_neutral_note(st_log):
    automation_results._render_decision_risk(_run(100, 102))
    assert not [c for c in st_log if c.method == "success"]
    assert "mainly because of the 10% prior" in st_log.texts("info")


def test_automation_continuous_note_does_not_offer_an_mde_check(st_log):
    result = _run(100, 102)
    result["method"] = "continuous"
    automation_results._render_decision_risk(result)
    assert "Enter the planned MDE" not in st_log.texts("caption")
