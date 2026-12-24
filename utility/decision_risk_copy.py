"""
Shared pieces for the False Positive / Negative Risk blocks on the
Experiment Analysis page and in the Automation flow: the power check
against a planned MDE, and the copy that explains what the numbers rest on.

Power here is always evaluated at an effect size fixed before the test
(the planned MDE), using only the sample sizes and the control rate. It is
never evaluated at the observed difference: "observed power" is a function
of the p-value and would make the risks circular (see foe.frequentist.power).
"""

from typing import Optional

from foe.core.models import AlternativeHypothesis
from foe.frequentist.power import calculate_analytical_power

# Power reached this many points below the entered planned power triggers
# a warning.
POWER_SHORTFALL_TOLERANCE = 0.05

MDE_ASSUMPTION_NOTE = (
    "Both risks assume that any real effect is exactly the size the test was planned for "
    "(the MDE). Real effects are often smaller than that, which makes both risks higher "
    "than shown."
)


def power_at_planned_mde(
    control_visitors: int,
    control_conversions: int,
    challenger_visitors: int,
    mde_relative: float,
    alpha: float,
    alternative: AlternativeHypothesis,
    reduction_factor: float = 1.0,
) -> Optional[float]:
    """
    Power to detect the planned relative MDE with the visitors the test
    actually collected, at the per-comparison alpha used for the decision.

    Uses the observed control rate as the baseline (the control is not
    subject to the winner's curse) and never the challenger's result or the
    p-value. Returns None when it can't be computed (no visitors, a control
    rate of 0% or 100%, or an MDE that pushes the rate outside 0-100%).
    """
    if control_visitors <= 0 or challenger_visitors <= 0 or mde_relative <= 0:
        return None
    try:
        return calculate_analytical_power(
            baseline_rate=control_conversions / control_visitors,
            n_ctrl=control_visitors,
            n_chal=challenger_visitors,
            mde_relative=mde_relative,
            alpha=alpha,
            alternative=alternative,
            reduction_factor=reduction_factor,
        )
    except ValueError:
        return None


def power_shortfall_warning(planned_power: float, reached_power: float, mde_relative: float) -> Optional[str]:
    """Warning text when the power reached is clearly below the entered planned power, else None."""
    if reached_power >= planned_power - POWER_SHORTFALL_TOLERANCE:
        return None
    return (
        f"With the visitors collected so far, this test has only **{reached_power:.0%}** power to detect "
        f"a {mde_relative:.1%} relative effect, not the {planned_power:.0%} you entered. "
        "The risks below use the power actually reached."
    )


def power_basis_note(
    power: float, planned_power: float, mde_relative: Optional[float], can_check: bool = True,
) -> str:
    """One line saying which power the risks use and what it means for sensitivity."""
    if mde_relative is None:
        return (
            f"Uses the planned power you entered ({power:.0%}). It isn't checked against the visitors "
            "collected: if the test stopped short of its planned sample, the real power is lower and "
            "both risks are understated."
            + (" Enter the planned MDE to check it." if can_check else "")
        )
    return (
        f"Uses the power reached at your {mde_relative:.1%} planned MDE with the visitors collected "
        f"({power:.0%}; planned: {planned_power:.0%}). An effect of that size would be missed "
        f"{1 - power:.0%} of the time."
    )


def fndr_help(prior: float, power: float, missed: str = "a real effect was missed") -> str:
    """Tooltip for the FNDR metric."""
    return (
        f"Probability {missed}, given prior {prior:.0%} and power {power:.0%}. It does not use this "
        "test's data: every non-significant result at these settings gets the same number. "
        "A low prior alone makes it low."
    )


def fndr_low_message(prior: float, power: float) -> str:
    """
    Shown when the FNDR is under the warning threshold. Deliberately not a
    "test was sensitive enough" message: a low FNDR mostly reflects a low
    prior, not the test's sensitivity.
    """
    return (
        f"False Negative Discovery Rate is low mainly because of the {prior:.0%} prior: when few tests "
        f"have a real effect, few can be missed. It says little about this test's sensitivity: at "
        f"{power:.0%} power, an effect of the planned size would still be missed {1 - power:.0%} of the time."
    )
