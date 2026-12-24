"""
What the analysis modules share: a variant's counts, the test-direction
options and the FOE decision-risk dict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from foe.core.models import AlternativeHypothesis
from foe.frequentist import risk as foe_risk

_TAIL_MAP = {
    "Two-sided": AlternativeHypothesis.TWO_SIDED,
    "Greater": AlternativeHypothesis.GREATER,
    "Less": AlternativeHypothesis.LESS,
}

TAILS = list(_TAIL_MAP.keys())


@dataclass
class VariantData:
    label: str
    visitors: int
    conversions: int
    aov: float = 0.0


def assess_decision_risk(
    p_value: float,
    alternative: AlternativeHypothesis,
    alpha: float,
    power: float,
    prior: float,
    planned_power: Optional[float] = None,
    mde_relative: Optional[float] = None,
) -> Optional[dict]:
    """
    FOE false-positive / false-negative risk for one comparison, as a plain
    dict (stored in session state and sent to the AI step). None when the
    p-value is not usable (e.g. nan from a degenerate fit), so the UI can
    show "insufficient data" instead.

    `power` is what the risks use: the power reached at the planned MDE
    when `mde_relative` is given, else the entered planned power. The dict
    also carries "planned_power" and "mde_relative" (None when no MDE was
    used) so the UI and the AI step can say which power the numbers rest on.
    """
    if p_value is None or not math.isfinite(p_value):
        return None
    risk = foe_risk.assess_risk(
        p_value=p_value, alternative=alternative, alpha=alpha, power=power, prior=prior,
    ).model_dump(mode="json")
    risk["planned_power"] = power if planned_power is None else planned_power
    risk["mde_relative"] = mde_relative
    return risk
