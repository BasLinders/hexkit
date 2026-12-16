"""
Shared UI helpers for FOE's lift-prior widths, used by the Experiment Analysis
and Sequential Analysis pages.

The plausible-lift ranges in the labels are computed from FOE's own
get_lift_prior, so they stay in sync with the engine if its widths change.

Since FOE 3.3.0 the engine always applies a lift prior: lift_prior=None means
DEFAULT_LIFT_PRIOR, N(0, 1) on the log lift, the same as
get_lift_prior(0, "wide"). The pages therefore leave "wide" out of the width
dropdown: an unticked "custom prior" box already gives it, and a wide prior
around a non-zero expected lift barely differs from it (+5% gives
P(lift > 0) = 0.52 on its own).
"""

from typing import List, Optional, Tuple

import numpy as np

from foe.bayesian import DEFAULT_LIFT_PRIOR, LiftPrior, LiftPriorWidth, get_lift_prior

PRIOR_WIDTHS: List[LiftPriorWidth] = ["narrow", "medium"]

# Names used before FOE renamed the widths; FOE still accepts them, but a
# value stored in session state must map onto the current dropdown options.
# "wide" / "uninformative" are not options any more (see the module docstring)
# and fall back to the default.
_LEGACY_WIDTHS = {"skeptical": "narrow", "moderate": "medium", "uninformative": "wide"}

_Z_95 = 1.96


def prior_range_pct(lift_prior: LiftPrior) -> Tuple[float, float]:
    """Relative-lift range (in %) holding 95% of the prior's mass."""
    low = np.expm1(lift_prior.mean_log_lift - _Z_95 * lift_prior.std_log_lift) * 100
    high = np.expm1(lift_prior.mean_log_lift + _Z_95 * lift_prior.std_log_lift) * 100
    return float(low), float(high)


def width_label(width: str) -> str:
    """Dropdown label, e.g. 'Narrow (about -18% to +22%)' (at 0% expected lift)."""
    low, high = prior_range_pct(get_lift_prior(expected_lift_pct=0.0, skepticism=width))
    return f"{width.capitalize()} (about {low:+.0f}% to {high:+.0f}%)"


def default_prior_note() -> str:
    """One sentence on the prior applied when no custom prior is set."""
    low, high = prior_range_pct(DEFAULT_LIFT_PRIOR)
    return (
        f"Without a custom prior, a wide prior centred on 0% is applied "
        f"(about {low:+.0f}% to {high:+.0f}%): it favours neither variant and has "
        f"practically no effect on realistic lifts."
    )


def normalize_width(value: Optional[str], default: str = "narrow") -> str:
    """Maps a stored width (current or legacy name) onto PRIOR_WIDTHS."""
    value = _LEGACY_WIDTHS.get(value, value)
    return value if value in PRIOR_WIDTHS else default
