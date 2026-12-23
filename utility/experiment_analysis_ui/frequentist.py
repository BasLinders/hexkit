"""Frequentist statistics: FOE's test of the difference, SRM and non-inferiority."""

import math
from typing import Any, Dict

import numpy as np
from scipy.stats import norm

from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist import FrequentistEngine, apply_sidak, compute_non_inferiority
from foe.srm import SRMEngine

_TAIL_TO_ALTERNATIVE = {
    "Greater": AlternativeHypothesis.GREATER,
    "Less": AlternativeHypothesis.LESS,
    "Two-sided": AlternativeHypothesis.TWO_SIDED,
}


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
