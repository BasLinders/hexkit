"""
Notes on FOE continuous-metric results that Hexkit shows next to them.

Shared by pages/user_level_analysis.py and the Automation page, without
Streamlit, so both say the same thing.
"""

from __future__ import annotations

import pandas as pd

LOGNORMAL_TEST = "Lognormal test of means"
GAMMA_TESTS = ("Gamma GLM (Welch test of means)", "Two-Part Hurdle (Welch test of means)")

# FOE (docs/risk-flags.md, "What no flag can catch") advises treating a
# significant revenue mean as provisional with few buyers per variant (tens)
# or variants of unequal size. Hexkit's thresholds for "few" and "unequal":
HEAVY_TAIL_MIN_POSITIVE = 100   # fewer positive values in any variant
HEAVY_TAIL_SIZE_RATIO = 2.0     # largest / smallest variant row count
RISK_FLAGS_URL = ("https://github.com/BasLinders/first-order-engine/blob/v3.2.0/"
                  "docs/risk-flags.md#what-no-flag-can-catch-heavy-tails-in-tests-of-means")


def heavy_tail_note(result, df: pd.DataFrame, kpi: str,
                    group_col: str = "experience_variant_label") -> str | None:
    """FOE's measured false-positive rate for this route, or None when no note applies.

    Only for a significant test of means on skewed data (Gamma route,
    lognormal test, or Welch's ANOVA on non-normal data) whose variants are
    small or unequal in size. Normal data and count KPIs get no note.

    ``df`` is the data the test ran on: variant sizes come from
    ``result.summary_stats``, positive values per variant from ``df[kpi]``.
    """
    if not result.is_significant:
        return None
    if result.test_name in GAMMA_TESTS:
        rate = ("FOE measured up to 31% false positives with 12-row variants, and per "
                "visitor 12.7% at 2,000 and 500 visitors (nominal 5%)")
    elif result.test_name == LOGNORMAL_TEST:
        rate = ("FOE measured up to 7.1% false positives on lognormal data with 12-row "
                "variants, and up to 5.9% per visitor (nominal 5%)")
    elif result.test_name == "Welch's ANOVA" and result.is_normal is False:
        rate = ("on heavy-tailed data that are not lognormal, FOE measured up to 14% "
                "false positives (nominal 5%)")
    else:
        return None

    labels = [str(row[group_col]) for row in result.summary_stats]
    sizes = [row["count"] for row in result.summary_stats]
    values = pd.to_numeric(df[kpi], errors="coerce")
    positive = values[values > 0].groupby(df[group_col].astype(str)).size()
    min_positive = int(positive.reindex(labels, fill_value=0).min())
    size_ratio = max(sizes) / min(sizes) if min(sizes) > 0 else float("inf")

    reasons = []
    if min_positive < HEAVY_TAIL_MIN_POSITIVE:
        reasons.append(f"a variant has only {min_positive:,} positive values")
    if size_ratio >= HEAVY_TAIL_SIZE_RATIO:
        reasons.append(f"the variants differ in size ({size_ratio:.1f} : 1)")
    if not reasons:
        return None
    return (
        f"**Treat this significant result as provisional:** {' and '.join(reasons)}. "
        "On heavy-tailed values (revenue, order value) a test of means rejects too often "
        "when variants are small or unequal, because the rare large values that make up "
        "much of a mean are mostly not in the sample, and nothing in the data shows it. "
        f"For this route, {rate}. Plan variants of similar size and more buyers per "
        f"variant to confirm. [FOE risk flags]({RISK_FLAGS_URL})"
    )
