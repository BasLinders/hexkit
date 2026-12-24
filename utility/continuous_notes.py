"""
Notes on FOE continuous-metric results that Hexkit shows next to them.

Shared by the User Level Analysis page (utility/user_level_analysis_ui/) and
the Automation page, without Streamlit, so both say the same thing.
"""

from __future__ import annotations

import pandas as pd

LOGNORMAL_TEST = "Lognormal test of means"
# FOE 3.7.0: per transaction with unit_col, the ratio of totals (revenue over
# orders) per variant, with the buyer as the unit.
RATIO_TEST = "Delta-method test of ratio of totals"
GAMMA_TESTS = ("Gamma GLM (Welch test of means)", "Two-Part Hurdle (Welch test of means)")

# FOE (docs/risk-flags.md, "What no flag can catch") advises treating a
# significant revenue mean as provisional with few buyers per variant (tens)
# or variants of unequal size. Hexkit's thresholds for "few" and "unequal":
HEAVY_TAIL_MIN_POSITIVE = 100   # fewer positive values in any variant
HEAVY_TAIL_SIZE_RATIO = 2.0     # largest / smallest variant row count
RISK_FLAGS_URL = ("https://github.com/BasLinders/first-order-engine/blob/v3.3.0/"
                  "docs/risk-flags.md#what-no-flag-can-catch-heavy-tails-in-tests-of-means")


NB_TEST = "Welch test on counts"  # FOE's count route (Negative Binomial fit for α only)

# FOE measured the ratio test's error rate from 50 buyers a variant
# (docs/risk-flags.md, "Orders of the same buyer"); below that it is unmeasured.
RATIO_MIN_UNITS = 50
ORDERS_URL = ("https://github.com/BasLinders/first-order-engine/blob/v3.7.0/"
              "docs/risk-flags.md#orders-of-the-same-buyer")

# Why FOE picked each test, keyed by ContinuousMetricResult.test_name.
TEST_REASONS = {
    "Standard ANOVA": "Residuals are normal and variances are homogeneous.",
    # Welch's ANOVA is chosen for two reasons; see test_reason().
    "Welch's ANOVA": "Residuals are normal, but variances are heterogeneous. Welch's is robust to unequal variances.",
    # Rank tests are the main test only in FOE's fallback (fewer than 20 rows,
    # or Welch's ANOVA could not be computed); otherwise they are the
    # distribution test. FOE adds a warning explaining the fallback.
    "Kruskal-Wallis": "Fallback rank test (3+ groups): compares typical values, not means.",
    "Mann-Whitney U": "Fallback rank test (2 groups): compares typical values, not means.",
    NB_TEST: (
        "KPI is a discrete, non-negative count metric. The mean counts are compared "
        "with Welch's test on the counts, each variant with its own variance; a "
        "Negative Binomial fit only supplies the dispersion α (overdispersion)."
    ),
    "Gamma GLM (Welch test of means)": (
        "Gamma GLM selected. The variant means are compared with Welch's test on the "
        "log-means of a Gamma GLM (log link), with a dispersion per variant."
    ),
    "Two-Part Hurdle (Welch test of means)": (
        "Gamma GLM selected with per-visitor analysis. The mean per visitor "
        "(conversion rate × spend per buyer, from a Bernoulli × Gamma two-part model) "
        "is compared across variants with Welch's test on the log-means, with a "
        "dispersion per variant."
    ),
    LOGNORMAL_TEST: (
        "Residuals are not normal, but each variant's positive values look lognormal "
        "(D'Agostino on their logs), so the means are compared with a lognormal test "
        "(generalized variable)."
    ),
    RATIO_TEST: (
        "Orders are grouped by buyer. Each variant's total over its number of orders "
        "(the value per order) is compared with the delta method, which takes the buyer "
        "as the unit, so a buyer's repeat orders are not counted as independent."
    ),
}

WELCH_NON_NORMAL_REASON = (
    "Residuals are not normal and the lognormal test does not apply. Welch's ANOVA "
    "compares means and needs the group averages (not the individual values) to be "
    "roughly normal; on heavy-tailed data with small or unequal variants that holds "
    "only approximately, so it can reject too often. A rank test is reported below "
    "as the distribution test."
)

WELCH_NON_NORMAL_TWO_PART_REASON = (
    "Residuals are not normal and the lognormal test does not apply. Welch's ANOVA "
    "compares means and needs the group averages (not the individual values) to be "
    "roughly normal; on heavy-tailed data with small or unequal variants that holds "
    "only approximately. Most rows are zero, so the result is split below into "
    "conversion and spend per buyer."
)


def test_reason(result) -> str | None:
    """Why FOE picked the main test; Welch's ANOVA depends on is_normal."""
    if result.test_name == "Welch's ANOVA" and result.is_normal is False:
        if result.two_part is not None:
            return WELCH_NON_NORMAL_TWO_PART_REASON
        return WELCH_NON_NORMAL_REASON
    return TEST_REASONS.get(result.test_name)


def _small_or_unequal(result, df: pd.DataFrame, kpi: str, group_col: str) -> list[str]:
    """Why the variants are too small or too unequal for a test of means on heavy tails.

    Empty when no variant is below HEAVY_TAIL_MIN_POSITIVE positive values and
    the row counts differ by less than HEAVY_TAIL_SIZE_RATIO.
    """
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
    return reasons


def route_note(result, df: pd.DataFrame, kpi: str,
               group_col: str = "experience_variant_label") -> str | None:
    """Why the heuristic route used this test on revenue, and how far to trust it.

    One plain line for the Automation page, where the route can't be chosen;
    shown whether or not the result is significant. ``df`` is the data the
    test ran on. None for the rank-test fallback (FOE's own warning explains
    it) and for tests the Automation page doesn't run.
    """
    if result.test_name == LOGNORMAL_TEST:
        return "The revenue values look lognormal, so this is the preferred test."
    if result.test_name == RATIO_TEST:
        intro = ("Orders are grouped by buyer, so repeat orders don't count as "
                 "independent: this is the preferred test per transaction.")
        min_units = min_ratio_units(result)
        if min_units is not None and min_units < RATIO_MIN_UNITS:
            return (f"{intro} Treat the result as provisional: a variant has only "
                    f"{min_units:,} buyers, and FOE measured this test's error rate "
                    f"from {RATIO_MIN_UNITS} buyers a variant.")
        return intro
    if result.test_name == "Standard ANOVA" or (
        result.test_name == "Welch's ANOVA" and result.is_normal
    ):
        return "The data look normal, so this is the standard test."
    if result.test_name != "Welch's ANOVA":
        return None

    intro = "The revenue values don't look lognormal, so Welch's test was used."
    reasons = _small_or_unequal(result, df, kpi, group_col)
    if not reasons:
        return (f"{intro} With this many buyers and variants of similar size, it is "
                "usually reliable.")
    look_further = "Use User Level Analysis to look at the data further."
    if result.is_significant:
        # heavy_tail_note covers the same reasons, with FOE's measured rates.
        return f"{intro} {look_further}"
    return (f"{intro} Treat the result as provisional: {' and '.join(reasons)}. "
            f"{look_further}")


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

    reasons = _small_or_unequal(result, df, kpi, group_col)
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


def min_ratio_units(result) -> int | None:
    """Fewest buyers (units with orders) in any variant of a ratio-test result."""
    if result.test_name != RATIO_TEST or not result.summary_stats:
        return None
    return int(min(row["units"] for row in result.summary_stats))


def has_flag(result, code: str) -> bool:
    """Whether FOE set the risk flag ``code`` (e.g. "orders_not_clustered")."""
    return any(getattr(f, "value", f) == code for f in (result.risk_flags or []))


def orders_note(result, fix: str = "") -> str | None:
    """Warning for FOE's orders_not_clustered flag, or None when it isn't set.

    FOE sets it per transaction when no unit column was passed: every order is
    then taken as independent, which holds only when no buyer has a repeat
    order. ``fix`` says how to get the grouped test on the caller's page.
    """
    if not has_flag(result, "orders_not_clustered"):
        return None
    return (
        "**Orders are taken as independent.** This test counts every order as its own "
        "observation. If a buyer can place more than one order, their orders are "
        "related, and the p-value and intervals are too narrow: with many repeat "
        "buyers FOE measured up to 35% false positives (nominal 5%). The result "
        f"stands only if every buyer placed one order. {fix + ' ' if fix else ''}"
        f"[FOE risk flags]({ORDERS_URL})"
    )


def ratio_group_stats(summary_stats, group_col: str) -> dict:
    """Ratio-test summary rows as the {mean, std, count} stats run_business_case takes.

    The value per order is the ratio; count is the number of orders, so the
    order rate stays orders / visitors. std is chosen so that std / sqrt(count)
    is the ratio's delta-method standard error, which allows for a buyer's
    orders being related.
    """
    return {
        row[group_col]: {
            group_col: row[group_col],
            "mean": row["ratio"],
            "std": row["se"] * row["orders"] ** 0.5,
            "count": row["orders"],
        }
        for row in summary_stats
    }
