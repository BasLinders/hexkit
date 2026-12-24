"""
The User Level Analysis page (utility/user_level_analysis_ui/) against FOE's continuous routes (FOE PRs #48, #49).

The scenarios mirror FOE's tests/test_continuous.py, but assert on what the
page shows and passes on: the test of means is the main result, the
distribution test is a secondary line that never names a winner, and the
business case takes its significance from the test of means only.
"""

import io

import numpy as np
import pandas as pd
import pytest

from conftest import gamma_with_mean, make_df, per_visitor
from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    ContinuousApproach,
    ContinuousMetricConfig,
    PairwiseComparisonResult,
)
from utility.user_level_analysis_ui import charts, data, result_tables, stat_tests

KPI = "purchase_revenue"
GAMMA = "Gamma GLM"
HEURISTIC = "Heuristic (Auto-detect)"
OLD_WORDING = ("Likelihood Ratio Test)", "non-parametric", "Non-parametric", "winning group")


@pytest.fixture
def business_case_spy(monkeypatch):
    """Captures the kwargs the page passes to run_business_case."""
    calls = []
    real = ContinuousMetricEngine.run_business_case

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(ContinuousMetricEngine, "run_business_case", staticmethod(spy))
    return calls


def render(df, approach, unit="per_transaction", control="A", **kwargs):
    stat_tests.perform_stat_tests_and_conclusions(
        df, KPI, approach, unit=unit, control_label=control, **kwargs
    )


def posthoc_table(st_log):
    tables = [d for d in st_log.dataframes() if "Comparison" in d.columns]
    assert len(tables) == 1, "expected one post-hoc table"
    return tables[0]


def assert_no_old_wording(st_log):
    text = st_log.texts()
    for phrase in OLD_WORDING:
        assert phrase not in text, phrase


# ---------------------------------------------------------------------------
# Gamma route
# ---------------------------------------------------------------------------

def test_gamma_equal_means_different_shapes_shows_no_winner(st_log, business_case_spy):
    """The bug report: same AOV, different spread (k = 1.4 vs 0.9)."""
    rng = np.random.default_rng(7)
    df = make_df({"A": gamma_with_mean(rng, 1.4, 120.0, 3000),
                  "B": gamma_with_mean(rng, 0.9, 120.0, 3000)})
    render(df, GAMMA, include_business_case=True, test_duration_days=14,
           visitor_counts={"A": 100_000, "B": 100_000})

    text = st_log.texts()
    assert "**Test Chosen:** Gamma GLM (Welch test of means)" in text
    assert "dispersion per variant" in text
    assert "F-statistic" in text
    assert "Distribution test (secondary): Gamma distribution test" in text
    assert "means do not differ significantly" in text
    assert "no winner can be named" in text
    assert "has the higher mean" not in text
    assert "No statistically significant difference" in text
    assert_no_old_wording(st_log)
    # The distribution test is significant, but the business case must not
    # inherit that.
    assert business_case_spy[0]["significance_by_variant"] == {"B": False}


def test_gamma_per_visitor_equal_means_shows_no_winner(st_log, business_case_spy):
    rng = np.random.default_rng(8)
    df = make_df({"A": per_visitor(rng, 1.4), "B": per_visitor(rng, 0.9)})
    render(df, GAMMA, unit="per_visitor", include_business_case=True, test_duration_days=14)

    text = st_log.texts()
    assert "**Test Chosen:** Two-Part Hurdle (Welch test of means)" in text
    assert "Distribution test (secondary): Two-Part Hurdle distribution test" in text
    assert "no winner can be named" in text
    assert business_case_spy[0]["significance_by_variant"] == {"B": False}


def test_gamma_mean_shift_names_the_higher_mean(st_log, business_case_spy):
    rng = np.random.default_rng(9)
    df = make_df({"A": rng.gamma(2.0, 25.0, 1500), "B": rng.gamma(2.0, 30.0, 1500)})
    render(df, GAMMA, include_business_case=True, test_duration_days=14,
           visitor_counts={"A": 50_000, "B": 50_000})

    text = st_log.texts()
    assert "A statistically significant difference was detected" in text
    assert "**'B'** has the higher mean" in text
    assert "no winner" not in text
    assert business_case_spy[0]["significance_by_variant"] == {"B": True}


def test_gamma_three_variants_posthoc_table_has_mean_diff_without_ci(st_log, business_case_spy):
    """The Welch t post-hoc fills mean_diff but no CI; the table must not crash."""
    rng = np.random.default_rng(11)
    df = make_df({"A": rng.gamma(2.0, 50.0, 400),
                  "B": rng.gamma(2.0, 50.0, 400),
                  "C": rng.gamma(2.0, 75.0, 400)})
    render(df, GAMMA, include_business_case=True, test_duration_days=14,
           visitor_counts={"A": 5000, "B": 5000, "C": 5000})

    text = st_log.texts()
    assert "Gamma GLM Welch test of means vs control (Bonferroni)" in text
    assert "pairwise Welch t-test of means (positive t" in text
    table = posthoc_table(st_log)
    assert "Statistic (t)" in table.columns
    assert "Mean diff (X − Y)" in table.columns
    assert "CI low" not in table.columns
    assert table["Mean diff (X − Y)"].notna().all()

    # Business case significance comes from the post-hoc, per variant.
    result = ContinuousMetricEngine.run_comparison_suite(df, ContinuousMetricConfig(
        kpi=KPI, approach=ContinuousApproach.GAMMA_GLM, control_label="A"))
    expected = {r.group_a: r.is_significant for r in result.posthoc_results}
    assert expected["C"] is True
    assert business_case_spy[0]["significance_by_variant"] == expected


def test_gamma_poor_fit_shows_goodness_of_fit_and_foe_warning(st_log):
    rng = np.random.default_rng(12)
    # Bimodal order values: a Gamma fits them badly.
    bimodal = lambda: np.concatenate([rng.normal(20, 2, 300), rng.normal(200, 10, 300)])
    df = make_df({"A": np.abs(bimodal()), "B": np.abs(bimodal())})
    render(df, GAMMA)

    assert "Gamma goodness of fit (Kolmogorov-Smirnov)" in st_log.texts("write")
    assert "fits the positive values poorly" in st_log.texts("warning")


# ---------------------------------------------------------------------------
# Decision-tree (heuristic) route
# ---------------------------------------------------------------------------

def test_heuristic_non_normal_uses_welch_with_rank_test_as_distribution_test(st_log):
    rng = np.random.default_rng(0)
    df = make_df({"A": rng.exponential(20, 200), "B": rng.exponential(30, 200)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Welch's ANOVA" in text
    assert "Residuals are not normal" in text           # reason depends on is_normal
    assert "F-statistic" in text
    assert "Partial Eta-Squared" in text
    assert "Distribution test (secondary): Mann-Whitney U" in text
    assert "Rank-Biserial Correlation" in text
    assert "**'B'** has the higher mean" in text
    assert_no_old_wording(st_log)


def test_heuristic_normal_heterogeneous_welch_keeps_the_normal_reason(st_log):
    # FOE's fixture: normal residuals (p ~ 0.68), Levene p ~ 1e-13.
    rng = np.random.default_rng(15)
    df = make_df({"A": rng.normal(100, 10, 500), "B": rng.normal(100, 15, 500)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Welch's ANOVA" in text
    assert "Residuals are normal, but variances are heterogeneous" in text
    assert "Distribution test (secondary)" not in text


def test_heuristic_non_normal_three_groups_uses_games_howell(st_log):
    rng = np.random.default_rng(0)
    df = make_df({"A": rng.exponential(20, 200), "B": rng.exponential(20, 200),
                  "C": rng.exponential(35, 200)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "Distribution test (secondary): Kruskal-Wallis" in text
    assert "Eta-squared_H" in text
    assert "Post-Hoc Test (Games-Howell)" in text
    assert "Dunn" not in text.replace("and Dunn", "")


def test_heuristic_equal_means_different_shapes_shows_no_winner(st_log):
    rng = np.random.default_rng(1)

    def with_mean(shape, n):
        x = rng.gamma(shape, 100.0 / shape, n)
        return x * (100.0 / x.mean())

    df = make_df({"A": with_mean(3.0, 3000), "B": with_mean(0.7, 3000)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Welch's ANOVA" in text
    assert "Distribution test (secondary): Mann-Whitney U" in text
    assert "no winner can be named" in text
    assert "has the higher mean" not in text


def test_heuristic_small_sample_keeps_rank_test_as_main_test(st_log):
    rng = np.random.default_rng(2)
    df = make_df({"A": rng.exponential(20, 8), "B": rng.exponential(30, 9)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Mann-Whitney U" in text
    assert "Fallback rank test" in text
    assert "a rank test is used as the main test" in text
    assert "Too few rows to test normality" in st_log.texts("warning")
    assert "Distribution test (secondary)" not in text


def test_heuristic_welch_not_computable_falls_back_to_rank_test(st_log):
    # Since FOE 3.2.0 Welch's test handles one constant variant; it is not
    # computable (and the rank test takes over) only with 2+ constant variants.
    rng = np.random.default_rng(3)
    df = make_df({"A": [25.0] * 40, "B": [40.0] * 40, "C": rng.exponential(30.0, 300)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Kruskal-Wallis" in text
    assert "Fallback rank test (3+ groups)" in text
    assert "Welch's ANOVA could not be computed" in st_log.texts("warning")
    assert "has the higher mean" not in text
    assert "Post-Hoc Test (Dunn (Bonferroni))" in text


def test_heuristic_one_constant_variant_still_uses_welch(st_log):
    """A broken variant stuck at one value: Welch's test uses its limit (FOE 3.2.0)."""
    rng = np.random.default_rng(3)
    df = make_df({"A": [25.0] * 40, "B": rng.exponential(30.0, 300)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Welch's ANOVA" in text
    assert "Welch's ANOVA could not be computed" not in st_log.texts("warning")
    assert "Fallback rank test" not in text


def test_heuristic_lognormal_data_use_the_lognormal_test(st_log):
    rng = np.random.default_rng(4)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 300), "B": rng.lognormal(3.0, 0.8, 300),
                  "C": rng.lognormal(3.6, 0.8, 300), "D": rng.lognormal(3.0, 0.8, 300)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Lognormal test of means" in text
    assert "each variant's positive values look lognormal" in text
    assert "D² (squared Mahalanobis distance of the lognormal test)" in text
    assert "Post-Hoc Test (Lognormal test of means vs control (Bonferroni))" in text
    assert "pairwise lognormal test of means (log of the ratio of means" in text
    assert "Games-Howell" not in text.replace("Tukey and Games-Howell", "")
    assert "Significant pairwise differences" in text

    table = posthoc_table(st_log)
    assert "Statistic (log_ratio)" in table.columns
    assert {"p-value", "p-adj (Bonferroni)", "Mean diff (X − Y)", "CI low", "CI high"} <= set(table.columns)
    assert list(table["Comparison"]) == ["B vs A", "C vs A", "D vs A"]
    assert table.set_index("Comparison").loc["C vs A", "Significant"] == "✅"
    assert table[["Mean diff (X − Y)", "CI low", "CI high"]].notna().all().all()


def test_heuristic_count_metric_shows_the_count_block(st_log):
    rng = np.random.default_rng(5)
    df = make_df({"A": rng.negative_binomial(2, 0.4, 400) + 1,
                  "B": rng.negative_binomial(2, 0.4, 400) + 1,
                  "C": rng.negative_binomial(2, 0.25, 400) + 1})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Welch test on counts" in text
    assert "**Detected: discrete count metric.**" in text
    assert "a Negative Binomial fit only supplies the dispersion α" in text
    assert "Estimated dispersion (α)" in text
    assert "D'Agostino" not in text.split("### 2. Main Comparison Test")[0]
    assert "Post-Hoc Test (Welch t-test on counts vs control (Bonferroni))" in text
    assert "pairwise Welch t-test of means (positive t" in text
    assert "Statistic (t)" in posthoc_table(st_log).columns


def test_significant_rank_fallback_names_no_higher_mean(st_log):
    # Non-integer values, so the count-data gate doesn't route to the count test.
    df = make_df({"A": [1.5, 2.25, 3.1, 4.7, 5.3, 6.9, 7.2, 8.45],
                  "B": [50.5, 51.25, 52.1, 53.7, 54.3, 55.9, 56.2, 57.45]})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Mann-Whitney U" in text
    assert "A statistically significant difference was detected" in text
    assert "does not compare averages" in text
    assert "has the higher mean" not in text


def test_heuristic_normal_three_groups_tukey_table_keeps_ci(st_log):
    rng = np.random.default_rng(0)
    df = make_df({"A": rng.normal(100, 15, 200), "B": rng.normal(100, 15, 200),
                  "C": rng.normal(115, 15, 200)})
    render(df, HEURISTIC)

    table = posthoc_table(st_log)
    assert {"Mean diff (X − Y)", "CI low", "CI high"} <= set(table.columns)
    assert "Post-Hoc Test (Tukey HSD)" in st_log.texts()


# ---------------------------------------------------------------------------
# Approach choice, mean comparisons, business case, heavy tails
# ---------------------------------------------------------------------------

def test_heuristic_is_the_first_approach_and_gamma_has_no_revenue_claim():
    assert list(stat_tests.APPROACHES) == [HEURISTIC, GAMMA]
    assert GAMMA == "Gamma GLM"


def lognormal_per_visitor(rng, n, mu, buy=0.1):
    x = np.zeros(n)
    buyers = rng.random(n) < buy
    x[buyers] = rng.lognormal(mu, 0.8, buyers.sum())
    return x


def test_lognormal_two_variants_show_mean_comparison_table(st_log):
    rng = np.random.default_rng(23)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 1000), "B": rng.lognormal(3.3, 0.8, 1000)})
    render(df, HEURISTIC)

    text = st_log.texts()
    assert "**Test Chosen:** Lognormal test of means" in text
    assert "Means against the control 'A' (lognormal test, 95% intervals)" in text
    tables = [d for d in st_log.dataframes() if "Ratio CI" in d.columns]
    assert len(tables) == 1
    assert list(tables[0]["Variant"]) == ["B"]
    assert tables[0]["Ratio"].iloc[0] > 1
    # Large, equal variants: no heavy-tail note.
    assert "Treat this significant result as provisional" not in text


def test_lognormal_per_visitor_business_case_uses_the_tests_interval(st_log, business_case_spy):
    rng = np.random.default_rng(21)
    df = make_df({"A": lognormal_per_visitor(rng, 4000, 3.0),
                  "B": lognormal_per_visitor(rng, 4000, 3.4)})
    render(df, HEURISTIC, unit="per_visitor", include_business_case=True, test_duration_days=14)

    assert "**Test Chosen:** Lognormal test of means" in st_log.texts()
    passed = business_case_spy[0]["mean_comparisons"]
    assert [r.variant for r in passed] == ["B"]
    assert "the lognormal test's own interval" in st_log.texts("caption")


def test_per_transaction_business_case_keeps_the_delta_interval(st_log, business_case_spy):
    rng = np.random.default_rng(23)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 1000), "B": rng.lognormal(3.3, 0.8, 1000)})
    render(df, HEURISTIC, include_business_case=True, test_duration_days=14,
           visitor_counts={"A": 20_000, "B": 20_000})

    assert business_case_spy[0]["mean_comparisons"] is None
    assert "normal approximation from the standard errors" in st_log.texts("caption")


def test_small_unequal_lognormal_arms_get_a_provisional_note(st_log):
    rng = np.random.default_rng(31)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 200), "B": rng.lognormal(3.6, 0.8, 40)})
    render(df, HEURISTIC)

    infos = st_log.texts("info")
    assert "**Test Chosen:** Lognormal test of means" in infos
    assert "Treat this significant result as provisional" in infos
    assert "a variant has only 40 positive values" in infos
    assert "the variants differ in size (5.0 : 1)" in infos
    assert "up to 7.1%" in infos


def test_small_unequal_gamma_arms_get_a_provisional_warning(st_log):
    rng = np.random.default_rng(22)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 200), "B": rng.lognormal(3.5, 0.8, 40)})
    render(df, GAMMA)

    warnings = st_log.texts("warning")
    assert "Treat this significant result as provisional" in warnings
    assert "up to 31%" in warnings


def test_normal_data_get_no_heavy_tail_note(st_log):
    rng = np.random.default_rng(0)
    df = make_df({"A": rng.normal(100, 15, 30), "B": rng.normal(130, 15, 80)})
    render(df, HEURISTIC)

    assert "A statistically significant difference was detected" in st_log.texts()
    assert "Treat this significant result as provisional" not in st_log.texts()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pair(a, b, sig, mean_diff=None, ci=(None, None), stat="t"):
    return PairwiseComparisonResult(
        comparison=f"{a} vs {b}", group_a=a, group_b=b, statistic=1.0,
        statistic_name=stat, p_value=0.01, p_adj=0.02, adjustment="bonferroni",
        is_significant=sig, mean_diff=mean_diff, ci_low=ci[0], ci_high=ci[1],
    )


def test_posthoc_table_mean_diff_without_ci():
    table = result_tables.posthoc_table([_pair("B", "A", True, mean_diff=3.5), _pair("C", "A", False, mean_diff=-1.0)])
    assert list(table["Mean diff (X − Y)"]) == [3.5, -1.0]
    assert "CI low" not in table.columns


@pytest.mark.parametrize("stat, expected", [
    ("t", "pairwise Welch t-test of means (positive t: the variant's mean is higher"),
    ("log_ratio", "pairwise lognormal test of means (log of the ratio of means"),
    ("LR", "pairwise Likelihood Ratio Test"),
])
def test_posthoc_method_by_statistic_name(stat, expected):
    assert result_tables.posthoc_method(stat).startswith("a " + expected)


def test_posthoc_table_without_mean_diff_has_no_diff_columns():
    table = result_tables.posthoc_table([_pair("B", "A", True, stat="LR")])
    assert "Mean diff (X − Y)" not in table.columns
    assert "Statistic (LR)" in table.columns


class _Result:
    def __init__(self, is_significant, distribution_is_significant, posthoc=None):
        self.is_significant = is_significant
        self.distribution_is_significant = distribution_is_significant
        self.posthoc_results = posthoc


@pytest.mark.parametrize("means_sig", [True, False])
def test_significance_vs_control_two_variants_uses_the_test_of_means(means_sig):
    result = _Result(means_sig, distribution_is_significant=not means_sig)
    assert result_tables.significance_vs_control(result, "A", ["A", "B"]) == {"B": means_sig}


def test_significance_vs_control_three_variants_uses_posthoc_per_variant():
    result = _Result(True, True, posthoc=[_pair("B", "A", False), _pair("C", "A", True),
                                          _pair("C", "B", True)])
    assert result_tables.significance_vs_control(result, "A", ["A", "B", "C"]) == {"B": False, "C": True}


def test_distribution_only_result_has_no_business_case_significance():
    result = _Result(False, True, posthoc=None)
    assert result_tables.significance_vs_control(result, "A", ["A", "B", "C"]) == {}


# ---------------------------------------------------------------------------
# Upload and preprocessing (the bug report's file format)
# ---------------------------------------------------------------------------

def test_decimal_comma_csv_keeps_every_row_and_zero_fills_blanks():
    csv = (
        "experience_variant_label,purchase_revenue,total_item_quantity\n"
        'B,"1793,89",11\nA,"999,99",2\nB,1079,2\nA,"5,99",1\nB,,\nA,,\nB,,\n'
    ).encode()
    raw = data.read_csv_cached(io.BytesIO(csv))
    df, errors, notes = data.preprocess_data(raw.copy())

    assert errors == []
    assert len(df) == 7
    assert df["purchase_revenue"].tolist() == [1793.89, 999.99, 1079.0, 5.99, 0.0, 0.0, 0.0]
    assert any("decimal comma" in n for n in notes)
    assert any("3 empty cell(s), treated as 0" in n for n in notes)


# ---------------------------------------------------------------------------
# Two-part breakdown (FOE PR #50): mostly-zero per-visitor data
# ---------------------------------------------------------------------------

def test_heuristic_per_visitor_mostly_zero_shows_two_part_instead_of_rank_test(st_log):
    rng = np.random.default_rng(3)
    df = make_df({"A": per_visitor(rng, 1.2, mean=100.0), "B": per_visitor(rng, 1.2, mean=110.0)})
    render(df, HEURISTIC, unit="per_visitor")

    text = st_log.texts()
    assert "**Test Chosen:** Welch's ANOVA" in text
    # The reason text no longer promises a rank test.
    assert "Residuals are not normal" in text
    assert "split below into conversion and spend per buyer" in text
    assert "A rank test is reported below" not in text
    # No distribution-test block; the breakdown takes its place.
    assert "Distribution test (secondary)" not in text
    assert "Rank-Biserial" not in text
    assert "Two-part breakdown (95% of the rows are zero)" in text
    tables = [d for d in st_log.dataframes() if "Part" in d.columns]
    assert len(tables) == 1
    table = tables[0].set_index("Part")
    assert list(table.index) == ["Conversion", "Spend per buyer"]
    assert table.loc["Conversion", "Statistic"].startswith("χ² = ")
    assert table.loc["Conversion", "Per variant"] == "'A': 5.00%, 'B': 5.00%"
    assert table.loc["Spend per buyer", "Test"].startswith("Welch's ANOVA")
    assert table.loc["Spend per buyer", "Statistic"].startswith("F = ")
    assert table.loc["Spend per buyer", "Per variant"] == "'A': 100.00, 'B': 110.00"


def test_heuristic_per_transaction_has_no_two_part(st_log):
    rng = np.random.default_rng(0)
    df = make_df({"A": rng.exponential(20, 200), "B": rng.exponential(30, 200)})
    render(df, HEURISTIC)

    assert "Two-part breakdown" not in st_log.texts()
    assert not [d for d in st_log.dataframes() if "Part" in d.columns]


def test_two_part_spend_not_computable_says_could_not_be_tested(st_log):
    from foe.core.models import TwoPartResult

    class _Stub:
        two_part = TwoPartResult(
            zero_share=0.97, conversion_test_name="Pearson's chi-squared",
            conversion_statistic=1.2, conversion_p_value=0.27,
            conversion_is_significant=False, conversion_rates={"A": 0.02, "B": 0.03},
            spend_test_name="Welch's ANOVA", spend_test_statistic_name="F",
            spend_means={"B": 50.0},
        )

    result_tables.render_two_part(_Stub())
    table = st_log.dataframes()[0].set_index("Part")
    assert table.loc["Spend per buyer", "p-value"] == "could not be tested"
    assert table.loc["Spend per buyer", "Statistic"] == "—"
    assert table.loc["Spend per buyer", "Significant"] == "—"


# ---------------------------------------------------------------------------
# Lognormal QQ plot
# ---------------------------------------------------------------------------

def test_log_qq_points_follow_the_line_on_lognormal_data():
    rng = np.random.default_rng(40)
    df = make_df({"A": rng.lognormal(3.0, 0.8, 500), "B": rng.lognormal(3.4, 1.2, 300)})
    points = charts.log_qq_points(df, KPI)

    assert set(points) == {"A", "B"}
    for theoretical, sample in points.values():
        assert np.corrcoef(theoretical, sample)[0, 1] > 0.99
        assert np.all(np.diff(sample) >= 0)


def test_log_qq_points_show_a_heavier_tail_above_the_line():
    rng = np.random.default_rng(41)
    pareto = (rng.pareto(1.5, 2000) + 1) * 20  # power-law tail: heavier than lognormal
    theoretical, sample = charts.log_qq_points(make_df({"A": pareto}), KPI)["A"]
    assert sample[-1] > theoretical[-1]


def test_log_qq_points_skip_zeros_small_variants_and_negative_kpis():
    rng = np.random.default_rng(42)
    with_zeros = np.concatenate([np.zeros(900), rng.lognormal(3.0, 0.8, 100)])
    points = charts.log_qq_points(make_df({"A": with_zeros, "B": rng.lognormal(3.0, 0.8, 5)}), KPI)
    assert set(points) == {"A"}
    assert len(points["A"][1]) == 100  # zeros left out

    assert charts.log_qq_points(make_df({"A": [-5.0, 1.0, 2.0] * 10, "B": [3.0, 4.0] * 10}), KPI) == {}


def test_log_qq_points_thin_large_variants_but_keep_the_extremes():
    rng = np.random.default_rng(43)
    values = rng.lognormal(3.0, 0.8, 50_000)
    theoretical, sample = charts.log_qq_points(make_df({"A": values}), KPI)["A"]
    assert len(sample) == charts.LOG_QQ_MAX_POINTS
    logs = np.log(values)
    assert sample[-1] == pytest.approx((logs.max() - logs.mean()) / logs.std(ddof=1))
    assert sample[0] == pytest.approx((logs.min() - logs.mean()) / logs.std(ddof=1))


def test_render_log_qq_draws_and_explains(st_log):
    rng = np.random.default_rng(44)
    charts.render_log_qq(charts.log_qq_points(make_df({"A": rng.lognormal(3, 0.8, 200)}), KPI))
    assert any(c.method == "pyplot" for c in st_log)
    assert "can use the lognormal test of means" in st_log.texts("caption")


# ---------------------------------------------------------------------------
# Visitor counts for the per-transaction business case
# ---------------------------------------------------------------------------

def test_visitors_are_counted_per_variant_including_zero_rows():
    df = make_df({"B": [0, 0, 12.5], "A": [0, 20.0, 0, 0, 7.0]})
    df["experience_variant_label"] = df["experience_variant_label"].astype("category")
    assert data.count_visitors_per_variant(df, KPI) == {"A": 5, "B": 3}


@pytest.mark.parametrize("b_values", [[12.5, 8.0], [0, 12.5]])
def test_visitors_are_not_counted_when_a_variant_has_orders_only(b_values):
    df = make_df({"A": [20.0, 7.0], "B": b_values})
    assert data.count_visitors_per_variant(df, KPI) is None


# ---------------------------------------------------------------------------
# Per transaction with a visitor id: orders grouped by buyer (FOE 3.7.0)
# ---------------------------------------------------------------------------

def repeat_orders_df(rng, buyers=200, mean_orders=2.5, lift=1.0):
    """One row per order, with the buyer's id; a buyer's orders are related."""
    rows = []
    for label, factor in (("A", 1.0), ("B", lift)):
        for i in range(buyers):
            level = rng.lognormal(3.5, 0.8) * factor
            for _ in range(1 + rng.poisson(mean_orders - 1)):
                rows.append((label, f"{label}-{i}", level * rng.lognormal(0.0, 0.3)))
    return pd.DataFrame(rows, columns=["experience_variant_label", data.UNIT_COL, KPI])


def test_per_transaction_with_visitor_id_groups_orders(st_log, business_case_spy):
    rng = np.random.default_rng(71)
    df = repeat_orders_df(rng)
    render(df, HEURISTIC, include_business_case=True, test_duration_days=14,
           visitor_counts={"A": 5000, "B": 5000})

    text = st_log.texts()
    assert "**Test Chosen:** Delta-method test of ratio of totals" in text
    assert "Orders are grouped by buyer" in text
    assert "Diagnostic tests (normality/Levene) skipped" in st_log.texts("info")
    assert "Orders are taken as independent" not in st_log.texts("warning")
    assert "Value per order against the control 'A' (ratio of totals" in text

    stats = next(d for d in st_log.dataframes() if "Buyers" in d.columns)
    assert list(stats.columns) == ["purchase revenue per order", "Standard error",
                                   "Buyers", "Orders"]
    assert set(stats["Buyers"]) == {200}

    gs = business_case_spy[0]["group_stats"]
    assert gs["A"]["count"] == (df["experience_variant_label"] == "A").sum()
    assert "with orders grouped by buyer" in st_log.texts("caption")


def test_per_transaction_with_visitor_id_replaces_the_gamma_route(st_log):
    rng = np.random.default_rng(72)
    render(repeat_orders_df(rng), GAMMA)
    assert "**Test Chosen:** Delta-method test of ratio of totals" in st_log.texts()


def test_per_transaction_ratio_names_the_higher_value_per_order(st_log):
    rng = np.random.default_rng(73)
    render(repeat_orders_df(rng, buyers=400, lift=1.5), HEURISTIC)
    assert "purchase revenue per order of 'A' and 'B' differs significantly" in st_log.texts()
    assert "**'B'** has the higher value per order" in st_log.texts()


def test_per_transaction_ratio_with_few_buyers_is_provisional(st_log):
    rng = np.random.default_rng(74)
    render(repeat_orders_df(rng, buyers=20), HEURISTIC)
    assert "a variant has only 20 buyers" in st_log.texts("warning")


def test_per_transaction_without_visitor_id_shows_the_orders_warning(st_log):
    rng = np.random.default_rng(75)
    df = repeat_orders_df(rng).drop(columns=data.UNIT_COL)
    render(df, HEURISTIC)

    warnings = st_log.texts("warning")
    assert "Orders are taken as independent" in warnings
    assert "Map the visitor id column" in warnings
    assert "Delta-method" not in st_log.texts()


def test_per_visitor_does_not_pass_the_visitor_id(st_log):
    rng = np.random.default_rng(76)
    df = make_df({"A": lognormal_per_visitor(rng, 3000, 3.0),
                  "B": lognormal_per_visitor(rng, 3000, 3.0)})
    df[data.UNIT_COL] = [f"u{i}" for i in range(len(df))]
    render(df, HEURISTIC, unit="per_visitor")
    assert "Delta-method" not in st_log.texts()
    assert "Orders are taken as independent" not in st_log.texts("warning")


def test_missing_visitor_ids_stop_the_analysis(st_log):
    rng = np.random.default_rng(77)
    df = repeat_orders_df(rng)
    df.loc[3, data.UNIT_COL] = None
    render(df, HEURISTIC)
    errors = st_log.texts("error")
    assert "The analysis could not be run" in errors
    assert "without a unit id" in errors


def test_visitors_are_counted_as_distinct_ids_when_the_file_has_them():
    df = make_df({"A": [0, 20.0, 15.0, 0], "B": [0, 12.5, 0, 0]})
    df[data.UNIT_COL] = ["a1", "a2", "a2", "a3", "b1", "b2", "b3", "b4"]
    assert data.count_visitors_per_variant(df, KPI) == {"A": 3, "B": 4}


@pytest.mark.parametrize("header", ["user_pseudo_id", "variant_user_pseudo_id", "Visitor ID"])
def test_visitor_id_column_is_suggested(header):
    from utility.column_mapping import suggest_mapping
    mapping = suggest_mapping(["experience_variant_label", "purchase_revenue", header],
                              data.COLUMN_SPECS)
    assert mapping[data.UNIT_COL] == header


def test_count_columns_are_not_taken_for_the_visitor_id():
    from utility.column_mapping import suggest_mapping
    mapping = suggest_mapping(["experience_variant_label", "purchase_revenue", "users",
                               "visitors_count"], data.COLUMN_SPECS)
    assert mapping[data.UNIT_COL] is None
