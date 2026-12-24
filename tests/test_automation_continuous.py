"""
utility/automation_engine/continuous.py and the automation page's continuous results
(utility/automation_ui/results.py).

run_continuous_analysis runs FOE's heuristic route with the count-data gate
off (FOE 3.2.0 recommends it for revenue: the lognormal test of means where
the data look lognormal). Its p_value / is_significant are the test of means;
the distribution test is passed along for display only and never reaches the
business case.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from utility.automation_ui import results as automation_results
from utility.continuous_notes import orders_note, ratio_group_stats
from conftest import GROUP_COL, gamma_with_mean, per_visitor
from foe.continuous import ContinuousMetricEngine
from foe.core.models import AnalysisUnit, ContinuousMetricConfig
from utility.automation_engine import (
    central_percentile_label,
    collapse_to_per_visitor,
    run_continuous_analysis,
    winsorize_continuous_data,
)

KPI = "purchase_revenue"


def bq_frame(groups: dict) -> pd.DataFrame:
    """Like the BigQuery fetch: one row per visitor, NULL revenue for non-buyers."""
    rows = []
    for label, values in groups.items():
        for i, v in enumerate(values):
            rows.append((label, f"{label}-{i}", v if v > 0 else np.nan))
    return pd.DataFrame(rows, columns=[GROUP_COL, "variant_user_pseudo_id", KPI])


@pytest.fixture
def equal_means_frame():
    rng = np.random.default_rng(8)
    return bq_frame({"A": per_visitor(rng, 1.4), "B": per_visitor(rng, 0.9)})


@pytest.fixture
def buyers_frame(equal_means_frame):
    """equal_means_frame's buyers only: one positive row per visitor. Per visitor
    this reaches the order-level routes (Welch's ANOVA, the rank test) that RPT
    used before it grouped orders by buyer."""
    return equal_means_frame.dropna(subset=[KPI]).reset_index(drop=True)


@pytest.fixture
def business_case_spy(monkeypatch):
    calls = []
    real = ContinuousMetricEngine.run_business_case

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(ContinuousMetricEngine, "run_business_case", staticmethod(spy))
    return calls


def run(df, **kwargs):
    kwargs.setdefault("daily_visitors", 1000)
    kwargs.setdefault("projection_days", 183)
    return run_continuous_analysis(df, "A", "B", **kwargs)


# ---------------------------------------------------------------------------
# Winsorizing label ("Keep central 99%")
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pct", [90, 95, 99])
def test_central_percentile_label(pct):
    assert central_percentile_label(pct) == f"Keep central {pct}%"


def test_keep_central_99_caps_at_half_percent_tails_of_nonzero_rows():
    rng = np.random.default_rng(0)
    values = np.concatenate([np.zeros(500), rng.gamma(1.2, 100, 1000)])
    df = pd.DataFrame({GROUP_COL: "A", KPI: values})
    out, lower, upper, description = winsorize_continuous_data(df, KPI, "Percentile", None, 99)

    nonzero = values[values > 0]
    assert (lower, upper) == pytest.approx(tuple(np.percentile(nonzero, [0.5, 99.5])))
    assert upper < nonzero.max()
    assert (out[KPI] == 0).sum() == 500                       # zeros untouched
    assert out.loc[values > 0, KPI].between(lower, upper).all()
    assert description.startswith("keep central 99%")
    assert "0.5th and 99.5th percentiles" in description


def test_standard_deviation_winsorizing_unchanged():
    df = pd.DataFrame({GROUP_COL: "A", KPI: [0.0, 10, 11, 12, 13, 1000]})
    _, lower, upper, description = winsorize_continuous_data(df, KPI, "Standard Deviation", 2, None)
    nonzero = df.loc[df[KPI] != 0, KPI]
    assert upper == pytest.approx(nonzero.mean() + 2 * nonzero.std())
    assert description == "2 standard deviations from the mean (non-zero rows)"


# ---------------------------------------------------------------------------
# run_continuous_analysis
# ---------------------------------------------------------------------------

def test_rpv_equal_means_is_not_significant(equal_means_frame, business_case_spy):
    # Gamma-shaped spend is not lognormal, so the heuristic route uses Welch's
    # ANOVA. Mostly-zero RPV: no rank test, the two-part breakdown instead.
    out = run(equal_means_frame, mode="rpv")

    assert out["test_name"] == "Welch's ANOVA"
    assert out["is_significant"] is False
    assert out["p_value"] == pytest.approx(1.0)
    assert out["distribution_test_name"] is None
    assert out["two_part"] is not None
    assert out["gof_p_values"] is None
    assert out["interval_method"] == "delta"
    assert out["mean_comparison"] is None
    assert out["heavy_tail_note"] is None
    assert isinstance(out["warnings"], list)
    # Significance for the business case comes from the test of means only.
    assert business_case_spy[0]["significance_by_variant"] == {"B": False}
    assert "not statistically significant" in out["monetary_conclusion"]


def test_rpt_uses_the_ratio_test_on_buyers_only(equal_means_frame):
    out = run(equal_means_frame, mode="rpt")
    assert out["test_name"] == "Delta-method test of ratio of totals"
    assert {(row["units"], row["orders"]) for row in out["summary_stats"]} == {(400, 400)}
    assert out["is_significant"] is False
    assert out["distribution_test_name"] is None
    assert "orders_not_clustered" not in out["risk_flags"]
    assert out["orders_note"] is None


def test_rpv_on_buyers_only_reaches_welch_and_the_rank_test(buyers_frame):
    out = run(buyers_frame, mode="rpv")
    assert out["test_name"] == "Welch's ANOVA"
    assert {row["count"] for row in out["summary_stats"]} == {400}
    assert out["is_significant"] is False
    # Different shapes at equal means: the rank test sees it, never a winner.
    assert out["distribution_test_name"] == "Mann-Whitney U"
    assert out["distribution_is_significant"] is True


def lognormal_per_visitor(rng, n, mu, buy=0.1):
    x = np.zeros(n)
    buyers = rng.random(n) < buy
    x[buyers] = rng.lognormal(mu, 0.8, buyers.sum())
    return x


def test_rpv_lognormal_uses_the_lognormal_test_and_its_interval(business_case_spy):
    rng = np.random.default_rng(21)
    df = bq_frame({"A": lognormal_per_visitor(rng, 4000, 3.0),
                   "B": lognormal_per_visitor(rng, 4000, 3.4)})
    out = run(df, mode="rpv")

    assert out["test_name"] == "Lognormal test of means"
    assert out["is_significant"] is True
    mc = out["mean_comparison"]
    assert (mc["variant"], mc["control"], mc["method"]) == ("B", "A", "lognormal")
    assert mc["ratio"] > 1
    assert [r.variant for r in business_case_spy[0]["mean_comparisons"]] == ["B"]
    assert out["interval_method"] == "lognormal"
    scale = 1000 * 183
    assert out["effect_on_revenue_ci"] == pytest.approx((mc["ci_low"] * scale, mc["ci_high"] * scale))


def test_rpt_keeps_the_delta_interval(business_case_spy):
    rng = np.random.default_rng(21)
    df = bq_frame({"A": lognormal_per_visitor(rng, 4000, 3.0),
                   "B": lognormal_per_visitor(rng, 4000, 3.4)})
    out = run(df, mode="rpt")

    assert out["test_name"] == "Delta-method test of ratio of totals"
    assert business_case_spy[0]["mean_comparisons"] is None
    assert out["interval_method"] == "delta"
    # The ratio test's own comparison, with Fieller's interval for the ratio.
    mc = out["mean_comparison"]
    assert (mc["variant"], mc["control"], mc["method"]) == ("B", "A", "delta")
    assert mc["ratio_ci_low"] > 1


def test_whole_euro_revenue_is_not_routed_to_the_count_test():
    rng = np.random.default_rng(5)
    df = bq_frame({"A": np.round(lognormal_per_visitor(rng, 20000, 3.0)),
                   "B": np.round(lognormal_per_visitor(rng, 20000, 3.0))})
    # With FOE's default count gate these whole-euro values look like counts.
    pv = collapse_to_per_visitor(df, KPI).fillna({KPI: 0.0})
    default = ContinuousMetricEngine.run_comparison_suite(
        pv[[GROUP_COL, KPI]], ContinuousMetricConfig(kpi=KPI, unit=AnalysisUnit.PER_VISITOR))
    assert default.test_name == "Welch test on counts"

    assert run(df, mode="rpv")["test_name"] == "Lognormal test of means"


def test_small_unequal_significant_result_carries_the_heavy_tail_note():
    rng = np.random.default_rng(31)
    df = bq_frame({"A": rng.lognormal(3.0, 0.8, 200), "B": rng.lognormal(3.6, 0.8, 40)})
    out = run(df, mode="rpv")

    assert out["is_significant"] is True
    assert "Treat this significant result as provisional" in out["heavy_tail_note"]
    assert "a variant has only 40 positive values" in out["heavy_tail_note"]


def test_rpv_real_mean_shift_is_significant(business_case_spy):
    rng = np.random.default_rng(9)
    df = bq_frame({"A": per_visitor(rng, 2.0, mean=100.0), "B": per_visitor(rng, 2.0, mean=140.0)})
    out = run(df, mode="rpv")
    assert out["is_significant"] is True
    assert business_case_spy[0]["significance_by_variant"] == {"B": True}


def test_rpv_result_carries_the_two_part_breakdown(equal_means_frame):
    tp = run(equal_means_frame, mode="rpv")["two_part"]

    assert isinstance(tp, dict)
    assert tp["zero_share"] == pytest.approx(0.95)
    assert tp["conversion_rates"] == {"A": pytest.approx(0.05), "B": pytest.approx(0.05)}
    assert tp["spend_test_name"] == "Welch's ANOVA (spend per buyer)"   # heuristic route
    assert tp["spend_test_statistic_name"] == "F"
    assert set(tp["spend_means"]) == {"A", "B"}
    assert tp["spend_p_value"] is not None


def test_rpt_result_has_no_two_part(equal_means_frame):
    assert run(equal_means_frame, mode="rpt")["two_part"] is None


def test_winsorize_info_uses_the_new_label(equal_means_frame):
    out = run(equal_means_frame, mode="rpt", winsorize_method="Percentile", winsorize_percentile=99)
    assert out["winsorize_info"]["description"].startswith("keep central 99%")


def test_repeat_purchaser_is_one_visitor_in_rpv():
    df = pd.DataFrame({
        GROUP_COL: ["A", "A", "A", "B"],
        "variant_user_pseudo_id": ["u1", "u1", "u2", "u3"],
        KPI: [10.0, 15.0, np.nan, 20.0],
    })
    collapsed = collapse_to_per_visitor(df, KPI)
    assert len(collapsed) == 3
    assert collapsed.loc[collapsed["variant_user_pseudo_id"] == "u1", KPI].item() == 25.0


# ---------------------------------------------------------------------------
# Automation page: Step 3 results block
# ---------------------------------------------------------------------------

def _render(session_state, cont):
    session_state.update({
        "auto_results": {"continuous": cont}, "auto_control": None,
        "auto_variation": None, "auto_revenue_source": "continuous",
    })
    automation_results.render_stage_results()


def test_results_block_shows_means_test_then_distribution_test(st_log, session_state, buyers_frame):
    _render(session_state, run(buyers_frame, mode="rpv"))

    metrics = {c.args[0]: c.args[1] for c in st_log if c.method == "metric"}
    assert metrics["Test used"] == "Welch's ANOVA"
    assert metrics["P-value (test of means)"] == "1.0000"
    assert metrics["Significant?"] == "No"
    captions = st_log.texts("caption")
    assert "Distribution test (secondary): Mann-Whitney U" in captions
    assert "This never names a winner" in captions
    assert "Gamma goodness of fit" not in captions
    assert "no winner" in st_log.texts("warning")


def test_results_block_shows_the_lognormal_comparison_and_interval_source(st_log, session_state):
    rng = np.random.default_rng(21)
    df = bq_frame({"A": lognormal_per_visitor(rng, 4000, 3.0),
                   "B": lognormal_per_visitor(rng, 4000, 3.4)})
    _render(session_state, run(df, mode="rpv"))

    assert "Lognormal test of means: B vs A, mean €" in st_log.texts("caption")
    effect = next(c for c in st_log if c.method == "metric" and c.args[0].startswith("Effect on revenue"))
    assert "from the lognormal test's interval" in effect.kwargs["help"]


def test_results_block_shows_the_heavy_tail_note(st_log, session_state):
    rng = np.random.default_rng(31)
    df = bq_frame({"A": rng.lognormal(3.0, 0.8, 200), "B": rng.lognormal(3.6, 0.8, 40)})
    _render(session_state, run(df, mode="rpv"))

    assert "Treat this significant result as provisional" in st_log.texts("warning")


def test_results_block_shows_the_two_part_breakdown(st_log, session_state, equal_means_frame):
    _render(session_state, run(equal_means_frame, mode="rpv"))

    captions = st_log.texts("caption")
    assert "Two-part breakdown (95% of visitors have no revenue)" in captions
    assert "Conversion (A: 5.00%, B: 5.00%)" in captions
    assert "Spend per buyer (A: €120.00, B: €120.00)" in captions
    assert "F = " in captions


def test_results_block_two_part_spend_not_computable(st_log, session_state, equal_means_frame):
    cont = run(equal_means_frame, mode="rpv")
    cont["two_part"].update(spend_statistic=None, spend_p_value=None, spend_is_significant=None)
    _render(session_state, cont)
    assert "Spend per buyer" in st_log.texts("caption")
    assert "could not be tested" in st_log.texts("caption")


def test_results_block_shows_foe_warnings(st_log, session_state, equal_means_frame):
    cont = run(equal_means_frame, mode="rpv")
    cont["warnings"] = ["A warning from FOE."]
    _render(session_state, cont)
    assert "A warning from FOE." in st_log.texts("warning")


def test_results_block_tolerates_results_saved_before_the_update(st_log, session_state, equal_means_frame):
    cont = run(equal_means_frame, mode="rpv")
    for key in ("distribution_test_name", "distribution_p_value",
                "distribution_is_significant", "gof_p_values", "two_part", "warnings",
                "interval_method", "mean_comparison", "heavy_tail_note",
                "route_note", "test_reason"):
        cont.pop(key)
    _render(session_state, cont)
    assert "Distribution test" not in st_log.texts()
    assert "of visitors have no revenue" not in st_log.texts()


# ---------------------------------------------------------------------------
# Why the heuristic route used this test (route_note)
# ---------------------------------------------------------------------------

def test_route_note_lognormal_is_the_preferred_test():
    rng = np.random.default_rng(51)
    cont = run(bq_frame({"A": rng.lognormal(3.0, 0.8, 300), "B": rng.lognormal(3.0, 0.8, 300)}),
               mode="rpv")
    assert cont["test_name"] == "Lognormal test of means"
    assert "preferred test" in cont["route_note"]


def test_route_note_welch_on_large_similar_variants_is_usually_reliable(equal_means_frame, buyers_frame):
    for frame in (buyers_frame, equal_means_frame):
        cont = run(frame, mode="rpv")
        assert cont["test_name"] == "Welch's ANOVA"
        assert "usually reliable" in cont["route_note"]
        assert "provisional" not in cont["route_note"]


@pytest.mark.parametrize("n_a, n_b, reason", [
    (60, 60, "only 60 positive values"),
    (600, 200, "differ in size (3.0 : 1)"),
])
def test_route_note_welch_on_small_or_unequal_variants_is_provisional(n_a, n_b, reason):
    rng = np.random.default_rng(52)
    cont = run(bq_frame({"A": gamma_with_mean(rng, 0.5, 100.0, n_a),
                         "B": gamma_with_mean(rng, 0.5, 100.0, n_b)}), mode="rpv")
    assert cont["test_name"] == "Welch's ANOVA" and not cont["is_significant"]
    assert cont["heavy_tail_note"] is None  # that note is for significant results only
    assert "provisional" in cont["route_note"] and reason in cont["route_note"]
    assert "User Level Analysis" in cont["route_note"]


def test_route_note_leaves_the_provisional_warning_to_the_heavy_tail_note():
    rng = np.random.default_rng(53)
    cont = run(bq_frame({"A": gamma_with_mean(rng, 0.5, 50.0, 80),
                         "B": gamma_with_mean(rng, 0.5, 150.0, 80)}), mode="rpv")
    assert cont["test_name"] == "Welch's ANOVA" and cont["is_significant"]
    assert "provisional" in cont["heavy_tail_note"]
    assert "provisional" not in cont["route_note"]
    assert "User Level Analysis" in cont["route_note"]


@pytest.mark.parametrize("sd_b, test_name", [(10, "Standard ANOVA"), (12.5, "Welch's ANOVA")])
def test_route_note_normal_data_get_the_standard_test(sd_b, test_name):
    z = norm.ppf((np.arange(300) + 0.5) / 300)
    cont = run(bq_frame({"A": 200 + 10 * z, "B": 200 + sd_b * z}), mode="rpv")
    assert cont["test_name"] == test_name
    assert "look normal" in cont["route_note"]


def test_results_block_shows_the_route_note_and_reason(st_log, session_state, buyers_frame):
    _render(session_state, run(buyers_frame, mode="rpv"))
    assert "Welch's test was used" in st_log.texts("caption")
    used = next(c for c in st_log if c.method == "metric" and c.args[0] == "Test used")
    assert "lognormal test does not apply" in used.kwargs["help"]


# ---------------------------------------------------------------------------
# RPT: orders grouped by buyer (FOE 3.7.0 unit_col, delta-method ratio test)
# ---------------------------------------------------------------------------

def repeat_buyer_frame(rng, buyers=300, visitors=3000, mean_orders=2.5):
    """Like the BigQuery fetch: one row per (visitor, order), NULL for non-buyers.

    Each buyer has a spend level of their own, so their orders are related.
    """
    rows = []
    for label in ("A", "B"):
        for i in range(visitors):
            uid = f"{label}-{i}"
            if i >= buyers:
                rows.append((label, uid, np.nan))
                continue
            level = rng.lognormal(3.5, 0.8)
            for _ in range(1 + rng.poisson(mean_orders - 1)):
                rows.append((label, uid, level * rng.lognormal(0.0, 0.3)))
    return pd.DataFrame(rows, columns=[GROUP_COL, "variant_user_pseudo_id", KPI])


def test_rpt_groups_a_buyers_orders_and_feeds_the_business_case(business_case_spy):
    rng = np.random.default_rng(61)
    df = repeat_buyer_frame(rng)
    out = run(df, mode="rpt")

    assert out["test_name"] == "Delta-method test of ratio of totals"
    assert out["risk_flags"] == [] and out["orders_note"] is None
    stats = {row[GROUP_COL]: row for row in out["summary_stats"]}
    buyers = df.dropna(subset=[KPI])
    for label in ("A", "B"):
        rows = buyers[buyers[GROUP_COL] == label]
        assert stats[label]["units"] == 300
        assert stats[label]["orders"] == len(rows) > 300
        assert stats[label]["ratio"] == pytest.approx(rows[KPI].sum() / len(rows))

    # Visitors stay distinct visitors, not orders.
    call = business_case_spy[0]
    assert call["visitor_counts"] == {"A": 3000, "B": 3000}
    # The business case gets the ratio and its delta-method standard error.
    for label in ("A", "B"):
        gs = call["group_stats"][label]
        assert gs["mean"] == pytest.approx(stats[label]["ratio"])
        assert gs["count"] == stats[label]["orders"]
        assert gs["std"] / np.sqrt(gs["count"]) == pytest.approx(stats[label]["se"])
    assert "preferred test per transaction" in out["route_note"]
    assert "provisional" not in out["route_note"]
    assert "Orders are grouped by buyer" in out["test_reason"]


def test_rpt_interval_is_wider_than_one_that_ignores_repeat_orders():
    rng = np.random.default_rng(62)
    df = repeat_buyer_frame(rng)
    grouped = run(df, mode="rpt")
    # Same buyers' orders taken as independent: FOE's order-level route.
    work = df.dropna(subset=[KPI])
    unclustered = ContinuousMetricEngine.run_comparison_suite(
        work, ContinuousMetricConfig(kpi=KPI, unit=AnalysisUnit.PER_TRANSACTION,
                                     control_label="A", count_max_unique=1,
                                     count_max_unique_ratio=1e-12))
    assert "orders_not_clustered" in [f.value for f in unclustered.risk_flags]
    se_ratio = {r[GROUP_COL]: r["se"] for r in grouped["summary_stats"]}
    se_naive = {r[GROUP_COL]: r["std"] / np.sqrt(r["count"]) for r in unclustered.summary_stats}
    assert all(se_ratio[k] > se_naive[k] for k in ("A", "B"))


def test_rpt_with_few_buyers_is_provisional():
    rng = np.random.default_rng(63)
    out = run(repeat_buyer_frame(rng, buyers=20, visitors=200), mode="rpt")
    assert out["test_name"] == "Delta-method test of ratio of totals"
    assert "provisional" in out["route_note"]
    assert "only 20 buyers" in out["route_note"]


def test_results_block_shows_the_ratio_comparison(st_log, session_state):
    rng = np.random.default_rng(64)
    _render(session_state, run(repeat_buyer_frame(rng), mode="rpt"))
    captions = st_log.texts("caption")
    assert "Ratio of totals: B vs A, revenue per order €" in captions
    assert "Orders grouped by buyer." in captions
    assert "preferred test per transaction" in captions
    assert "Orders are taken as independent" not in st_log.texts("warning")


def test_mean_comparison_caption_says_when_the_ratio_interval_is_unbounded():
    mc = {"variant": "B", "control": "A", "method": "delta", "mean_variant": 50.0,
          "mean_control": 48.0, "ratio": 1.04, "confidence_level": 0.95,
          "ratio_ci_low": float("-inf"), "ratio_ci_high": float("inf")}
    text = automation_results.mean_comparison_caption(mc)
    assert "CI unbounded" in text and "inf" not in text.replace("unbounded", "")


def test_results_block_shows_the_orders_note_and_unknown_flags(st_log, session_state, equal_means_frame):
    cont = run(equal_means_frame, mode="rpv")
    cont["orders_note"] = "**Orders are taken as independent.** test"
    cont["risk_flags"] = ["orders_not_clustered", "insufficient_variance"]
    _render(session_state, cont)
    assert "Orders are taken as independent" in st_log.texts("warning")
    assert "FOE risk flags: insufficient_variance." in st_log.texts("caption")


# ---------------------------------------------------------------------------
# continuous_notes helpers for the ratio test
# ---------------------------------------------------------------------------

def test_orders_note_is_set_only_for_unclustered_orders():
    rng = np.random.default_rng(65)
    work = repeat_buyer_frame(rng).dropna(subset=[KPI])
    base = dict(kpi=KPI, unit=AnalysisUnit.PER_TRANSACTION, control_label="A")
    flat = ContinuousMetricEngine.run_comparison_suite(work, ContinuousMetricConfig(**base))
    grouped = ContinuousMetricEngine.run_comparison_suite(
        work, ContinuousMetricConfig(**base, unit_col="variant_user_pseudo_id"))

    note = orders_note(flat, fix="Map the id.")
    assert note.startswith("**Orders are taken as independent.**")
    assert "up to 35% false positives" in note and "Map the id." in note
    assert orders_note(grouped) is None


def test_ratio_group_stats_carry_the_delta_method_standard_error():
    rows = [{GROUP_COL: "A", "ratio": 50.0, "se": 2.0, "units": 100, "orders": 225.0}]
    gs = ratio_group_stats(rows, GROUP_COL)["A"]
    assert (gs["mean"], gs["count"]) == (50.0, 225.0)
    assert gs["std"] / np.sqrt(gs["count"]) == pytest.approx(2.0)
