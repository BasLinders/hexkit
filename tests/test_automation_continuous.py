"""
utility/automation_engine.py and the automation page's continuous results.

run_continuous_analysis runs FOE's Gamma route. Its p_value / is_significant
are the test of means; the distribution test is passed along for display
only and never reaches the business case.
"""

import numpy as np
import pandas as pd
import pytest

import pages.automation as automation
from conftest import GROUP_COL, gamma_with_mean, per_visitor
from foe.continuous import ContinuousMetricEngine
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

def test_rpv_equal_means_is_not_significant_but_distribution_is(equal_means_frame, business_case_spy):
    out = run(equal_means_frame, mode="rpv")

    assert out["test_name"] == "Two-Part Hurdle (Wald test of means)"
    assert out["is_significant"] is False
    assert out["p_value"] == pytest.approx(1.0)
    assert out["distribution_is_significant"] is True
    assert out["distribution_test_name"].startswith("Two-Part Hurdle distribution test")
    assert out["distribution_p_value"] < 1e-3
    assert set(out["gof_p_values"]) == {"A", "B"}
    assert isinstance(out["warnings"], list)
    # Significance for the business case comes from the test of means only.
    assert business_case_spy[0]["significance_by_variant"] == {"B": False}
    assert "not statistically significant" in out["monetary_conclusion"]


def test_rpt_uses_gamma_glm_on_buyers_only(equal_means_frame):
    out = run(equal_means_frame, mode="rpt")
    assert out["test_name"] == "Gamma GLM (Wald test of means)"
    assert {row["count"] for row in out["summary_stats"]} == {400}
    assert out["is_significant"] is False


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
    assert tp["spend_test_statistic_name"] == "Wald"   # Gamma route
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
    automation._render_stage_results()


def test_results_block_shows_means_test_then_distribution_test(st_log, session_state, equal_means_frame):
    _render(session_state, run(equal_means_frame, mode="rpv"))

    metrics = {c.args[0]: c.args[1] for c in st_log if c.method == "metric"}
    assert metrics["Test used"] == "Two-Part Hurdle (Wald test of means)"
    assert metrics["P-value (test of means)"] == "1.0000"
    assert metrics["Significant?"] == "No"
    captions = st_log.texts("caption")
    assert "Distribution test (secondary): Two-Part Hurdle distribution test" in captions
    assert "This never names a winner" in captions
    assert "Gamma goodness of fit (Kolmogorov-Smirnov)" in captions
    assert "no winner" in st_log.texts("warning")


def test_results_block_shows_the_two_part_breakdown(st_log, session_state, equal_means_frame):
    _render(session_state, run(equal_means_frame, mode="rpv"))

    captions = st_log.texts("caption")
    assert "Two-part breakdown (95% of visitors have no revenue)" in captions
    assert "Conversion (A: 5.00%, B: 5.00%)" in captions
    assert "Spend per buyer (A: €120.00, B: €120.00)" in captions
    assert "Wald = " in captions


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
                "distribution_is_significant", "gof_p_values", "two_part", "warnings"):
        cont.pop(key)
    _render(session_state, cont)
    assert "Distribution test" not in st_log.texts()
    assert "of visitors have no revenue" not in st_log.texts()
