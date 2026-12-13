"""
pages/interaction_analysis.py against FOE's native binomial GLM (FOE PR #45).

Fixtures and expected values come from FOE's tests/test_interaction.py. What
changed for Hexkit:
- a term the data can't estimate (missing variant combination) is nan with a
  "Not estimable" warning; it must render without crashing and be called
  neither significant nor non-significant;
- a clean saturated fit has no warnings; real separation still warns, and
  the page shows FOE's warnings verbatim.
"""

import itertools
import math

import pandas as pd
import pytest

import pages.interaction_analysis as page
from foe.core.models import InteractionTerm
from foe.interaction import InteractionEngine

SEPARATION = (
    "Perfect separation detected — one or more variant combinations may have a 0% or "
    "100% conversion rate. Affected coefficient estimates and p-values should be "
    "treated with caution."
)
THREE_WAY = "t1 (B) & t2 (B) & t3 (B) — Clash/Synergy"


def two():
    return pd.DataFrame({
        "t1": list("AABB"), "t2": list("ABAB"),
        "visitors": [25000, 24800, 25100, 24900], "conversions": [750, 810, 830, 960],
    })


def three_tests():
    df = pd.DataFrame(list(itertools.product("AB", repeat=3)), columns=["t1", "t2", "t3"])
    df["visitors"] = [8120, 8410, 8730, 8005, 8650, 8300, 8890, 8215]
    df["conversions"] = [244, 281, 262, 290, 301, 268, 329, 301]
    return df


def confounded():
    return pd.DataFrame({"t1": ["A", "B"], "t2": ["A", "B"],
                         "visitors": [1000, 1000], "conversions": [100, 120]})


def fit(df, cols):
    return InteractionEngine().run_interaction_analysis(df, cols, alpha=page.ALPHA)


def run_page(monkeypatch, df, cols):
    """Run the page's own flow with the Calculate button pressed."""
    monkeypatch.setattr(page, "user_input", lambda: (df, cols))
    monkeypatch.setattr(page.st, "button", lambda *a, **k: True, raising=False)
    page.run()


# ---------------------------------------------------------------------------
# Engine contract the page relies on
# ---------------------------------------------------------------------------

def test_clean_saturated_fit_has_no_warnings():
    results, warnings = fit(two(), ["t1", "t2"])
    assert warnings == []
    # FOE's pinned values (matching R's glm, binomial).
    assert results[1].raw_term == "C(t1)[T.B]"
    assert results[1].coefficient == pytest.approx(0.10052809190526944, rel=1e-8)
    assert results[1].std_err == pytest.approx(0.05119172643353522, rel=1e-8)


def test_missing_combination_returns_nan_term_with_warning():
    results, warnings = fit(three_tests().iloc[:-1], ["t1", "t2", "t3"])
    last = results[-1]
    assert all(math.isnan(getattr(last, k)) for k in ("coefficient", "std_err", "z_score", "p_value"))
    assert len(warnings) == 1 and warnings[0].startswith(f"Not estimable: {THREE_WAY}")


# ---------------------------------------------------------------------------
# Not-estimable terms on the page
# ---------------------------------------------------------------------------

def test_format_p_handles_nan_and_extremes():
    assert page._format_p(float("nan")) == page.NOT_ESTIMABLE
    assert page._format_p(0.0) == "< 1e-300"
    assert page._format_p(3e-6) == "3.00e-06"
    assert page._format_p(0.04956) == "0.0496"


def test_nan_term_is_neither_significant_nor_not():
    results, _ = fit(three_tests().iloc[:-1], ["t1", "t2", "t3"])
    nan_term = results[-1]
    assert page._is_estimable(nan_term) is False
    assert page._is_significant(nan_term) is False
    assert all(page._is_estimable(r) for r in results[:-1])


def test_model_summary_lists_not_estimable_term(st_log):
    results, _ = fit(three_tests().iloc[:-1], ["t1", "t2", "t3"])
    page.render_model_summary(results)

    summary = st_log.dataframes()[0]
    assert summary.loc[THREE_WAY, "P>|z|"] == page.NOT_ESTIMABLE
    assert math.isnan(summary.loc[THREE_WAY, "Coef."])
    info = st_log.texts("info")
    assert "Not estimable (neither significant nor non-significant)" in info
    assert THREE_WAY in info
    assert "No significant interactions among the estimable terms." in st_log.texts("success")


def test_interaction_table_marks_nan_term_not_estimable(st_log):
    results, _ = fit(three_tests().iloc[:-1], ["t1", "t2", "t3"])
    page.render_interaction_table(results)

    table = st_log.dataframes()[0].set_index("Interaction")
    row = table.loc[THREE_WAY]
    assert row["Significant"] == "n/a"
    assert row["Direction"] == page.NOT_ESTIMABLE
    assert row["p-value"] == page.NOT_ESTIMABLE
    assert pd.isna(row["Coefficient"]) and pd.isna(row["CI Lower"]) and pd.isna(row["CI Upper"])
    # The estimable interactions still get a verdict and a direction.
    others = table.drop(index=THREE_WAY)
    assert set(others["Significant"]) <= {"✅", "—"}
    assert set(others["Direction"]) <= {"Synergy 📈", "Clash 📉"}


def test_forest_plot_skips_nan_terms(st_log):
    results, _ = fit(three_tests().iloc[:-1], ["t1", "t2", "t3"])
    page.render_forest_plot(results)

    assert f"Not shown (not estimable): {THREE_WAY}." in st_log.texts("caption")
    assert any(c.method == "pyplot" for c in st_log)


def test_confounded_design_renders_with_two_nan_terms(st_log):
    results, warnings = fit(confounded(), ["t1", "t2"])
    assert [math.isnan(r.coefficient) for r in results] == [False, False, True, True]
    assert warnings[0].startswith("Not estimable: t2 (B), t1 (B) & t2 (B)")

    page.render_model_summary(results)
    page.render_forest_plot(results)
    page.render_interaction_table(results)
    assert "t2 (B)" in st_log.texts("caption")


def test_only_nan_terms_skips_the_plot(st_log):
    # Only the fields the page reads; model_construct skips analysis_settings.
    results = [
        InteractionTerm.model_construct(
            term="Baseline (Control Group)", raw_term="Intercept", coefficient=-2.0,
            std_err=0.1, z_score=-20.0, p_value=0.0),
        InteractionTerm.model_construct(
            term="t1 (B)", raw_term="C(t1)[T.B]", coefficient=float("nan"),
            std_err=float("nan"), z_score=float("nan"), p_value=float("nan")),
    ]
    page.render_forest_plot(results)
    assert "No estimable terms to plot." in st_log.texts("info")
    assert not any(c.method == "pyplot" for c in st_log)


# ---------------------------------------------------------------------------
# Warnings reach the user verbatim, and a clean fit shows none
# ---------------------------------------------------------------------------

def _fit_warnings_shown(st_log):
    return [c.text for c in st_log if c.method == "warning"
            and (c.text.startswith("Perfect separation") or c.text.startswith("Not estimable")
                 or "did not converge" in c.text)]


def test_page_clean_fit_shows_no_fit_warnings(monkeypatch, st_log):
    run_page(monkeypatch, two(), ["t1", "t2"])
    assert _fit_warnings_shown(st_log) == []
    assert "divide" not in st_log.texts("warning").lower()
    assert any(c.method == "dataframe" for c in st_log)


def test_page_shows_real_separation_verbatim(monkeypatch, st_log):
    run_page(monkeypatch, two().assign(conversions=[0, 810, 830, 960]), ["t1", "t2"])
    assert SEPARATION in _fit_warnings_shown(st_log)


def test_page_shows_not_estimable_warning_and_renders(monkeypatch, st_log):
    run_page(monkeypatch, three_tests().iloc[:-1], ["t1", "t2", "t3"])
    shown = _fit_warnings_shown(st_log)
    assert len(shown) == 1 and shown[0].startswith(f"Not estimable: {THREE_WAY}")
    assert len(st_log.dataframes()) == 2  # model summary + interaction table
