"""
The Sequential Analysis page (utility/sequential_analysis_ui/) against FOE 3.0's SequentialTrajectory models
(FOE PR #66).

process_test_trajectory returns one SequentialTrajectory per challenger
instead of one DataFrame, with control_visitors / control_conversions in
place of the *_ctrl / *_var columns, and raises ValueError for input it can't
analyse yet (no control rows, no challenger). The page must render the same
decision cards from it, and turn the ValueError into a "waiting" warning.
"""

import datetime as dt
import sys
import types

import pandas as pd
import pytest

# st_supabase_connection imports streamlit.connections, which the conftest
# Streamlit stub doesn't have; the page's storage module only needs the class name at import.
_supabase = types.ModuleType("st_supabase_connection")
_supabase.SupabaseConnection = object
sys.modules.setdefault("st_supabase_connection", _supabase)

import streamlit as st  # noqa: E402
from foe.sequential import SequentialEngine
from foe.sequential import TestType as FoeTestType
from utility.sequential_analysis_ui import analysis, constants, variant_card  # noqa: E402

DATES = [dt.date(2026, 11, 1) + dt.timedelta(days=i) for i in range(5)]


def long_df(arms):
    """Cumulative long-format data: {variant_name: (visitors/day, conversions/day)}."""
    rows = []
    for name, (vis, conv) in arms.items():
        for i, d in enumerate(DATES):
            rows.append({"measurement_date": d, "variant_name": name,
                         "visitors": vis * (i + 1), "conversions": conv * (i + 1)})
    return pd.DataFrame(rows)


def params(test_type, num_variants=1):
    return {"alpha": 0.05, "beta": 0.2, "tau": 0.0004, "test_type": test_type,
            "max_visitors": 50000, "num_variants": num_variants, "p0": 0.10}


@pytest.fixture
def inputs(monkeypatch):
    """Widgets return their default value (the recorder stub returns a stand-in)."""
    for name in ("number_input", "slider", "checkbox", "selectbox"):
        monkeypatch.setattr(st, name, lambda *a, **k: k.get("value", 0), raising=False)


def foe_trajectories(df, test_type, num_variants):
    foe_type = (FoeTestType.MULTI_SAMPLE if test_type == constants.TEST_TYPE_MULTI_SAMPLE
                else FoeTestType.ONE_SAMPLE)
    return SequentialEngine().process_test_trajectory(
        df=df, test_type=foe_type, tau=0.0004, alpha=0.05, beta=0.2,
        num_variants=num_variants,
        baseline_cr=0.10 if test_type == constants.TEST_TYPE_ONE_SAMPLE else None,
        max_visitors=50000, control_group_name="Control",
    )


def current_llrs(st_log):
    return [c.args[1] for c in st_log if c.method == "metric" and c.args[0] == "Current LLR"]


def test_multi_sample_shows_foe_llr_per_variant(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 125), "Variant 2": (1000, 98)})
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE, num_variants=2))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, constants.TEST_TYPE_MULTI_SAMPLE, 2)]
    assert current_llrs(st_log) == expected
    assert not [c for c in st_log if c.method == "warning" and "Waiting" in c.text]
    assert sum(c.method == "altair_chart" for c in st_log) == 2  # LLR + power


def test_one_sample_shows_foe_llr(st_log, inputs):
    df = long_df({"Variant 1": (1000, 130)})
    analysis.analysis_section(df, params(constants.TEST_TYPE_ONE_SAMPLE))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, constants.TEST_TYPE_ONE_SAMPLE, 1)]
    assert current_llrs(st_log) == expected
    assert sum(c.method == "altair_chart" for c in st_log) == 2


def test_multi_sample_without_control_waits_instead_of_crashing(st_log, inputs):
    df = long_df({"Variant 1": (1000, 125)})
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE))

    assert any(c.method == "warning" and "Waiting for data" in c.text for c in st_log)
    assert current_llrs(st_log) == []
    assert not any(c.method == "altair_chart" for c in st_log)


def test_variant_starting_later_than_control_renders(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 125)})
    df = df[~((df["variant_name"] == "Variant 1") & (df["measurement_date"] == DATES[0]))]
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, constants.TEST_TYPE_MULTI_SAMPLE, 1)]
    assert current_llrs(st_log) == expected


# The mSPRT is two-sided: the LLR crosses the upper boundary when the variant
# is clearly worse too. The decision card must follow FOE's status (which uses
# the sign of the difference), not the LLR alone.

def results(st_log):
    return [c for c in st_log if c.method in ("success", "error", "warning", "info")
            and "Result:" in c.text]


def status_of(df, test_type, num_variants=1):
    return [t.looks[-1].status for t in foe_trajectories(df, test_type, num_variants)]


def test_significantly_worse_variant_is_a_loss_not_a_win(st_log, inputs):
    df = long_df({"Control": (1000, 125), "Variant 1": (1000, 95)})
    assert status_of(df, constants.TEST_TYPE_MULTI_SAMPLE) == ["significant_loss"]
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE))

    [result] = results(st_log)
    assert result.method == "error" and "SIGNIFICANT LOSS" in result.text
    assert "POSITIVE" not in st_log.texts()
    assert "to reach the significance boundary" not in st_log.texts()


def test_one_sample_worse_than_baseline_is_a_loss(st_log, inputs):
    df = long_df({"Variant 1": (1000, 70)})
    assert status_of(df, constants.TEST_TYPE_ONE_SAMPLE) == ["significant_loss"]
    analysis.analysis_section(df, params(constants.TEST_TYPE_ONE_SAMPLE))

    [result] = results(st_log)
    assert result.method == "error" and "SIGNIFICANT LOSS" in result.text


def test_significantly_better_variant_is_a_win(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 130)})
    assert status_of(df, constants.TEST_TYPE_MULTI_SAMPLE) == ["winner"]
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE))

    [result] = results(st_log)
    assert result.method == "success" and "SIGNIFICANT POSITIVE" in result.text


def test_futility_does_not_claim_the_target_lift_is_out_of_reach(st_log, inputs):
    df = long_df({"Control": (4000, 400), "Variant 1": (4000, 401)})
    assert status_of(df, constants.TEST_TYPE_MULTI_SAMPLE) == ["loser"]
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE))

    [result] = results(st_log)
    assert "FUTILITY" in result.text
    assert "is not ruled out" in result.text
    assert "will not reach" not in st_log.texts()


def metrics(st_log, label_start):
    return [c.args[1] for c in st_log if c.method == "metric" and c.args[0].startswith(label_start)]


def test_cards_show_foe_always_valid_p_value_and_interval(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 125), "Variant 2": (1000, 98)})
    analysis.analysis_section(df, params(constants.TEST_TYPE_MULTI_SAMPLE, num_variants=2))

    looks = [t.final for t in foe_trajectories(df, constants.TEST_TYPE_MULTI_SAMPLE, 2)]
    assert metrics(st_log, "Always-valid p-value") == [
        f"{look.always_valid_p_value:.4f}" for look in looks
    ]
    # Per-comparison level: 1 - 0.05 / 2.
    assert metrics(st_log, "Always-valid 0.975 interval") == [
        f"{look.ci_diff_low * 100:+.2f} pp to {look.ci_diff_high * 100:+.2f} pp" for look in looks
    ]


def test_infinite_interval_ends_show_as_infinity():
    assert variant_card._fmt_pp(float("-inf")) == "−∞"
    assert variant_card._fmt_pp(float("inf")) == "∞"
    assert variant_card._fmt_pp(0.0123) == "+1.23 pp"
