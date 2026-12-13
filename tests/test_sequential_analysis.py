"""
pages/sequential_analysis.py against FOE 3.0's SequentialTrajectory models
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
# Streamlit stub doesn't have; the page only needs the class name at import.
_supabase = types.ModuleType("st_supabase_connection")
_supabase.SupabaseConnection = object
sys.modules.setdefault("st_supabase_connection", _supabase)

import pages.sequential_analysis as page  # noqa: E402
from foe.sequential import SequentialEngine
from foe.sequential import TestType as FoeTestType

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
        monkeypatch.setattr(page.st, name, lambda *a, **k: k.get("value", 0), raising=False)


def foe_trajectories(df, test_type, num_variants):
    foe_type = (FoeTestType.MULTI_SAMPLE if test_type == page.TEST_TYPE_MULTI_SAMPLE
                else FoeTestType.ONE_SAMPLE)
    return SequentialEngine().process_test_trajectory(
        df=df, test_type=foe_type, tau=0.0004, alpha=0.05, beta=0.2,
        num_variants=num_variants,
        baseline_cr=0.10 if test_type == page.TEST_TYPE_ONE_SAMPLE else None,
        max_visitors=50000, control_group_name="Control",
    )


def current_llrs(st_log):
    return [c.args[1] for c in st_log if c.method == "metric" and c.args[0] == "Current LLR"]


def test_multi_sample_shows_foe_llr_per_variant(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 125), "Variant 2": (1000, 98)})
    page.analysis_section(df, params(page.TEST_TYPE_MULTI_SAMPLE, num_variants=2))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, page.TEST_TYPE_MULTI_SAMPLE, 2)]
    assert current_llrs(st_log) == expected
    assert not [c for c in st_log if c.method == "warning" and "Waiting" in c.text]
    assert sum(c.method == "altair_chart" for c in st_log) == 2  # LLR + power


def test_one_sample_shows_foe_llr(st_log, inputs):
    df = long_df({"Variant 1": (1000, 130)})
    page.analysis_section(df, params(page.TEST_TYPE_ONE_SAMPLE))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, page.TEST_TYPE_ONE_SAMPLE, 1)]
    assert current_llrs(st_log) == expected
    assert sum(c.method == "altair_chart" for c in st_log) == 2


def test_multi_sample_without_control_waits_instead_of_crashing(st_log, inputs):
    df = long_df({"Variant 1": (1000, 125)})
    page.analysis_section(df, params(page.TEST_TYPE_MULTI_SAMPLE))

    assert any(c.method == "warning" and "Waiting for data" in c.text for c in st_log)
    assert current_llrs(st_log) == []
    assert not any(c.method == "altair_chart" for c in st_log)


def test_variant_starting_later_than_control_renders(st_log, inputs):
    df = long_df({"Control": (1000, 100), "Variant 1": (1000, 125)})
    df = df[~((df["variant_name"] == "Variant 1") & (df["measurement_date"] == DATES[0]))]
    page.analysis_section(df, params(page.TEST_TYPE_MULTI_SAMPLE))

    expected = [f"{t.final.llr:.2f}" for t in foe_trajectories(df, page.TEST_TYPE_MULTI_SAMPLE, 1)]
    assert current_llrs(st_log) == expected
