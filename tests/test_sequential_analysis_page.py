"""pages/sequential_analysis.py: the shell around utility/sequential_analysis_ui."""

import sys
import types

import pandas as pd
import pytest

# The storage module imports st_supabase_connection, which needs the real
# streamlit.connections; the class name is all it uses at import.
_supabase = types.ModuleType("st_supabase_connection")
_supabase.SupabaseConnection = object
sys.modules.setdefault("st_supabase_connection", _supabase)

import pages.sequential_analysis as page  # noqa: E402

PARAMS = {"test_type": "One-sample (fixed baseline)", "num_variants": 1}


class Stopped(Exception):
    pass


@pytest.fixture
def shell(st_log, session_state, monkeypatch):
    """The page's parts replaced by spies; returns the list of calls."""
    calls = []

    def stop():
        raise Stopped

    monkeypatch.setattr(page.st, "stop", stop, raising=False)
    monkeypatch.setattr(page.st, "button", lambda *a, **k: False, raising=False)
    monkeypatch.setattr(page, "show_documentation", lambda: None)
    monkeypatch.setattr(page, "setup_sidebar",
                        lambda defaults, is_locked: calls.append(("sidebar", is_locked)) or PARAMS)
    monkeypatch.setattr(page, "render_data_entry_form",
                        lambda exp_id, df, params: calls.append(("entry", exp_id, params)))
    monkeypatch.setattr(page, "analysis_section",
                        lambda df, params: calls.append(("analysis", len(df), params)))
    return calls


def test_run_stops_until_an_experiment_is_locked(shell, session_state):
    with pytest.raises(Stopped):
        page.run()

    assert shell == [("sidebar", False)]
    assert session_state["params_locked"] is False
    assert session_state["fetched_params"] == {}


def test_run_analyses_the_locked_experiments_data(shell, session_state, monkeypatch):
    session_state.update(exp_id="abc", params_locked=True, fetched_params=PARAMS)
    data = pd.DataFrame({"measurement_date": [pd.Timestamp("2026-10-01").date()],
                         "variant_name": ["Variant 1"], "visitors": [100], "conversions": [9]})
    monkeypatch.setattr(page, "get_experiment_data", lambda exp_id: data)

    page.run()

    assert shell == [("sidebar", True), ("entry", "abc", PARAMS), ("analysis", 1, PARAMS)]


def test_run_waits_for_data_without_analysing(shell, session_state, st_log, monkeypatch):
    session_state.update(exp_id="abc", params_locked=True, fetched_params=PARAMS)
    monkeypatch.setattr(page, "get_experiment_data", lambda exp_id: pd.DataFrame())

    page.run()

    assert shell == [("sidebar", True), ("entry", "abc", PARAMS)]
    assert "Waiting for data entries..." in st_log.texts("write")
