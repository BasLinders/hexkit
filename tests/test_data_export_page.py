"""pages/data_export.py: the shell around utility/data_export_ui."""

import pytest

import pages.data_export as page
from utility.sql_builder import SqlBuildError

RENDERERS = {
    "baseline": "render_baseline_inputs",
    "experiment": "render_experiment_inputs",
    "sequential": "render_sequential_inputs",
    "interaction": "render_interaction_inputs",
}
LABELS = dict(page.EXPORT_MODES)


class Stopped(Exception):
    pass


@pytest.fixture
def shell(st_log, monkeypatch):
    """The page with its parts replaced by spies; returns the list of calls."""
    calls = []

    def stop():
        raise Stopped

    monkeypatch.setattr(page.st, "stop", stop, raising=False)
    monkeypatch.setattr(page, "render_gcp_credentials_gate", lambda page_path: True)
    monkeypatch.setattr(page, "render_connection_selectors", lambda: ("proj", "ds"))
    monkeypatch.setattr(page, "render_date_range", lambda: ("2026-09-01", "2026-09-20"))
    for mode, name in RENDERERS.items():
        monkeypatch.setattr(page, name, lambda *a, mode=mode: calls.append(("inputs", mode, a)) or f"{mode}-params")
    monkeypatch.setattr(page, "run_experiment_mode", lambda *a: calls.append(("experiment", a)))
    monkeypatch.setattr(page, "build_sql", lambda mode, params: f"SELECT {params}")
    monkeypatch.setattr(page, "render_sql_viewer", lambda sql, key: calls.append(("sql", sql, key)))
    monkeypatch.setattr(page, "render_execution_gate", lambda *a, **k: calls.append(("gate", a, k)))
    monkeypatch.setattr(page, "render_sql_build_error", lambda e: calls.append(("build_error", str(e))))
    return calls


def choose(monkeypatch, mode):
    monkeypatch.setattr(page.st, "selectbox", lambda *a, **k: LABELS[mode], raising=False)


@pytest.mark.parametrize("mode", ["baseline", "sequential", "interaction"])
def test_single_query_modes_build_show_and_gate_their_sql_sequential_as_a_script(shell, monkeypatch, mode):
    choose(monkeypatch, mode)

    page.run()

    args = ("proj", "ds", "2026-09-01", "2026-09-20")
    sql = f"SELECT {mode}-params"
    gate = ("gate", ("proj", "ds", sql),
            {"result_key": f"{mode}_result", "is_script": mode == "sequential"})
    assert shell == [("inputs", mode, args), ("sql", sql, f"{mode}_sql"), gate]


def test_experiment_mode_runs_its_own_queries(shell, monkeypatch):
    choose(monkeypatch, "experiment")

    page.run()

    assert shell[1:] == [("experiment", ("proj", "ds", "experiment-params"))]


def test_incomplete_inputs_stop_before_any_sql(shell, monkeypatch):
    choose(monkeypatch, "baseline")
    monkeypatch.setattr(page, "render_baseline_inputs", lambda *a: None)

    with pytest.raises(Stopped):
        page.run()

    assert shell == []


def test_a_build_error_is_shown_and_stops(shell, monkeypatch):
    choose(monkeypatch, "baseline")

    def fail(mode, params):
        raise SqlBuildError("start_date must be on or before end_date")

    monkeypatch.setattr(page, "build_sql", fail)

    with pytest.raises(Stopped):
        page.run()

    assert [c[0] for c in shell] == ["inputs", "build_error"]
