"""The shared BigQuery execution gates (utility/bq_ui_components/execution.py).

Data Export and the Automation wizard use the same gates, so they show the
same cost and budget panel, clear the cached monthly usage after a run and
export results the same way.
"""

import pandas as pd
import pytest

from utility.bq_ui_components import execution as gate

USAGE = {"used_display": "200 GB", "remaining_display": "800 GB", "remaining_bytes": 8 * 10**11,
         "used_pct": 20.0, "error": None, "permission_denied": False}
RESULT = pd.DataFrame({"variant": ["A", "B"], "users": [10, 12]})


@pytest.fixture
def bq(st_log, session_state, monkeypatch):
    """Faked BigQuery calls; returns the list of calls made."""
    calls = []
    monkeypatch.setattr(gate, "dry_run", lambda project, sql: calls.append(("dry_run", sql)) or {
        "bytes": 4 * 10**9, "display": "4.00 GB", "error": None})
    monkeypatch.setattr(gate, "get_monthly_usage", lambda project, dataset: calls.append(("usage",)) or dict(USAGE))
    monkeypatch.setattr(gate, "run_query", lambda project, sql: calls.append(("run", sql)) or RESULT)
    monkeypatch.setattr(gate, "run_preview", lambda project, sql, limit: calls.append(("preview", sql)) or RESULT)
    monkeypatch.setattr(gate, "run_combined_export",
                        lambda project, create, selects: calls.append(("combined",)) or {k: RESULT for k in selects})
    monkeypatch.setattr(gate, "df_to_csv_bytes", lambda df: b"csv")
    return calls


def press(monkeypatch, *labels):
    """Buttons whose label contains one of `labels` are pressed; all are logged."""
    real = gate.st.button

    def button(label, *a, **k):
        real(label, *a, **k)
        return any(part in label for part in labels)

    monkeypatch.setattr(gate.st, "button", button, raising=False)


def metrics(st_log):
    return {c.args[0]: (c.args[1], c.kwargs.get("help")) for c in st_log if c.method == "metric"}


def test_a_run_stores_the_result_clears_the_usage_cache_and_offers_the_export(bq, st_log, session_state, monkeypatch):
    session_state["monthly_usage_proj"] = {"cached": True}
    press(monkeypatch, "Run full query")

    gate.render_execution_gate("proj", "ds", "SELECT 1", result_key="baseline_result")

    assert [c[0] for c in bq] == ["dry_run", "usage", "run"]
    assert session_state["baseline_result"] is RESULT
    assert "monthly_usage_proj" not in session_state
    shown = metrics(st_log)
    assert shown["This query"][0] == "4.00 GB"
    assert shown["Used this month"] == ("200 GB", gate.USED_HELP)
    assert shown["Remaining free tier"] == ("800 GB", gate.REMAINING_HELP)
    assert "This query consumes **0.5%** of your remaining 800 GB budget." in st_log.texts("caption")
    download = next(c for c in st_log if c.method == "download_button")
    assert download.kwargs["file_name"] == "baseline_result_export.csv"


def test_a_script_skips_the_dry_run_and_the_preview(bq, st_log, monkeypatch):
    press(monkeypatch, "Preview")

    gate.render_execution_gate("proj", "ds", "CREATE TABLE x; INSERT ...", result_key="sequential_result",
                               is_script=True)

    assert [c[0] for c in bq] == ["usage"]
    assert metrics(st_log)["This query"][0] == "N/A (script)"
    assert not any(c.method == "button" and "Preview" in c.text for c in st_log)
    assert "consumes" not in st_log.texts("caption")


def test_a_failed_dry_run_stops_before_the_usage_and_the_run(bq, st_log, monkeypatch):
    monkeypatch.setattr(gate, "dry_run", lambda project, sql: {"bytes": 0, "display": "?", "error": "Syntax error"})

    gate.render_execution_gate("proj", "ds", "SELEC 1", result_key="r")

    assert bq == []
    assert "Dry-run failed: Syntax error" in st_log.texts("error")


def test_the_combined_gate_shows_the_same_budget_panel(bq, st_log, session_state, monkeypatch):
    session_state["monthly_usage_proj"] = {"cached": True}
    press(monkeypatch, "Run full query")

    gate.render_combined_execution_gate("proj", "ds", "SELECT scan", "CREATE TEMP", {"binomial": "b", "continuous": "c"},
                                        result_key_prefix="experiment")

    shown = metrics(st_log)
    assert shown["Shared scan (both outputs)"][0] == "4.00 GB"
    assert shown["Used this month"] == ("200 GB", gate.USED_HELP)
    assert shown["Remaining free tier"] == ("800 GB", gate.REMAINING_HELP)
    assert "This query consumes **0.5%**" in st_log.texts("caption")
    assert session_state["experiment_binomial_result"] is RESULT
    assert "monthly_usage_proj" not in session_state


@pytest.mark.parametrize("denied, expected", [
    (True, "needs `bigquery.jobs.list` at project level"),
    (False, "Monthly usage unavailable: quota API down"),
])
def test_unavailable_usage_says_why_in_both_gates(bq, st_log, monkeypatch, denied, expected):
    unavailable = dict(USAGE, error="quota API down", permission_denied=denied)
    monkeypatch.setattr(gate, "get_monthly_usage", lambda project, dataset: unavailable)

    gate.render_execution_gate("proj", "ds", "SELECT 1", result_key="r")
    gate.render_combined_execution_gate("proj", "ds", "SELECT scan", "CREATE TEMP", {"binomial": "b"},
                                        result_key_prefix="experiment")

    assert st_log.texts("caption").count(expected) == 2
    assert [v for k, (v, _) in metrics(st_log).items() if k != "This query" and "Shared" not in k] == [
        "Unavailable", "Unavailable"]
