"""
utility.bq_client goes through foe.data.DataEngine only.

It used to fall back to a native bigquery.Client path whenever the engine
raised, which meant a failing query was sent to BigQuery a second time.
These tests swap DataEngine for a fake to pin the behavior the UI relies on.
"""

import pandas as pd
import pytest

import utility.bq_client as bq


class FakeEngine:
    def __init__(self, fail_with=None):
        self.calls = []
        self.fail_with = fail_with

    def _call(self, name, *args):
        self.calls.append((name, args))
        if self.fail_with:
            raise self.fail_with

    def run(self, sql):
        self._call("run", sql)
        return pd.DataFrame({"x": [1]})

    def list_projects(self):
        self._call("list_projects")
        return {"p": "Project"}

    def list_datasets(self, project):
        self._call("list_datasets", project)
        return {"d": ""}


@pytest.fixture
def engine(monkeypatch):
    """Signed in, with every DataEngine.from_credentials returning one fake."""
    fake = FakeEngine()
    monkeypatch.setattr(bq, "get_credentials", lambda: object())
    monkeypatch.setattr(bq.DataEngine, "from_credentials", classmethod(lambda cls, creds, project=None: fake))
    return fake


@pytest.fixture
def signed_out(monkeypatch):
    monkeypatch.setattr(bq, "get_credentials", lambda: None)


def test_run_query_uses_the_engine(engine, st_log):
    df = bq.run_query("proj", "SELECT 1")
    assert df["x"].tolist() == [1]
    assert engine.calls == [("run", ("SELECT 1",))]


def test_a_failing_query_is_sent_once_and_raises(engine, st_log):
    engine.fail_with = RuntimeError("Syntax error")
    with pytest.raises(RuntimeError, match="Syntax error"):
        bq.run_query("proj", "SELEC 1")
    assert engine.calls == [("run", ("SELEC 1",))]


def test_list_projects_failure_shows_a_warning(engine, st_log):
    engine.fail_with = RuntimeError("403 denied")
    assert bq.list_projects() == {}
    assert "Could not list projects: 403 denied" in st_log.texts("warning")


def test_list_datasets_failure_shows_a_warning(engine, st_log):
    engine.fail_with = RuntimeError("404 not found")
    assert bq.list_datasets("proj") == {}
    assert "Could not list datasets in proj: 404 not found" in st_log.texts("warning")


def test_signed_out_list_projects_is_empty(signed_out, st_log):
    assert bq.list_projects() == {}


def test_signed_out_run_query_raises(signed_out, st_log):
    with pytest.raises(RuntimeError, match="Not authenticated"):
        bq.run_query("proj", "SELECT 1")


def test_signed_out_dry_run_returns_an_error_dict(signed_out, st_log):
    result = bq.dry_run("proj", "SELECT 1")
    assert result["error"].startswith("Not authenticated")
    assert result["display"] == "N/A" and result["is_dml"] is False


def test_signed_out_monthly_usage_returns_an_error_dict(signed_out, st_log):
    result = bq.get_monthly_usage("proj", "ds")
    assert result["error"].startswith("Not authenticated")
    assert result["used_bytes"] == 0
    assert result["remaining_display"] == "1000.00 GB"
    assert result["permission_denied"] is False


def test_list_projects_needs_no_project_in_the_environment(monkeypatch, tmp_path, st_log):
    """The real DataEngine, before a project is chosen: FOE must not build a
    BigQuery client (which needs a project) just to list projects."""
    from google.oauth2.credentials import Credentials
    import foe.data.engine as foe_engine

    for var in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))  # no gcloud default project

    class FakeProjectsClient:
        def __init__(self, credentials):
            self.credentials = credentials

        def search_projects(self):
            Project = type("Project", (), {})
            p = Project()
            p.project_id, p.display_name = "ga4-prod", "GA4 Production"
            return [p]

    monkeypatch.setattr(foe_engine._resourcemanager_v3, "ProjectsClient", FakeProjectsClient)
    monkeypatch.setattr(bq, "get_credentials", lambda: Credentials(token="user-token"))

    assert bq.list_projects() == {"ga4-prod": "GA4 Production"}
    assert st_log.texts("warning") == ""
