"""pages/experiment_analysis.py: the shell around utility/experiment_analysis_ui."""

import pytest

import pages.experiment_analysis as page

FLOWS = {
    "Frequentist Analysis": "render_frequentist_analysis",
    "Bayesian Analysis": "render_bayesian_analysis",
}


@pytest.mark.parametrize("method", FLOWS)
def test_run_renders_only_the_chosen_method(st_log, monkeypatch, method):
    called = []
    for name in FLOWS.values():
        monkeypatch.setattr(page, name, lambda name=name: called.append(name))
    documented = []
    monkeypatch.setattr(page, "display_dynamic_documentation", documented.append)
    monkeypatch.setattr(page.st, "radio", lambda *args, **kwargs: method, raising=False)

    page.run()

    assert called == [FLOWS[method]]
    assert documented == [method]


def test_run_sets_the_input_defaults(st_log, session_state, monkeypatch):
    for name in FLOWS.values():
        monkeypatch.setattr(page, name, lambda: None)
    monkeypatch.setattr(page.st, "radio", lambda *args, **kwargs: "Frequentist Analysis", raising=False)

    page.run()

    assert session_state["num_variants"] == 2
    assert session_state["visitor_counts"] == [0, 0]
