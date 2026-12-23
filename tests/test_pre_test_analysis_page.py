"""pages/pre_test_analysis.py: the shell around utility/pre_test_analysis_ui."""

import pytest

import pages.pre_test_analysis as page

MODES = {
    "Calculate MDE based on Runtime": "render_mde_mode",
    "Calculate Sample Size based on MDE": "render_sample_size_mode",
    "Calculate Power for Desired Lift": "render_power_mode",
    "Seasonal (Prophet Forecast)": "render_seasonal_mode",
}

KPIS = {
    "Binomial (conversion rate)": "Binomial",
    "Continuous (revenue, items per order, …)": "Continuous",
}


@pytest.mark.parametrize("kpi_choice", KPIS)
@pytest.mark.parametrize("mode", MODES)
def test_run_renders_only_the_chosen_mode_for_the_chosen_kpi(st_log, monkeypatch, mode, kpi_choice):
    called = []
    for name in MODES.values():
        monkeypatch.setattr(page, name, lambda kpi_type, name=name: called.append((name, kpi_type)))
    monkeypatch.setattr(page.st, "radio", lambda *args, **kwargs: kpi_choice, raising=False)
    monkeypatch.setattr(page.st, "selectbox", lambda *args, **kwargs: mode, raising=False)

    page.run()

    assert called == [(MODES[mode], KPIS[kpi_choice])]
