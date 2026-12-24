"""pages/user_level_analysis.py: the shell around utility/user_level_analysis_ui."""

import io
from types import SimpleNamespace

import pytest

import pages.user_level_analysis as page
from utility.user_level_analysis_ui.settings import AnalysisSettings

CSV = b"experience_variant_label,purchase_revenue\nA,0\nA,12.5\nB,0\nB,30\n"


@pytest.mark.parametrize("pressed", [True, False])
def test_run_analyses_with_the_chosen_settings_only_when_the_button_is_pressed(
    st_log, monkeypatch, pressed,
):
    settings = SimpleNamespace(detect_k=3, unit="per_visitor")
    calls = []
    monkeypatch.setattr(page.st, "file_uploader", lambda *a, **k: io.BytesIO(CSV), raising=False)
    monkeypatch.setattr(page.st, "selectbox", lambda *a, **k: "purchase_revenue", raising=False)
    monkeypatch.setattr(page.st, "button", lambda *a, **k: pressed, raising=False)
    monkeypatch.setattr(page, "render_column_mapper", lambda raw, specs, key_prefix: {})
    monkeypatch.setattr(page, "apply_mapping", lambda raw, mapping: raw)
    monkeypatch.setattr(page, "render_settings", lambda df, kpi: settings)
    monkeypatch.setattr(page, "scan_outliers",
                        lambda df, kpi, k: calls.append(("scan", kpi, k)) or "mask")
    monkeypatch.setattr(page, "render_raw_charts",
                        lambda df, kpi, unit: calls.append(("charts", kpi, unit)))
    monkeypatch.setattr(page, "run_analysis",
                        lambda df, s, mask: calls.append(("analysis", s, mask)))

    page.run()

    expected = [("scan", "purchase_revenue", 3), ("charts", "purchase_revenue", "per_visitor")]
    if pressed:
        expected.append(("analysis", settings, "mask"))
    assert calls == expected


def _settings(**overrides):
    base = dict(
        kpi="purchase_revenue", unit="per_visitor", control_label="A",
        include_business_case=False, test_duration_days=None, visitor_counts=None,
        approach="Heuristic (Auto-detect)", count_max_unique=50, count_max_unique_ratio=5.0,
        outlier_handling="None", method=None, outlier_stdev=None, percentile=None,
    )
    return AnalysisSettings(**{**base, **overrides})


def test_outlier_detection_uses_the_chosen_sd_count_else_five():
    assert _settings(method="Standard Deviation", outlier_stdev=3).detect_k == 3
    assert _settings(method="Percentile", percentile=95).detect_k == 5
    assert _settings().detect_k == 5
