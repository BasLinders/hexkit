"""The KPI checkboxes (utility/bq_ui_components/kpis.py)."""

from utility.bq_ui_components import kpis


def test_kpi_checkboxes_are_drawn_in_a_fixed_order(st_log):
    chosen = kpis.render_kpi_checkboxes("proj", "ds", "2026-09-01", "2026-09-20", key_prefix="k")

    labels = [c.text for c in st_log if c.method == "checkbox"]
    assert labels == [
        "Transactions", "Average order value", "Add to cart", "iDEAL payment",
        "Device split (mobile / desktop)", "⚠️ Login page visits", "⚠️ Account creation page visits",
    ]
    assert list(chosen) == list(kpis.ZERO_COST_KPIS) + list(kpis.COST_WARNING_KPIS)


def test_device_split_can_be_left_out(st_log):
    chosen = kpis.render_kpi_checkboxes("proj", "ds", "a", "b", key_prefix="k", show_device_split=False)

    assert "kpi_device_split" not in chosen
