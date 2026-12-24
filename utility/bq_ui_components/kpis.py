"""KPI checkboxes, with auto-detection of the events a dataset has."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from utility.bq_client import autodetect_kpis

EVENT_KPI_MAP = {
    "purchase": ["kpi_transactions", "kpi_aov"],
    "add_to_cart": ["kpi_add_to_cart"],
    "add_payment_info": ["kpi_ideal"],
    "page_view": ["kpi_login", "kpi_create_account"],
}

KPI_LABELS = {
    "kpi_transactions": "Transactions",
    "kpi_aov": "Average order value",
    "kpi_add_to_cart": "Add to cart",
    "kpi_ideal": "iDEAL payment",
    "kpi_device_split": "Device split (mobile / desktop)",
    "kpi_login": "⚠️ Login page visits",
    "kpi_create_account": "⚠️ Account creation page visits",
}

# Tuples, not sets: the checkboxes are drawn in this order, and a set of
# strings iterates in an order that changes from one Python process to the next.
COST_WARNING_KPIS = ("kpi_login", "kpi_create_account")

ZERO_COST_KPIS = (
    "kpi_transactions", "kpi_aov", "kpi_add_to_cart",
    "kpi_ideal", "kpi_device_split",
)


def render_kpi_checkboxes(
    project: Optional[str],
    dataset: Optional[str],
    start_date: str,
    end_date: str,
    key_prefix: str = "kpi",
    show_device_split: bool = True,
) -> dict[str, bool]:
    st.subheader("KPIs")
    st.caption(
        "Checked KPIs are included in the query. "
        "⚠️ items add a page_view scan and meaningfully increase bytes processed."
    )

    # Auto-detect button
    autodetect_key = f"{key_prefix}_detected_events"
    if st.button(
        "🔍 Auto-detect available KPIs",
        disabled=not project or not dataset,
        key=f"{key_prefix}_autodetect_btn",
    ):
        if project and dataset:  # narrows Optional[str] → str for type checker
            with st.spinner("Scanning for available event types…"):
                found_events = autodetect_kpis(project, dataset, start_date, end_date)
                st.session_state[autodetect_key] = found_events

    detected_events = st.session_state.get(autodetect_key, [])
    if detected_events:
        st.success(f"Detected events: {', '.join(detected_events)}")

    def _is_available(kpi_key: str) -> bool:
        if not detected_events:
            return True  # no detection run yet → all enabled
        for event, kpis in EVENT_KPI_MAP.items():
            if kpi_key in kpis and event not in detected_events:
                return False
        return True

    kpis: dict[str, bool] = {}

    st.markdown("**Standard KPIs** (no extra scan cost)")
    for key in ZERO_COST_KPIS:
        if key == "kpi_device_split" and not show_device_split:
            continue
        available = _is_available(key)
        kpis[key] = st.checkbox(
            KPI_LABELS[key],
            value=True,
            disabled=not available,
            help="Not detected in this dataset." if not available else None,
            key=f"{key_prefix}_{key}",
        )

    st.markdown("**Extended KPIs** (adds page_view to scan — increases bytes processed)")
    for key in COST_WARNING_KPIS:
        available = _is_available(key)
        kpis[key] = st.checkbox(
            KPI_LABELS[key],
            value=False,
            disabled=not available,
            help="Not detected in this dataset." if not available else None,
            key=f"{key_prefix}_{key}",
        )

    return kpis
