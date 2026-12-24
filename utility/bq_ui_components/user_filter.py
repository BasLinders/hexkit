"""The optional user filter: scope the population by page URL or event."""

from __future__ import annotations

from typing import Literal, Optional, cast

import streamlit as st

from utility.bq_client import autodetect_event_names


def render_user_filter(
    project: Optional[str],
    dataset: Optional[str],
    start_date: str,
    end_date: str,
    key_prefix: str,
) -> tuple[Optional[Literal["contains", "regex", "event"]], str]:
    """
    Renders the optional "scope to a subset of users" block, shared by every
    fetch flow that wants to restrict its population to users who did
    something specific during the date range — either visited a matching
    page (URL contains/regex against page_view's page_location) or fired a
    specific event at least once (exact event_name match). Event mode is
    more robust than a URL match whenever the URL itself can't differentiate
    page types (e.g. everything lives behind one route, or a page type is
    only knowable from an event a click handler fires).

    Returns (filter_type, filter_value) — filter_type is None when disabled
    or when enabled but left without a value (a warning is shown either way).
    """
    st.subheader("User filter")
    st.caption(
        "Optional. Scope the population to users who visited a matching page, "
        "or fired a specific event, at any point during the date range."
    )

    enabled = st.toggle("Enable user filter", value=False, key=f"{key_prefix}_filter_enabled")
    if not enabled:
        return None, ""

    filter_type = cast(
        Literal["contains", "regex", "event"],
        st.radio(
            "Filter by",
            options=["contains", "regex", "event"],
            format_func=lambda x: (
                "Page URL — contains" if x == "contains"
                else "Page URL — regex" if x == "regex"
                else "Event"
            ),
            horizontal=True,
            key=f"{key_prefix}_filter_type",
            help=(
                "Page URL: matches page_view's page_location — works well when the "
                "site's URL structure differentiates page types. Event: matches users "
                "who fired a specific event at least once — more robust when the URL "
                "can't tell page types apart."
            ),
        ),
    )

    if filter_type == "event":
        autodetect_key = f"{key_prefix}_filter_detected_events"
        if st.button(
            "🔍 Discover event names",
            disabled=not project or not dataset,
            key=f"{key_prefix}_filter_autodetect_btn",
        ):
            if project and dataset:  # narrows Optional[str] → str for type checker
                with st.spinner("Scanning for distinct event names…"):
                    st.session_state[autodetect_key] = autodetect_event_names(
                        project, dataset, start_date, end_date,
                    )

        detected = st.session_state.get(autodetect_key, [])
        if detected:
            filter_value = cast(str, st.selectbox(
                "Event name",
                options=detected,
                key=f"{key_prefix}_filter_event_select",
                help="Users who fired this event at least once during the date range are included.",
            ))
        else:
            st.caption("ℹ️ Click 'Discover event names' above, or type one in manually below.")
            filter_value = st.text_input(
                "Event name",
                placeholder="e.g. view_item, sign_up, video_start",
                key=f"{key_prefix}_filter_event_value",
                help="Must exactly match a GA4 event_name value. Case-sensitive.",
            )
    else:
        filter_value = st.text_input(
            "Filter value",
            placeholder=".html  |  /products/  |  \\.html$",
            key=f"{key_prefix}_filter_page_value",
            help=(
                "The string or pattern to match against page_location. "
                "Contains example: '/products/shoes/'. "
                "Regex example: '/(product|category)/'. Matching is case-sensitive."
            ),
        )

    if not filter_value.strip():
        st.warning("Enter a filter value (or event name) above, or disable the filter.")
        return None, ""

    return filter_type, filter_value.strip()
