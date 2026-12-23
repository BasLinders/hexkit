"""Step 5 — Send results to Airtable (and download them as JSON)."""

import json
from typing import Optional

import streamlit as st

from utility.airtable_client import get_credentials, push_record, update_record, search_records
from utility.automation_engine import FIELD_LABELS, default_field_map, apply_field_map

from ._airtable import guess_id_field, load_bases, load_tables


_ALWAYS_CREATE = "— Always create new —"
_CREATE_NEW = "+ Create new record"


def _render_json_download(payload: dict):
    st.download_button(
        "⬇️ Download raw result as JSON",
        data=json.dumps(payload, indent=2).encode(),
        file_name="automation_payload.json",
        mime="application/json",
    )


def _render_back_to_results_button():
    if st.button("← Back to conclusion"):
        st.session_state["auto_stage"] = 4
        st.rerun()


def _render_footer(payload: dict):
    """The JSON download and Back button every exit of this step ends with."""
    st.divider()
    _render_json_download(payload)
    _render_back_to_results_button()


def render_stage_send():
    payload = st.session_state.get("auto_payload")
    if payload is None:
        st.session_state["auto_stage"] = 4
        st.rerun()
        return

    st.subheader("Step 5 — Send results")

    st.markdown("#### Airtable")
    creds = get_credentials()
    api_key = creds["api_key"]

    if not api_key:
        st.warning(
            "No Airtable token is configured — set `AIRTABLE_API_KEY` in Streamlit secrets "
            "(a single personal access token with the `schema.bases:read` scope, granted "
            "access to every base/workspace results should be sent to). It's an operational "
            "secret, not something entered here."
        )
        _render_footer(payload)
        return

    bases = load_bases(api_key)
    if bases is None:
        _render_footer(payload)
        return

    lookup_resolved = st.session_state.get("auto_lookup_resolved") or {}
    selected_base_ids = _render_base_picker(bases, creds, lookup_resolved)
    if not selected_base_ids:
        st.info("Select at least one base above to continue.")
        _render_footer(payload)
        return

    tables_by_base: dict[str, list] = {}
    for base_id in selected_base_ids:
        tables = load_tables(api_key, base_id, bases.get(base_id, base_id))
        if tables is None:
            _render_footer(payload)
            return
        tables_by_base[base_id] = tables

    st.divider()
    st.markdown("#### Tables, record lookup, and field mapping")
    st.caption(
        "Pick tables per base. For each table, either find an existing record "
        "to append this result to, or create a new one. Field mapping is "
        "remembered per base/table, so you only need to set it up once."
    )

    # One entry per (base, table) the user wants to send to, across every
    # selected base — each carries its own create/update mode and fields.
    send_plan: list[dict] = []
    for base_id, base_tab in zip(selected_base_ids, st.tabs([bases.get(b, b) for b in selected_base_ids])):
        with base_tab:
            send_plan += _render_base_tables(
                base_id, tables_by_base[base_id], payload, lookup_resolved, api_key,
            )

    if not send_plan:
        st.info(
            "Select at least one table above, and either provide a description "
            "(new record) or pick an existing record to update, to continue."
        )
        _render_footer(payload)
        return

    _render_send_button(send_plan, bases, selected_base_ids, api_key)

    st.divider()
    st.markdown("#### Other destinations")
    st.caption("More destinations (Slack, HubSpot, …) can be wired in here later.")

    _render_footer(payload)


def _render_base_picker(bases: dict, creds: dict, lookup_resolved: dict) -> list[str]:
    base_ids = list(bases.keys())
    prior_bases = st.session_state.get("airtable_base_ids") or (
        [creds["base_id"]] if creds["base_id"] in base_ids else []
    ) or (
        # Nothing picked here yet — default to whatever base Step 4 already
        # resolved this experiment's record to, so it doesn't need picking twice.
        [lookup_resolved["base_id"]] if lookup_resolved.get("base_id") in base_ids else []
    )
    default_bases = [b for b in prior_bases if b in base_ids] or base_ids[:1]
    return st.multiselect(
        "Send to (base(s))",
        options=base_ids,
        default=default_bases,
        format_func=lambda bid: bases.get(bid, bid),
        key="airtable_base_ids",
        help="Pick every base that should receive this result. Each base gets its "
             "own table selection and field mapping below.",
    )


def _render_base_tables(
    base_id: str, tables: list, payload: dict, lookup_resolved: dict, api_key: str,
) -> list[dict]:
    """One base's tab: its table picker and a tab per selected table.
    Returns the send-plan entries for this base."""
    if not tables:
        st.warning("This base has no tables.")
        return []

    table_names = [t["name"] for t in tables]
    names_key = f"airtable_table_names_{base_id}"
    stored_selection = st.session_state.get(names_key, [])
    experiment_tables = [n for n in table_names if n.lower() == "experiments"] or [
        n for n in table_names if "experiments" in n.lower()
    ]
    # If Step 4 already resolved this base to a specific table, prefer
    # that over the generic "experiment(s)"-named-table guess.
    lookup_table_name = (
        [lookup_resolved["table_name"]]
        if lookup_resolved.get("base_id") == base_id
        and lookup_resolved.get("table_name") in table_names
        else []
    )
    default_selection = (
        [n for n in stored_selection if n in table_names]
        or lookup_table_name
        or experiment_tables
        or table_names[:1]
    )
    selected_names = st.multiselect(
        "Tables — send this result to each one selected",
        options=table_names,
        default=default_selection,
        key=names_key,
    )
    selected_tables = [t for t in tables if t["name"] in selected_names]

    plan: list[dict] = []
    for tab, table in zip(st.tabs(selected_names), selected_tables):
        with tab:
            entry = _render_table_target(base_id, table, payload, lookup_resolved, api_key)
            if entry is not None:
                plan.append(entry)
    return plan


def _render_table_target(
    base_id: str, table: dict, payload: dict, lookup_resolved: dict, api_key: str,
) -> Optional[dict]:
    """Record choice, description and field mapping for one table.
    Returns its send-plan entry, or None while it isn't ready to send."""
    lookup_key = f"airtable_lookup_{base_id}_{table['id']}"
    mode, record_id = _render_record_target(lookup_key, base_id, table, lookup_resolved, api_key)

    description = ""
    if mode == "create":
        description = st.text_input(
            "Short description for this new record",
            key=f"{lookup_key}_description",
            help="Required when creating a new record — shows up as a "
                 "mappable field below, same as the computed results.",
        )
        if not description.strip():
            st.warning(
                "Enter a short description (or search for an existing "
                "record above) to enable sending for this table."
            )

    table_payload = dict(payload)
    if mode == "create" and description.strip():
        table_payload["description"] = description.strip()

    field_map = _render_field_mapping(base_id, table, table_payload)

    if mode == "update" or description.strip():
        return {
            "base_id": base_id,
            "table": table,
            "mode": mode,
            "record_id": record_id,
            "fields": apply_field_map(table_payload, field_map),
        }
    return None


def _render_record_target(
    lookup_key: str, base_id: str, table: dict, lookup_resolved: dict, api_key: str,
) -> tuple[str, Optional[str]]:
    """Whether to update an existing record or create one. Returns (mode, record_id)."""
    is_lookup_resolved_table = (
        lookup_resolved.get("base_id") == base_id
        and lookup_resolved.get("table_id") == table["id"]
    )
    resolved_has_record = is_lookup_resolved_table and bool(lookup_resolved.get("record_id"))

    st.markdown("**Existing record**")

    # The full search-and-pick UI is skipped when Step 4 already resolved a
    # record for this exact (base, table) — re-asking the same search here
    # would just repeat a question the user already answered — unless they
    # explicitly want to target a different record than the one used for
    # the Hypothesis check.
    if resolved_has_record:
        id_field = lookup_resolved["id_field"]
        record_id = lookup_resolved["record_id"]
        record_fields = lookup_resolved.get("record_fields") or {}
        id_value = record_fields.get(id_field, "(blank)")
        st.success(
            f"Using the record found in Step 4 — **{id_value}** "
            f"(…{record_id[-6:]})."
        )
        if not st.checkbox(
            "Search for a different record instead",
            key=f"{lookup_key}_override_step4",
        ):
            return "update", record_id

    # Only for the (base, table) Step 4 resolved its record lookup to.
    if is_lookup_resolved_table and lookup_resolved.get("id_field"):
        _seed_from_step4(lookup_key, lookup_resolved)

    record_id = _render_record_picker(lookup_key, base_id, table, api_key)
    if record_id is None:
        return "create", None
    return "update", record_id


def _seed_from_step4(lookup_key: str, lookup_resolved: dict):
    """
    Pre-seeds this exact (base, table)'s lookup widgets from Step 4's
    already-resolved record — before they're created, so the user doesn't
    have to pick the ID field or search again for something already found.
    Only seeds keys that don't exist yet, so it never clobbers a choice the
    user has since changed.
    """
    idfield_key = f"{lookup_key}_idfield"
    if idfield_key not in st.session_state:
        st.session_state[idfield_key] = lookup_resolved["id_field"]
    if not lookup_resolved.get("record_id"):
        return
    term_key = f"{lookup_key}_term"
    if term_key not in st.session_state and lookup_resolved.get("search_term"):
        st.session_state[term_key] = lookup_resolved["search_term"]
    results_key = f"{lookup_key}_results"
    if results_key not in st.session_state:
        st.session_state[results_key] = [{
            "id": lookup_resolved["record_id"],
            "fields": lookup_resolved.get("record_fields") or {},
        }]
    choice_key = f"{lookup_key}_choice"
    if choice_key not in st.session_state:
        record_fields = lookup_resolved.get("record_fields") or {}
        id_value = record_fields.get(lookup_resolved["id_field"], "(blank)")
        st.session_state[choice_key] = (
            f"{id_value}  ·  …{lookup_resolved['record_id'][-6:]}"
        )


def _render_record_picker(lookup_key: str, base_id: str, table: dict, api_key: str) -> Optional[str]:
    """Search for an existing record. Returns its id, or None to create a new one."""
    id_field_options = [_ALWAYS_CREATE] + table["fields"]
    idfield_key = f"{lookup_key}_idfield"
    # index= only applies the very first time this key is rendered — passing
    # it alongside a key that's already in session_state (e.g. pre-seeded
    # from Step 4) is redundant and Streamlit warns about it, so omit it once
    # the key already has a value.
    default_id_field = guess_id_field(table["fields"])
    default_idx = (
        id_field_options.index(default_id_field)
        if default_id_field in id_field_options else 0
    )
    id_field = st.selectbox(
        "Field to search on (e.g. an experiment ID Airtable generated)",
        options=id_field_options,
        **({} if idfield_key in st.session_state else {"index": default_idx}),
        key=idfield_key,
    )
    if id_field == _ALWAYS_CREATE:
        return None

    search_col, btn_col = st.columns([3, 1])
    with search_col:
        search_term = st.text_input(
            "Search for existing record (matches part of the ID)",
            key=f"{lookup_key}_term",
        )
    with btn_col:
        st.write("")
        search_clicked = st.button("🔍 Search", key=f"{lookup_key}_btn")

    if search_clicked and search_term.strip():
        with st.spinner("Searching…"):
            result = search_records(
                base_id, table["id"], api_key, id_field, search_term.strip(),
            )
        if result["ok"]:
            st.session_state[f"{lookup_key}_results"] = result["records"]
        else:
            st.error(f"Search failed: {result['error']}")

    matches = st.session_state.get(f"{lookup_key}_results", [])
    match_options = [_CREATE_NEW] + [
        f"{r['fields'].get(id_field, '(blank)')}  ·  …{r['id'][-6:]}"
        for r in matches
    ]
    choice = st.selectbox(
        "Record to update", options=match_options,
        key=f"{lookup_key}_choice",
        help="Pick a match to append this result to it, or keep "
             "'Create new record' to add a new row instead.",
    )
    if choice == _CREATE_NEW:
        return None
    return matches[match_options.index(choice) - 1]["id"]


def _render_field_mapping(base_id: str, table: dict, table_payload: dict) -> dict:
    """Which Airtable field each result key goes to, remembered per base/table."""
    st.markdown("**Field mapping**")
    field_options = ["— Skip —"] + table["fields"]
    mapping_key = f"airtable_fieldmap_{base_id}_{table['id']}"
    stored_mapping: dict = st.session_state.get(mapping_key, {})

    defaults = default_field_map(list(table_payload), table["fields"], stored_mapping)
    field_map: dict = {}
    for key in table_payload:
        label = FIELD_LABELS.get(key, key)
        default = defaults.get(key)
        field_default_idx = field_options.index(default) if default in field_options else 0
        chosen = st.selectbox(
            label, options=field_options, index=field_default_idx,
            key=f"{mapping_key}_{key}",
        )
        if chosen != "— Skip —":
            field_map[key] = chosen

    st.session_state[mapping_key] = field_map

    # apply_field_map has no way to detect this: two internal keys mapped to
    # the same Airtable field silently collapse to whichever one dict
    # iteration processes last, dropping the other's value with no error.
    # Only a UI-level warning can catch it, since the collision only exists
    # at the point the user picks the mapping.
    chosen_fields = list(field_map.values())
    dupes = sorted({f for f in chosen_fields if chosen_fields.count(f) > 1})
    if dupes:
        dupe_list = ", ".join(dupes)
        st.warning(
            f"Multiple result fields are mapped to the same Airtable column "
            f"({dupe_list}) — only one value will actually be sent for each, "
            "silently dropping the rest. Fix the mapping above before sending."
        )
    return field_map


def _render_send_button(send_plan: list[dict], bases: dict, selected_base_ids: list[str], api_key: str):
    ready_plan = [p for p in send_plan if p["fields"]]
    skipped_plan = [p for p in send_plan if not p["fields"]]

    def _label(p: dict) -> str:
        base_name = bases.get(p["base_id"], p["base_id"])
        verb = "update existing" if p["mode"] == "update" else "create new"
        return f"{base_name} → {p['table']['name']} ({verb})"

    with st.expander("Preview what will be sent", expanded=False):
        st.json({_label(p): p["fields"] for p in send_plan})

    if not st.button("🚀 Send to Airtable", type="primary", disabled=not ready_plan):
        return
    with st.spinner(f"Sending to {len(ready_plan)} table(s) across {len(selected_base_ids)} base(s)…"):
        send_results = [
            (
                _label(p),
                update_record(p["base_id"], p["table"]["id"], api_key, p["record_id"], p["fields"])
                if p["mode"] == "update"
                else push_record(p["base_id"], p["table"]["id"], api_key, p["fields"]),
            )
            for p in ready_plan
        ]
    for name, result in send_results:
        if result["ok"]:
            verb = "updated" if "update existing" in name else "created"
            st.success(f"{name}: record {verb} ({result['record_id']})")
        else:
            st.error(f"{name}: {result['error']}")
    if skipped_plan:
        skipped_names = ", ".join(_label(p) for p in skipped_plan)
        st.caption(f"Skipped (no fields mapped): {skipped_names}")
