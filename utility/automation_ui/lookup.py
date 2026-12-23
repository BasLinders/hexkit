"""Step 4's lookup of the experiment's Airtable record (Hypothesis, Custom Code)."""

from typing import Optional

import streamlit as st

from utility.airtable_client import get_credentials, push_record, search_records

from ._airtable import guess_hypothesis_field, guess_id_field, load_bases, load_tables


def _render_lookup_base_table_picker(api_key: str) -> tuple[Optional[str], Optional[dict]]:
    """
    Lets the user pick which Airtable base/table holds this experiment's
    tracking record, via the same live discovery the Send step uses.

    get_credentials()'s base_id/table_name are NOT usable here: they only
    ever reflect Step 5's own selections (airtable_base_ids /
    airtable_table_names_{base_id}, both plural/multi-base since the
    multi-base send refactor) or a legacy AIRTABLE_BASE_ID/AIRTABLE_TABLE_NAME
    secret pair the app no longer needs anywhere else -- and since this step
    (4) runs before Send (5) in the wizard, neither is necessarily set yet on
    a fresh run. Shares Step 5's bases/tables cache keys (same underlying
    data) but keeps its own selection keys so the two steps' choices don't
    collide.
    Returns (base_id, table_dict) — table_dict is None until a base with at
    least one table is actually resolved.
    """
    bases = load_bases(api_key)
    if bases is None:
        return None, None

    base_ids = list(bases.keys())
    prior_base = st.session_state.get("auto_lookup_base_id")
    base_id = st.selectbox(
        "Base to check for this experiment's record",
        options=base_ids,
        index=base_ids.index(prior_base) if prior_base in base_ids else 0,
        format_func=lambda bid: bases.get(bid, bid),
        key="auto_lookup_base_id",
    )

    tables = load_tables(api_key, base_id, bases.get(base_id, base_id))
    if tables is None:
        return base_id, None
    if not tables:
        st.warning("This base has no tables.")
        return base_id, None

    table_names = [t["name"] for t in tables]
    prior_table = st.session_state.get("auto_lookup_table_name")
    table_choice = st.selectbox(
        "Table",
        options=table_names,
        index=table_names.index(prior_table) if prior_table in table_names else 0,
        key="auto_lookup_table_name",
    )
    return base_id, next(t for t in tables if t["name"] == table_choice)


def lookup_experiment_record() -> tuple[list[str], Optional[dict], str]:
    """
    Same manual search-and-pick flow Step 5 uses for its "Existing record"
    lookup, just one step earlier: pick which field identifies records, type
    a search term, and confirm a match. Manual rather than automatic off
    Step 1's numeric platform ID, because the field that actually identifies
    a record here (e.g. an autonumber 'Experiment ID') doesn't reliably hold
    that same value — there's no reliable term to search on without the user
    supplying one. Shared by the Hypothesis gate (required, blocks
    generation) and the Custom Code lookup (optional context for Gemini) so
    both reuse one search.
    Returns (table_field_names, matched_record_fields_or_None, message).
    """
    creds = get_credentials()
    api_key = creds["api_key"]

    if not api_key:
        return [], None, (
            "No Airtable token configured (AIRTABLE_API_KEY) — can't look up the experiment record."
        )

    base_id, table = _render_lookup_base_table_picker(api_key)
    if table is None:
        return [], None, "Pick a base and table above to look up the experiment record."

    if not table["fields"]:
        return table["fields"], None, "Selected table has no fields."

    lookup_key = f"auto_ai_lookup_{base_id}_{table['id']}"

    # Persisted so Step 5 can pre-select this same base/table (and, once a
    # record is found below, that same record) instead of making the user
    # pick and search for something already resolved here.
    resolved = {"base_id": base_id, "table_id": table["id"], "table_name": table["name"]}
    st.session_state["auto_lookup_resolved"] = resolved

    idfield_key = f"{lookup_key}_idfield"
    default_id_field = guess_id_field(table["fields"])
    default_idx = (
        table["fields"].index(default_id_field)
        if default_id_field in table["fields"] else 0
    )
    id_field = st.selectbox(
        "Field to search on (e.g. Airtable's own 'Experiment ID')",
        options=table["fields"],
        **({} if idfield_key in st.session_state else {"index": default_idx}),
        key=idfield_key,
    )
    resolved["id_field"] = id_field

    search_term, matches = _render_record_search(lookup_key, base_id, table, api_key, id_field)
    hypothesis_field = guess_hypothesis_field(table["fields"])

    def _match_label(r: dict) -> str:
        id_value = r["fields"].get(id_field, "(blank)")
        has_hyp = bool(hypothesis_field and str(r["fields"].get(hypothesis_field, "")).strip())
        marker = "  ·  ✓ has hypothesis" if has_hyp else ""
        return f"{id_value}  ·  …{r['id'][-6:]}{marker}"

    # Defaults to a match with a filled Hypothesis when more than one comes
    # back — same tie-break as before, just no longer gated behind a
    # multiple-matches warning, since every result here now comes from a
    # term the user typed on purpose rather than an automatic guess.
    default_match = next(
        (r for r in matches if hypothesis_field and str(r["fields"].get(hypothesis_field, "")).strip()),
        matches[0] if matches else None,
    )
    if len(matches) > 1:
        st.info(f"{len(matches)} records matched — confirm which one this experiment's result belongs to.")

    # "+ Create new record" is always on offer alongside whatever matched —
    # covers the experiment not being in Airtable at all yet, not just this
    # particular search term failing to find it. Mirrors Step 5's own
    # "Record to update" picker.
    create_option = "+ Create new record"
    options = [create_option] + [_match_label(r) for r in matches]
    # Scoped per base/table/search-term, not a bare key — an unscoped key
    # would keep the previous pick's value in session_state when the matched
    # candidates change (a different base/table, or a new search term here).
    # Streamlit doesn't error when that stored value no longer matches the
    # new options; it silently resets to the new list's first entry with no
    # indication anything changed, discarding the "prefer a filled
    # Hypothesis" default -- and that silently-reset pick is what pre-seeds
    # Step 5's "existing record to update", risking a result landing on the
    # wrong experiment's record.
    choice_key = f"{lookup_key}_choice_{search_term.strip()}"
    default_index = 1 + matches.index(default_match) if matches else 0
    choice = st.selectbox(
        "Record", options=options,
        **({} if choice_key in st.session_state else {"index": default_index}),
        key=choice_key,
    )

    if choice == create_option:
        _render_create_record(lookup_key, choice_key, base_id, table, api_key)
        return table["fields"], None, (
            "No Airtable record picked yet — search above for an existing "
            "match, or create a new record."
        )

    matched = matches[options.index(choice) - 1]
    message = f"Matched Airtable record: {choice}."

    resolved["record_id"] = matched["id"]
    resolved["record_fields"] = matched["fields"]
    resolved["search_term"] = search_term.strip()
    return table["fields"], matched["fields"], message


def _render_record_search(
    lookup_key: str, base_id: str, table: dict, api_key: str, id_field: str,
) -> tuple[str, list[dict]]:
    """The search box. Returns (search_term, matches so far)."""
    search_col, btn_col = st.columns([3, 1])
    with search_col:
        search_term = st.text_input(
            "Search for this experiment's record (matches part of the value)",
            key=f"{lookup_key}_term",
        )
    with btn_col:
        st.write("")
        search_clicked = st.button("🔍 Search", key=f"{lookup_key}_btn")

    if search_clicked and search_term.strip():
        with st.spinner("Searching…"):
            search_result = search_records(base_id, table["id"], api_key, id_field, search_term.strip())
        if search_result["ok"]:
            st.session_state[f"{lookup_key}_results"] = search_result["records"]
        else:
            st.session_state[f"{lookup_key}_results"] = []
            st.error(f"Airtable lookup failed: {search_result['error']}")

    return search_term, st.session_state.get(f"{lookup_key}_results", [])


def _render_create_record(lookup_key: str, choice_key: str, base_id: str, table: dict, api_key: str):
    st.caption(
        "No record picked — create a blank one now (add its Hypothesis in "
        "Airtable afterward), or search above for an existing match."
    )
    if st.button("➕ Create record in Airtable", key=f"{lookup_key}_create_btn"):
        with st.spinner("Creating record…"):
            create_result = push_record(base_id, table["id"], api_key, {})
        if create_result["ok"]:
            # Seed the results cache with the freshly created record,
            # same shape search_records returns, so it shows up
            # pre-selected on rerun instead of making the user search for
            # what was just made.
            st.session_state[f"{lookup_key}_results"] = [
                {"id": create_result["record_id"], "fields": {}}
            ]
            st.session_state.pop(choice_key, None)
            st.rerun()
        else:
            st.error(f"Couldn't create record: {create_result['error']}")
