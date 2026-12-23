"""Airtable helpers shared by Step 4 (record lookup) and Step 5 (send)."""

from typing import Optional

import streamlit as st

from utility.airtable_client import list_bases, list_tables
from utility.automation_engine import guess_field_by_hints


# Each is tried via guess_field_by_hints — exact match first, then a
# normalized (spaces/punctuation stripped) exact match, then a normalized
# substring match — so naming variants (incl. Dutch, since these bases
# aren't necessarily English) still resolve without an exact hint hit.
# Deliberately excludes a bare "id" hint: guess_field_by_hints' last-resort
# substring pass would then match *any* field whose name merely contains
# "id" — e.g. a platform-specific "Convert-ID" field that stores a
# differently-formatted value — and silently search on that instead of the
# actual numeric "Experiment ID" field this lookup needs.
_ID_FIELD_HINTS = ("experiment id", "experiment_id", "test id", "test_id")


def guess_id_field(fields: list[str]) -> Optional[str]:
    """Best-effort default for 'which field identifies existing records' —
    e.g. an Airtable autonumber field named 'Experiment ID'."""
    return guess_field_by_hints(_ID_FIELD_HINTS, fields)


_HYPOTHESIS_FIELD_HINTS = ("hypothesis", "hypothese")


def guess_hypothesis_field(fields: list[str]) -> Optional[str]:
    return guess_field_by_hints(_HYPOTHESIS_FIELD_HINTS, fields)


_CUSTOM_CODE_FIELD_HINTS = (
    "custom code", "code", "custom js", "js code", "code snippet", "aangepaste code",
)


def guess_custom_code_field(fields: list[str]) -> Optional[str]:
    return guess_field_by_hints(_CUSTOM_CODE_FIELD_HINTS, fields)


def load_bases(api_key: str) -> Optional[dict]:
    """The bases this token can see ({base_id: name}), cached per token.

    Shows why and returns None when they can't be listed or there are none.
    """
    if st.session_state.get("airtable_bases_for_key") != api_key:
        with st.spinner("Loading Airtable bases…"):
            result = list_bases(api_key)
        if not result["ok"]:
            st.error(f"Couldn't list Airtable bases: {result['error']}")
            return None
        st.session_state["airtable_bases_cache"] = result["bases"]
        st.session_state["airtable_bases_for_key"] = api_key

    bases: dict = st.session_state.get("airtable_bases_cache", {})
    if not bases:
        st.warning("This token can't see any bases — check its access under Airtable's token settings.")
        return None
    return bases


def load_tables(api_key: str, base_id: str, base_name: str) -> Optional[list]:
    """The base's tables, cached per base. Shows the error and returns None
    when they can't be listed; an empty list means the base has no tables."""
    tables_cache_key = f"airtable_tables_{base_id}"
    if tables_cache_key not in st.session_state:
        with st.spinner(f"Loading tables for {base_name}…"):
            result = list_tables(api_key, base_id)
        if not result["ok"]:
            st.error(f"Couldn't list tables in {base_name}: {result['error']}")
            return None
        st.session_state[tables_cache_key] = result["tables"]
    return st.session_state.get(tables_cache_key, [])
