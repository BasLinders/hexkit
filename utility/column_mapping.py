"""Let users map their CSV headers onto the columns a page expects.

Pages used to require exact header names (or guessed by keyword), and a file
whose headers didn't match either stopped with an error or crashed, for
example when two headers both contained "variant" and were renamed to the same
name. This module suggests a mapping from the headers, lets the user confirm or
change it, and renames the chosen columns to the names the page works with.

The pure functions (`normalize_header`, `suggest_mapping`, `mapping_errors`,
`apply_mapping`) are testable without Streamlit; `render_column_mapper` is the
UI.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import pandas as pd

NOT_IN_FILE = "— not in my file —"


@dataclass(frozen=True)
class ColumnSpec:
    """A column the page needs.

    key:      the name the page uses for it after mapping.
    label:    what the user sees in the mapping form.
    required: whether the page can run without it.
    aliases:  other exact header names that mean the same thing.
    keywords: substrings that make a header a likely match.
    help:     optional tooltip text.
    """

    key: str
    label: str
    required: bool = True
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    help: str | None = None
    _norm_names: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        names = (self.key, *self.aliases)
        object.__setattr__(self, "_norm_names", tuple(normalize_header(n) for n in names))


def normalize_header(name) -> str:
    """Lowercase, drop a byte-order mark and surrounding space, and turn runs of
    spaces, dashes and dots into one underscore ("Purchase Revenue" ->
    "purchase_revenue")."""
    text = str(name).replace("﻿", "").strip().lower()
    return re.sub(r"[\s\-.]+", "_", text)


def suggest_mapping(columns, specs) -> dict[str, str | None]:
    """Guess which header holds each spec: exact matches (on the key or an
    alias, after normalising) first for every spec, then keyword matches. A
    header is used for at most one spec."""
    columns = list(columns)
    normed = {col: normalize_header(col) for col in columns}
    mapping: dict[str, str | None] = {spec.key: None for spec in specs}
    used: set[str] = set()

    for spec in specs:
        for col in columns:
            if col not in used and normed[col] in spec._norm_names:
                mapping[spec.key] = col
                used.add(col)
                break

    for spec in specs:
        if mapping[spec.key] is not None:
            continue
        for kw in spec.keywords:
            col = next((c for c in columns if c not in used and kw in normed[c]), None)
            if col is not None:
                mapping[spec.key] = col
                used.add(col)
                break

    return mapping


def mapping_errors(mapping, specs) -> list[str]:
    """Problems that stop the page: a required column left unmapped, or one
    header chosen for more than one column."""
    errors = []
    for spec in specs:
        if spec.required and not mapping.get(spec.key):
            errors.append(f"Choose the column that holds **{spec.label}**.")
    chosen = [col for col in mapping.values() if col]
    for col in sorted({c for c in chosen if chosen.count(c) > 1}, key=str):
        labels = [s.label for s in specs if mapping.get(s.key) == col]
        errors.append(
            f"Column '{col}' is chosen for more than one field ({', '.join(labels)}). "
            "Pick a different column for each."
        )
    return errors


def apply_mapping(df: pd.DataFrame, mapping) -> pd.DataFrame:
    """Return only the mapped columns, renamed to their keys, in spec order.
    Unmapped columns are dropped so they cannot clash with the page's names."""
    pairs = [(key, col) for key, col in mapping.items() if col]
    out = df[[col for _, col in pairs]].copy()
    out.columns = [key for key, _ in pairs]
    return out


def _widget_prefix(key_prefix: str, columns) -> str:
    # Tie widget state to the file's headers, so a new file with other headers
    # gets fresh suggestions instead of the previous file's choices.
    digest = hashlib.md5("\x1f".join(map(str, columns)).encode()).hexdigest()[:8]
    return f"{key_prefix}_colmap_{digest}"


def render_column_mapper(df: pd.DataFrame, specs, key_prefix: str) -> dict[str, str | None] | None:
    """Show a form for mapping the file's headers onto `specs`.

    The form starts collapsed when the needed columns were recognised and open
    when something needs the user's attention. Returns the mapping when it is
    complete, otherwise shows what is missing and returns None.
    """
    import streamlit as st

    columns = list(df.columns)
    suggested = suggest_mapping(columns, specs)
    # Needs attention when a required column wasn't found, or when the page has
    # optional columns and none of them were (e.g. no KPI column at all).
    optional = [s for s in specs if not s.required]
    all_found = all(suggested[s.key] for s in specs if s.required) and (
        not optional or any(suggested[s.key] for s in optional)
    )
    prefix = _widget_prefix(key_prefix, columns)

    mapping: dict[str, str | None] = {}
    title = "Column mapping" + ("" if all_found else ": please check")
    with st.expander(title, expanded=not all_found):
        st.caption(
            "Tell the app which column in your file holds each field. Your headers "
            "don't need to match the template; columns not listed here are ignored."
        )
        cells = st.columns(min(len(specs), 3))
        for i, spec in enumerate(specs):
            with cells[i % len(cells)]:
                if spec.required:
                    options = columns
                    default = suggested[spec.key]
                    index = columns.index(default) if default is not None else None
                    choice = st.selectbox(
                        spec.label, options, index=index,
                        placeholder="Select a column…",
                        help=spec.help, key=f"{prefix}_{spec.key}",
                    )
                else:
                    options = [NOT_IN_FILE, *columns]
                    default = suggested[spec.key]
                    index = options.index(default) if default is not None else 0
                    choice = st.selectbox(
                        f"{spec.label} (optional)", options, index=index,
                        help=spec.help, key=f"{prefix}_{spec.key}",
                    )
                    if choice == NOT_IN_FILE:
                        choice = None
                mapping[spec.key] = choice

    errors = mapping_errors(mapping, specs)
    if errors:
        for error in errors:
            st.warning(error)
        return None
    return mapping
