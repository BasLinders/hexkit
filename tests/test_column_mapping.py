"""Tests for mapping uploaded CSV headers onto the columns a page expects."""
import io

import pandas as pd

from utility.column_mapping import (
    ColumnSpec,
    apply_mapping,
    mapping_errors,
    normalize_header,
    suggest_mapping,
)
from utility.user_level_analysis_ui import data

SPECS = [
    ColumnSpec("experience_variant_label", "Variant label",
               keywords=("variant", "group")),
    ColumnSpec("purchase_revenue", "Revenue", required=False,
               aliases=("revenue",), keywords=("revenue", "sales")),
    ColumnSpec("profit", "Profit", required=False, keywords=("profit",)),
]


def test_normalize_header_handles_case_spaces_and_bom():
    assert normalize_header("﻿ Purchase Revenue ") == "purchase_revenue"
    assert normalize_header("purchase-revenue") == "purchase_revenue"


def test_exact_template_headers_map_to_themselves():
    cols = ["experience_variant_label", "purchase_revenue", "profit"]
    assert suggest_mapping(cols, SPECS) == dict(zip(cols, cols))


def test_differently_named_headers_are_suggested():
    mapping = suggest_mapping(["Test Group", "Total Sales", "user_id"], SPECS)
    assert mapping == {
        "experience_variant_label": "Test Group",
        "purchase_revenue": "Total Sales",
        "profit": None,
    }


def test_exact_match_wins_over_keyword_match():
    # "variant_id" contains the keyword, but the exact header is preferred.
    mapping = suggest_mapping(["variant_id", "experience_variant_label"], SPECS)
    assert mapping["experience_variant_label"] == "experience_variant_label"


def test_a_header_is_suggested_for_at_most_one_field():
    specs = [ColumnSpec("a", "A", keywords=("rev",)), ColumnSpec("b", "B", keywords=("rev",))]
    assert suggest_mapping(["revenue"], specs) == {"a": "revenue", "b": None}


def test_missing_required_and_duplicate_choices_are_errors():
    assert len(mapping_errors({"experience_variant_label": None}, SPECS)) == 1
    errors = mapping_errors(
        {"experience_variant_label": "x", "purchase_revenue": "x", "profit": None}, SPECS
    )
    assert len(errors) == 1 and "more than one field" in errors[0]
    assert mapping_errors(
        {"experience_variant_label": "x", "purchase_revenue": None, "profit": None}, SPECS
    ) == []


def test_apply_mapping_renames_and_drops_unmapped_columns():
    df = pd.DataFrame({"grp": ["A"], "variant_id": [1], "rev": [2.0]})
    out = apply_mapping(df, {"experience_variant_label": "grp", "purchase_revenue": "rev", "profit": None})
    assert list(out.columns) == ["experience_variant_label", "purchase_revenue"]


def test_two_variant_like_headers_no_longer_crash_user_level_preprocessing():
    # Previously both headers were renamed to experience_variant_label, giving a
    # duplicate column that crashed pd.Categorical.
    csv = b"variant_id,variant_name,Revenue (EUR)\n1,A,10\n2,B,0\n"
    raw = data.read_csv_cached(io.BytesIO(csv))
    mapping = suggest_mapping(raw.columns, data.COLUMN_SPECS)
    mapping["experience_variant_label"] = "variant_name"  # the user's pick
    assert mapping["purchase_revenue"] == "Revenue (EUR)"

    df, errors, _ = data.preprocess_data(apply_mapping(raw, mapping))
    assert errors == []
    assert list(df["experience_variant_label"]) == ["A", "B"]
    assert list(df["purchase_revenue"]) == [10.0, 0.0]
