"""Reading, mapping and cleaning the uploaded file."""

import csv

import numpy as np
import pandas as pd
import streamlit as st

from utility.column_mapping import ColumnSpec
from utility.numeric_parsing import parse_numeric_column

# Columns this page works with. Headers in the uploaded file don't have to
# match: the user maps them in the column-mapping form.
COLUMN_SPECS = [
    ColumnSpec(
        "experience_variant_label", "Variant label",
        aliases=("variant", "variant_label", "variant_name", "experience_variant"),
        keywords=("variant", "group", "arm", "bucket", "experience"),
        help="The column that says which variant (A, B, control, …) each row belongs to.",
    ),
    ColumnSpec(
        "purchase_revenue", "Revenue", required=False,
        aliases=("revenue",),
        keywords=("revenue", "sales", "spend", "order_value", "amount"),
    ),
    ColumnSpec(
        "total_item_quantity", "Item quantity", required=False,
        aliases=("quantity", "items", "item_quantity"),
        keywords=("quantity", "qty", "items", "units"),
    ),
    ColumnSpec(
        "profit", "Profit", required=False,
        keywords=("profit", "margin"),
    ),
    ColumnSpec(
        "visitor_id", "Visitor id", required=False,
        aliases=("user_pseudo_id", "variant_user_pseudo_id", "user_id", "visitor",
                 "client_id", "customer_id", "unit_id"),
        # Narrow keywords: a wrong guess (e.g. a count column) would break the test.
        keywords=("pseudo_id", "user_id", "visitor_id"),
        help=("The id of the visitor or user that was randomised. Per transaction, a "
              "buyer's orders are then grouped, so repeat orders don't count as "
              "independent."),
    ),
]
UNIT_COL = "visitor_id"
GROUP_COL = 'experience_variant_label'


# Preprocess data
def preprocess_data(df):
    errors = []
    notes = []
    # Columns arrive already renamed by the column-mapping form; normalising
    # here keeps template-shaped files working when called directly.
    df.columns = df.columns.str.strip().str.lower()

    # Validate that experience_variant_label exists
    if 'experience_variant_label' not in df.columns:
        errors.append("Column 'experience_variant_label' is missing after preprocessing. Please check your CSV file.")
        return df, errors, notes  # Prevent further processing

    # Check for missing values in label
    if df['experience_variant_label'].isnull().any():
        errors.append("'experience_variant_label' contains null values.")

    # Ensure categorical variable
    df['experience_variant_label'] = pd.Categorical(df['experience_variant_label'])

    # Parse numeric columns, detecting decimal commas ("2942,37"). Values that
    # can't be parsed stop the analysis: coercing them to 0 would silently turn
    # buyers into non-buyers. Only genuinely empty cells are treated as 0.
    numeric_cols = ['total_item_quantity', 'purchase_revenue', 'profit']
    for col in numeric_cols:
        if col not in df:
            continue
        res = parse_numeric_column(df[col])
        if res.error:
            errors.append(f"Column '{col}' {res.error}.")
            continue
        if res.n_invalid:
            examples = ", ".join(repr(v) for v in res.invalid_examples)
            errors.append(
                f"Column '{col}' has {res.n_invalid:,} value(s) that are not numbers "
                f"(e.g. {examples}). Fix these in your CSV and upload it again."
            )
            continue
        if res.decimal == ",":
            notes.append(f"'{col}' uses a decimal comma; values were read accordingly.")
        if res.n_blank:
            notes.append(f"'{col}' has {res.n_blank:,} empty cell(s), treated as 0.")
        df[col] = res.values.fillna(0)

    return df, errors, notes

def count_visitors_per_variant(df, kpi):
    """Visitors per variant: {label: count}.

    Counted as distinct visitor ids when the file has a visitor id column (a
    buyer with several orders has several rows), otherwise as rows. Needs
    visitor-level data (every visitor, 0 for non-buyers) before zero rows are
    filtered out. Returns None when any variant has no zero rows: the file
    then holds orders only, and counting them would give an order rate of 100%.
    """
    labels = df['experience_variant_label']
    if UNIT_COL in df.columns:
        counts = df[UNIT_COL].groupby(labels, observed=True).nunique()
    else:
        counts = labels.groupby(labels, observed=True).size()
    zeros = (df[kpi] == 0).groupby(labels, observed=True).sum()
    if counts.empty or (zeros == 0).any():
        return None
    return {label: int(n) for label, n in counts.items()}


# Log transform data
def log_transform_data(df, kpi):
    df_copy = df.copy() # Create a copy to avoid SettingWithCopyWarning
    df_copy[kpi] = np.log1p(df_copy[kpi])  # log1p prevents log(0) issues
    return df_copy


@st.cache_data(show_spinner=True)
def read_csv_cached(uploaded_file):
    sample = uploaded_file.read(2048).decode('utf-8', errors='ignore')
    uploaded_file.seek(0)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=';,')
        sep = dialect.delimiter
    except csv.Error:
        sep = ','  # fallback default
    return pd.read_csv(uploaded_file, sep=sep)
