"""Locale-aware parsing of numeric CSV columns.

European exports (e.g. "2942,37" or "1.234,56") use a decimal comma. A plain
``pd.to_numeric(..., errors="coerce")`` turns every such value into NaN, and a
following ``fillna(0)`` then silently erases those rows' values: in the
Verfwinkel PDP test this dropped 6,824 of 7,092 orders from the analysis.

``parse_numeric_column`` detects the decimal separator per column and reports
values that still fail to parse instead of hiding them, so the caller can stop
with a clear error.
"""

from dataclasses import dataclass, field
import re

import pandas as pd

# Currency symbols and (non-breaking) spaces that may surround or group numbers.
_STRIP_RE = r"[€$£\s  ]"
# A value whose only separator could be a thousands separator, e.g. "1,500"
# or "12.345.678". On its own it does not say which separator is the decimal.
_AMBIGUOUS_COMMA_RE = re.compile(r"^[-+]?\d{1,3}(,\d{3})+$")
_AMBIGUOUS_DOT_RE = re.compile(r"^[-+]?\d{1,3}(\.\d{3})+$")


@dataclass
class NumericParseResult:
    values: pd.Series          # parsed floats; blanks stay NaN
    decimal: str = "."         # detected decimal separator
    n_blank: int = 0           # empty / missing cells
    invalid_examples: list = field(default_factory=list)
    n_invalid: int = 0         # non-empty cells that could not be parsed
    error: str | None = None   # set when the column format can't be decided


def _detect_decimal(s: pd.Series) -> tuple[str | None, str | None]:
    """Return (decimal_separator, error) for a series of stripped strings."""
    votes = set()
    has_comma = s.str.contains(",", regex=False)
    has_dot = s.str.contains(".", regex=False)

    both = s[has_comma & has_dot]
    for v in both:
        votes.add("," if v.rfind(",") > v.rfind(".") else ".")

    comma_only = s[has_comma & ~has_dot]
    if (~comma_only.str.match(_AMBIGUOUS_COMMA_RE)).any():
        votes.add(",")
    dot_only = s[has_dot & ~has_comma]
    if (~dot_only.str.match(_AMBIGUOUS_DOT_RE)).any():
        votes.add(".")

    if len(votes) > 1:
        return None, ("mixes decimal commas and decimal points (e.g. "
                      "'1234,56' and '1234.56'); export it with one format")
    if votes:
        return votes.pop(), None
    if len(comma_only):
        # Every comma value looks like "1,500": could be 1.5 or 1500.
        return None, (f"has values like '{comma_only.iloc[0]}' where it's unclear "
                      "whether the comma is a decimal or thousands separator; "
                      "export it with decimal points and no thousands separators")
    return ".", None


def parse_numeric_column(series: pd.Series) -> NumericParseResult:
    """Parse a CSV column to floats, detecting decimal comma vs decimal point."""
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype(float)
        return NumericParseResult(values=values, n_blank=int(values.isna().sum()))

    raw = series.astype("string")
    s = raw.str.replace(_STRIP_RE, "", regex=True)
    blank = s.isna() | (s == "")
    filled = s[~blank]

    decimal, error = _detect_decimal(filled)
    if error:
        return NumericParseResult(values=pd.Series(float("nan"), index=series.index),
                                  n_blank=int(blank.sum()), error=error)

    thousands = "." if decimal == "," else ","
    normalised = filled.str.replace(thousands, "", regex=False)
    if decimal == ",":
        normalised = normalised.str.replace(",", ".", regex=False)

    parsed = pd.to_numeric(normalised, errors="coerce").astype(float)
    invalid_mask = parsed.isna()
    values = pd.Series(float("nan"), index=series.index)
    values[~blank] = parsed

    return NumericParseResult(
        values=values,
        decimal=decimal,
        n_blank=int(blank.sum()),
        n_invalid=int(invalid_mask.sum()),
        invalid_examples=raw[~blank][invalid_mask].head(5).tolist(),
    )


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that are entirely numbers (e.g. decimal-comma
    values like "41230,50") to floats. Columns with any non-numeric value
    (labels, dates) are left untouched."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        res = parse_numeric_column(df[col])
        if not res.error and not res.n_invalid and res.n_blank < len(df):
            df[col] = res.values
    return df
