"""Read an uploaded CSV and turn unusable files into a message for the user.

An empty file, a file that can't be parsed, or a file with headers but no data
rows used to crash pages (or fail later with a confusing error). Pages read the
upload through `read_uploaded_csv` and show the returned message instead.
"""
from __future__ import annotations

import csv
from typing import Callable

import pandas as pd

EMPTY_FILE_MESSAGE = (
    "The uploaded file is empty. Upload a CSV with a header row and at least one row of data."
)
NO_ROWS_MESSAGE = (
    "The uploaded file has column headers but no data rows. "
    "Check that you exported the data, not just the headers, and upload it again."
)


def _file_bytes(uploaded_file) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    content = uploaded_file.read()
    uploaded_file.seek(0)
    return content


def read_uploaded_csv(
    uploaded_file, reader: Callable[[object], pd.DataFrame]
) -> tuple[pd.DataFrame | None, str | None]:
    """Read `uploaded_file` with `reader` (the page's own CSV reader).

    Returns (frame, None) when the file holds data, otherwise (None, message).
    """
    content = _file_bytes(uploaded_file)
    if not content.replace(b"\xef\xbb\xbf", b"").strip():
        return None, EMPTY_FILE_MESSAGE

    try:
        df = reader(uploaded_file)
    except pd.errors.EmptyDataError:
        return None, EMPTY_FILE_MESSAGE
    except (pd.errors.ParserError, csv.Error, UnicodeDecodeError, ValueError) as exc:
        return None, (
            f"The uploaded file couldn't be read as a CSV ({exc}). "
            "Check that it is a comma- or semicolon-separated text file."
        )

    if len(df.columns) == 0:
        return None, EMPTY_FILE_MESSAGE
    if len(df) == 0:
        return None, NO_ROWS_MESSAGE
    return df, None
