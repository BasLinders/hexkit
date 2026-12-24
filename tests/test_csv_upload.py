"""Tests for turning unusable CSV uploads into a message instead of a crash."""
import io

import pandas as pd
import pytest

from utility.csv_upload import EMPTY_FILE_MESSAGE, NO_ROWS_MESSAGE, read_uploaded_csv
from utility.user_level_analysis_ui import data


def sniffing_reader(f):
    return pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")


READERS = [sniffing_reader, data.read_csv_cached]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("content", [b"", b"\n\n  \n", b"\xef\xbb\xbf"])
def test_empty_file_gives_message(reader, content):
    assert read_uploaded_csv(io.BytesIO(content), reader) == (None, EMPTY_FILE_MESSAGE)


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("content", [b"variant,revenue\n", b"variant;revenue\n\n"])
def test_headers_without_rows_gives_message(reader, content):
    assert read_uploaded_csv(io.BytesIO(content), reader) == (None, NO_ROWS_MESSAGE)


def test_unparseable_file_gives_message():
    def failing_reader(f):
        raise pd.errors.ParserError("Error tokenizing data")

    df, message = read_uploaded_csv(io.BytesIO(b"a,b\n1,2\n"), failing_reader)
    assert df is None and "couldn't be read as a CSV" in message


@pytest.mark.parametrize("reader", READERS)
def test_valid_file_is_returned(reader):
    df, message = read_uploaded_csv(io.BytesIO(b"variant;revenue\nA;1\nB;2\n"), reader)
    assert message is None
    assert list(df.columns) == ["variant", "revenue"] and len(df) == 2
