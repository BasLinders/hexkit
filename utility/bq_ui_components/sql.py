"""The generated SQL viewer, and the message when the SQL can't be built."""

from __future__ import annotations

import streamlit as st

from utility.sql_builder import SqlBuildError


def render_sql_build_error(error: SqlBuildError) -> None:
    """Shows why the export query couldn't be built from the current inputs."""
    st.error(
        "The query can't be built from these inputs:\n\n"
        + "\n".join(f"- {line}" for line in str(error).splitlines())
    )


def render_sql_viewer(sql: str, key: str = "sql_viewer"):
    with st.expander("View generated SQL", expanded=False):
        st.code(sql, language="sql")
        st.download_button(
            "Download SQL",
            data=sql.encode(),
            file_name="query.sql",
            mime="text/plain",
            key=f"{key}_download",
        )
