"""SQL fragments shared by several utility.sql_builder builders."""
from __future__ import annotations

from .params import ExperimentConfig


def _table_ref(project: str, dataset: str) -> str:
    return f"`{project}.{dataset}.events_*`"


def _suffix_filter(start: str, end: str, alias: str = "") -> str:
    col = f"{alias}._TABLE_SUFFIX" if alias else "_TABLE_SUFFIX"
    return (
        f"{col} BETWEEN FORMAT_DATE('%Y%m%d', PARSE_DATE('%Y-%m-%d', '{start}'))\n"
        f"    AND FORMAT_DATE('%Y%m%d', PARSE_DATE('%Y-%m-%d', '{end}'))"
    )


def _variant_case_block(exp: ExperimentConfig, strategy: str, source_col: str = "params.value.string_value") -> str:
    """Builds the CASE WHEN block mapping variant strings to labels."""
    lines = []
    for v in exp.variants:
        if strategy == "exact":
            lines.append(f"      WHEN {source_col} = '{v.string}' THEN '{v.label}'")
        else:
            lines.append(f"      WHEN {source_col} LIKE '%{v.string}%' THEN '{v.label}'")
    return "\n".join(lines)
