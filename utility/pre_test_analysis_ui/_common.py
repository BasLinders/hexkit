"""Small display helpers shared by the modes."""

from __future__ import annotations

import numpy as np
import streamlit as st


def unit_label(kpi_type: str, analysis_unit: str = "per_transaction") -> str:
    """Plural noun for the experiment unit, used in labels and table headers."""
    if kpi_type != "Continuous":
        return "Visitors"
    return "Visitors" if analysis_unit == "per_visitor" else "Transactions"


NO_MDE_NOTE = (
    "N/A: with the treatment variance scaling with the mean (constant CV), "
    "this volume is too small for any lift to reach the target power."
)


def format_mde(value: float) -> str:
    return f"{value:.2f}%" if not np.isnan(value) else "N/A"


def render_holm_note(num_variants: int) -> None:
    """Notes the multiple-comparison correction when there are 3+ variants."""
    if num_variants > 2:
        st.info(
            f"Holm-Bonferroni correction applied "
            f"({num_variants - 1} comparisons), tightening the required significance level."
        )


def render_variance_assumption(inputs) -> None:
    """For a continuous KPI, which treatment-variance assumption the result uses."""
    if inputs.kpi_type == "Continuous":
        assumption = (
            "treatment variance scales with the mean (constant CV)"
            if inputs.variance_scaling == "cv_constant"
            else "equal variance across groups (homoscedastic)"
        )
        st.caption(f"Continuous KPI assumption: {assumption}.")


def render_analysis_unit(key: str, help: str) -> str:
    """The per-visitor / per-transaction choice for a continuous KPI."""
    unit_choice = st.radio(
        "Analysis unit:",
        [
            "Revenue per visitor (includes non-converting visitors)",
            "Revenue per transaction (converting units only)",
        ],
        horizontal=True,
        key=key,
        help=help,
    )
    return (
        "per_visitor" if unit_choice.startswith("Revenue per visitor")
        else "per_transaction"
    )
