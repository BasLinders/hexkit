"""MDE mode: the MDE per week, and its sensitivity to traffic."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from ._common import NO_MDE_NOTE, format_mde, render_holm_note, unit_label
from .calculations import perform_mde_calculation, validate_baseline
from .inputs import get_baseline_inputs
from .models import BaselineInputs, MDERow


def _mde_color_scale() -> list[list[float | str]]:
    """Green -> yellow -> red colorscale mapped to MDE 0-20%+."""
    return [
        [0.00, "rgb(56, 161, 105)"],
        [0.25, "rgb(154, 205, 90)"],
        [0.50, "rgb(236, 201, 75)"],
        [0.75, "rgb(237, 137, 54)"],
        [1.00, "rgb(229, 62, 62)"],
    ]


def render_mde_mode(kpi_type: str) -> None:
    inputs = get_baseline_inputs(kpi_type)

    if st.button("Calculate MDE", type="primary"):
        error = validate_baseline(inputs)
        if error:
            st.error(error)
        else:
            st.session_state["mde_results"] = perform_mde_calculation(inputs)
            st.session_state["mde_inputs"] = inputs

    if "mde_results" in st.session_state:
        _display_mde_table(
            st.session_state["mde_inputs"],
            st.session_state["mde_results"],
        )


def _render_copyable_table(df: pd.DataFrame, key: str) -> None:
    """Render a static HTML table with a one-click 'Copy' button.

    `st.dataframe`'s built-in copy-via-selection doesn't apply here because
    this table is rendered as raw HTML (so column widths/formatting stay
    stable); a small JS button is injected instead to copy the data as TSV,
    which pastes cleanly into Excel/Sheets.
    """
    headers = list(df.columns)
    tsv_text = "\n".join(
        ["\t".join(headers)] + ["\t".join(str(v) for v in row) for row in df.itertuples(index=False)]
    )

    header_html = "".join(f"<th>{h}</th>" for h in headers)
    rows_html = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in df.itertuples(index=False)
    )

    html = f"""
    <div style="font-family: 'Source Sans Pro', sans-serif; color: inherit;">
      <button id="copy-btn-{key}" style="
        margin-bottom: 8px; padding: 4px 12px; font-size: 14px;
        border: 1px solid #808495; border-radius: 6px;
        background: transparent; color: inherit; cursor: pointer;
      ">📋 Copy table</button>
      <table style="border-collapse: collapse; width: 100%; font-size: 14px;">
        <thead><tr>{header_html}</tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
    <style>
      th, td {{ border: 1px solid #80849580; padding: 4px 10px; text-align: right; }}
      th:first-child, td:first-child {{ text-align: left; }}
      @media (prefers-color-scheme: dark) {{
        body {{ color: #fafafa; }}
      }}
      @media (prefers-color-scheme: light) {{
        body {{ color: #31333f; }}
      }}
    </style>
    <script>
      const btn = document.getElementById("copy-btn-{key}");
      const data = {json.dumps(tsv_text)};
      btn.addEventListener("click", () => {{
        navigator.clipboard.writeText(data).then(() => {{
          const original = btn.innerText;
          btn.innerText = "✅ Copied!";
          setTimeout(() => {{ btn.innerText = original; }}, 1500);
        }});
      }});
    </script>
    """
    components.html(html, height=48 + 33 * (len(df) + 1), scrolling=True)


def _display_mde_table(inputs: BaselineInputs, results: list[MDERow]) -> None:
    unit = unit_label(inputs.kpi_type, inputs.analysis_unit)
    st.write("## MDE Calculation Results")
    st.write(
        "This table shows the smallest relative effect detectable each week. "
        "An MDE below 5% is generally testworthy; 5-10% is debatable."
    )
    render_holm_note(inputs.num_variants)

    tab_standard, tab_sensitivity = st.tabs(["Standard MDE Table", "Sensitivity Matrix"])

    with tab_standard:
        df = pd.DataFrame(
            {
                "Week": [r.week for r in results],
                f"{unit} / Variant": [r.visitors_per_variant for r in results],
                "Relative MDE (%)": [format_mde(r.relative_mde_pct) for r in results],
            }
        )
        _render_copyable_table(df, key="mde-standard")
        if any(np.isnan(r.relative_mde_pct) for r in results):
            st.caption(NO_MDE_NOTE)

    with tab_sensitivity:
        _render_sensitivity_matrix(inputs)


def _render_sensitivity_matrix(inputs: BaselineInputs) -> None:
    """Heatmap of the MDE per week across traffic scenarios (-50% to +50%)."""
    st.write(
        "**How would traffic spikes or drops affect your MDE?**  "
        "Each cell shows the Relative MDE (%) for a given week and traffic scenario. "
        "Colors: 🟢 <5% · 🟡 5-10% · 🔴 >10%."
    )

    multipliers = [0.50, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.50]
    scenario_labels = [
        f"{int((m - 1) * 100):+d}%" if m != 1.00 else "Baseline"
        for m in multipliers
    ]
    weeks = list(range(1, 7))

    mde_matrix = [
        [
            round(
                perform_mde_calculation(inputs, traffic_multiplier=m)[week_idx].relative_mde_pct,
                2,
            )
            for m in multipliers
        ]
        for week_idx in range(6)
    ]

    z = np.array(mde_matrix, dtype=float)
    text_labels = [
        [f"{v:.1f}%" if not np.isnan(v) else "N/A" for v in row] for row in mde_matrix
    ]
    y_labels = [f"Week {w}" for w in weeks]
    # No detectable lift (N/A) is shown in the worst (≥20%) colour.
    z_capped = np.where(np.isnan(z), 20, np.clip(z, 0, 20))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_capped,
            x=scenario_labels,
            y=y_labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "white"},
            colorscale=_mde_color_scale(),
            zmin=0,
            zmax=20,
            showscale=True,
            colorbar=dict(
                title="MDE (%)",
                tickvals=[0, 5, 10, 15, 20],
                ticktext=["0%", "5%", "10%", "15%", "≥20%"],
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Traffic scenario: <b>%{x}</b><br>"
                "Relative MDE: <b>%{text}</b><extra></extra>"
            ),
        )
    )

    baseline_col_idx = scenario_labels.index("Baseline")
    fig.add_shape(
        type="rect",
        x0=baseline_col_idx - 0.5,
        x1=baseline_col_idx + 0.5,
        y0=-0.5,
        y1=len(weeks) - 0.5,
        line=dict(color="white", width=2.5),
        fillcolor="rgba(0,0,0,0)",
    )

    fig.update_layout(
        xaxis=dict(
            title="Traffic vs. Baseline",
            side="bottom",
            type="category",
            tickfont=dict(size=12),
            automargin=True,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(size=12),
            autorange="reversed",
        ),
        margin=dict(l=80, r=60, t=40, b=80),
        height=340,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Traffic multipliers apply uniformly across all days in a given week. "
        "For week-by-week seasonality modelling, use the **Seasonal (Prophet Forecast)** mode."
    )
