"""Seasonal mode: MDE from a Prophet traffic forecast (FOE's TrafficForecastingEngine)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from foe.pretest import TrafficForecastingEngine
from utility.column_mapping import ColumnSpec, apply_mapping, render_column_mapper
from utility.csv_upload import read_uploaded_csv
from utility.numeric_parsing import coerce_numeric_columns

from ._common import NO_MDE_NOTE, format_mde, render_analysis_unit, unit_label
from .calculations import _foe_unit, perform_mde_calculation_forecast
from .models import BaselineInputs


@st.cache_data(show_spinner=False)
def run_seasonal_forecast(
    df: pd.DataFrame,
    count_col: str,
    value_col: str,
    analysis_unit: str = "per_visitor",
    periods: int = 42,
    interval: float = 0.95,
) -> dict:
    """Forecast daily `count_col` (the analysis unit) and `value_col` (the
    daily sum-of-metric: conversions for a binomial KPI, the KPI total for a
    continuous one) for the next `periods` days with foe's
    TrafficForecastingEngine. Returns its dict: 'forecast' records
    {ds, pred_count, count_lower, count_upper, pred_value, value_lower,
    value_upper} and a 'conclusion'; 'forecast' is empty (with the reason in
    'conclusion') when the input is unusable, e.g. under 14 days. Cached by
    Streamlit on the arguments."""
    return TrafficForecastingEngine.run_seasonal_forecast(
        df,
        periods=periods,
        interval=interval,
        unit=_foe_unit(analysis_unit),
        count_col=count_col,
        value_col=value_col,
    )


def _seasonal_data_expander(kpi_type: str, analysis_unit: str = "per_transaction") -> None:
    """Explain the CSV schema (and the CV input for continuous) the user must
    supply for seasonal forecasting."""
    with st.expander("What data do I need to upload?", expanded=False):
        st.markdown(
            "Provide **daily historical data**: ideally **1-2 years** so Prophet "
            "can learn weekly and yearly seasonality. One row per day, no gaps."
        )
        if kpi_type == "Binomial":
            st.markdown("""
            **Required columns (binomial KPI):**
            * `date`: the day, as `YYYY-MM-DD` (a `ds` column is also accepted).
            * `visitors`: number of visitors that day (the denominator).
            * `conversions`: number of converting visitors that day (the count of 1's).

            The per-day conversion rate is reconstructed as `conversions ÷ visitors`,
            and its variance follows directly from the rate, so **no extra input is needed**.
            """)
            example = pd.DataFrame({
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "visitors": [5120, 4880, 6010],
                "conversions": [262, 244, 331],
            })
        elif analysis_unit == "per_visitor":
            st.markdown("""
            **Required columns (revenue per visitor):**
            * `date`: the day, as `YYYY-MM-DD` (a `ds` column is also accepted).
            * `visitors`: number of visitors that day (the denominator and the
              sample-size unit; non-buyers are included).
            * `kpi_total`: the **sum** of your KPI across all visitors that day
              (e.g. total daily revenue). *Not* the average. If your column has
              another name, you'll be able to pick it after upload.

            The per-visitor mean for each forecast week is `kpi_total ÷ visitors`.
            Daily aggregates can't reveal how spread out individual values are, so
            you also supply the **coefficient of variation** of revenue *per visitor*
            (CV = std ÷ mean), assumed roughly stable over time.
            """)
            example = pd.DataFrame({
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "visitors": [5120, 4880, 6010],
                "kpi_total": [41230.50, 39870.00, 52110.75],
            })
        else:  # per_transaction
            st.markdown("""
            **Required columns (revenue per transaction):**
            * `date` : the day, as `YYYY-MM-DD` (a `ds` column is also accepted).
            * `transactions` : number of **orders** that day (the denominator and the
              sample-size unit). Use the actual transaction count from your data;
              don't derive it from visitors × conversion rate, since that ratio
              drifts day to day and the two counts come from different GA4 tables.
            * `kpi_total` : the **sum** of your KPI across those orders that day
              (e.g. total daily revenue). *Not* the average. If your column has
              another name, you'll be able to pick it after upload.

            The per-order mean (average order value) for each forecast week is
            `kpi_total ÷ transactions`. You also supply the **coefficient of
            variation** of *order value* (CV = std ÷ mean), assumed roughly stable.
            """)
            example = pd.DataFrame({
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "transactions": [262, 244, 331],
                "kpi_total": [41230.50, 39870.00, 52110.75],
            })
        st.caption("Example of the expected shape:")
        st.table(example)


def render_seasonal_mode(kpi_type: str) -> None:
    is_binomial = kpi_type == "Binomial"

    st.write("### Upload Historical Data")

    analysis_unit = "per_transaction"
    if not is_binomial:
        analysis_unit = render_analysis_unit(
            "seas_analysis_unit",
            help=(
                "Determines the denominator and the sample-size unit. Per visitor "
                "uses the `visitors` column; per transaction uses the `transactions` "
                "column. Provide the matching count column in your CSV."
            ),
        )

    # Internal name for the denominator/sample-size count column.
    count_col = "visitors" if (is_binomial or analysis_unit == "per_visitor") else "transactions"

    _seasonal_data_expander(kpi_type, analysis_unit)

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    _render_seasonal_settings(is_binomial, analysis_unit)

    if uploaded_file is None:
        return

    try:
        raw, read_error = read_uploaded_csv(
            uploaded_file,
            lambda f: pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig"),
        )
        if read_error:
            st.error(read_error)
            return
        raw = coerce_numeric_columns(raw)

        value_col = "conversions" if is_binomial else "kpi_total"
        specs = _column_specs(count_col, is_binomial)
        mapping = render_column_mapper(raw, specs, key_prefix="seas")
        if mapping is None:
            return
        df = apply_mapping(raw, mapping)

        for key in (count_col, value_col):
            if not pd.api.types.is_numeric_dtype(df[key]):
                label = next(spec.label for spec in specs if spec.key == key)
                st.error(
                    f"The column chosen for **{label}** ('{mapping[key]}') "
                    "doesn't contain numbers. Choose another column in the mapping above."
                )
                return

        df["ds"] = pd.to_datetime(df["ds"], dayfirst=True)

        cv = float(st.session_state.get("seas_cv", 1.0))
        if not is_binomial and cv <= 0:
            st.error("Coefficient of variation must be greater than 0 for a continuous KPI.")
            return

        if st.button("Generate Forecast & Analysis", type="primary"):
            _render_forecast_and_mde(df, kpi_type, analysis_unit, count_col, value_col, cv)

    except Exception as e:
        st.error(f"Error parsing file: {e}")


def _render_forecast_and_mde(
    df: pd.DataFrame, kpi_type: str, analysis_unit: str, count_col: str, value_col: str, cv: float,
) -> None:
    """Runs the Prophet forecast on the mapped upload and shows it with the MDE per week."""
    is_binomial = kpi_type == "Binomial"
    unit = unit_label(kpi_type, analysis_unit)
    seasonal_inputs = BaselineInputs(
        kpi_type=kpi_type,
        num_variants=st.session_state["seas_variants"],
        baseline_visitors=0,   # not used in forecast path
        baseline_conversions=0,
        risk=st.session_state["seas_risk"],
        trust=st.session_state["seas_trust"],
        tails=st.session_state["seas_tails"],
        kpi_cv=cv,
        variance_scaling=(
            "cv_constant"
            if str(st.session_state.get("seas_var_scaling", "")).startswith("Scale")
            else "equal"
        ),
        analysis_unit=analysis_unit,
    )
    forecast_confidence = seasonal_inputs.risk / 100

    # Standardise the chosen count column to 'visitors' and the value
    # column to the name the forecast/MDE helpers expect, then forecast
    # only those two series. For a per-transaction KPI the real visitors
    # column (if any) is dropped to avoid a name collision.
    forecast_value = "conversions" if is_binomial else "kpi_total"
    keep = ["ds", count_col, value_col]
    fit_df = df[keep].rename(columns={
        count_col: "visitors",
        value_col: forecast_value,
    })

    with st.spinner("Running Prophet Forecast…"):
        forecast_result = run_seasonal_forecast(
            fit_df,
            count_col="visitors",
            value_col=forecast_value,
            analysis_unit="per_visitor" if is_binomial else analysis_unit,
            periods=42,
            interval=forecast_confidence,
        )
    if not forecast_result["forecast"]:
        st.error(forecast_result["conclusion"])
        return
    forecast_records = forecast_result["forecast"]
    forecast_data = pd.DataFrame(forecast_records)

    st.write(f"### {unit} Forecast (Next 6 Weeks)")

    _render_forecast_chart(forecast_data, unit, forecast_confidence)
    st.caption(forecast_result["conclusion"])

    _render_seasonal_mde(forecast_records, seasonal_inputs, unit, cv)


def _render_seasonal_settings(is_binomial: bool, analysis_unit: str) -> None:
    """Variants, CV and variance assumption, confidence, power and hypothesis (all in session state)."""
    col1, col2 = st.columns(2)
    with col1:
        st.number_input(
            "Number of variants:",
            min_value=2, value=st.session_state.get("seas_variants", 2),
            key="seas_variants",
        )
        if not is_binomial:
            cv_label = (
                "CV of revenue per visitor (std ÷ mean):"
                if analysis_unit == "per_visitor"
                else "CV of order value (std ÷ mean):"
            )
            cv_help = (
                "Per-visitor revenue is very dispersed because most visitors "
                "contribute 0; a CV of 3-6+ is common."
                if analysis_unit == "per_visitor"
                else "Order values are right-skewed; a CV of roughly 1-3 is common."
            ) + " Estimate it in the non-seasonal Continuous mode via the fit-from-data option if unsure (auto-detects Gamma vs. Negative Binomial for count metrics)."
            st.number_input(
                cv_label,
                min_value=0.0, step=0.1,
                value=st.session_state.get("seas_cv", 1.0),
                key="seas_cv",
                help=cv_help,
            )
            st.radio(
                "Treatment variance assumption:",
                ["Equal variance (homoscedastic)", "Scale with mean (constant CV)"],
                horizontal=True,
                key="seas_var_scaling",
                help=(
                    "**Equal variance** keeps the treatment group's spread the same "
                    "as the control's. **Scale with mean** holds the coefficient of "
                    "variation constant as the lift raises the mean; for a positive "
                    "lift this is the more conservative choice (larger MDE)."
                ),
            )
    with col2:
        st.number_input(
            "Confidence level (%):",
            value=st.session_state.get("seas_risk", 95),
            key="seas_risk",
        )
        st.number_input(
            "Power (%):",
            value=st.session_state.get("seas_trust", 80),
            key="seas_trust",
        )
        st.radio(
            "Hypothesis:",
            ["One-sided", "Two-sided"],
            key="seas_tails",
            horizontal=True,
        )


def _column_specs(count_col: str, is_binomial: bool) -> list[ColumnSpec]:
    """The date, count and value columns the upload must be mapped to."""
    if count_col == "visitors":
        count_spec = ColumnSpec(
            "visitors", "Visitors per day",
            aliases=("sessions", "users"),
            keywords=("visitor", "session", "user", "traffic"),
        )
    else:
        count_spec = ColumnSpec(
            "transactions", "Transactions per day",
            aliases=("orders",),
            keywords=("transaction", "order", "purchase"),
        )
    if is_binomial:
        value_spec = ColumnSpec(
            "conversions", "Conversions per day",
            keywords=("conversion", "convert", "goal"),
        )
    else:
        value_spec = ColumnSpec(
            "kpi_total", "Daily KPI total (sum, not average)",
            aliases=("total",),
            keywords=("kpi", "revenue", "total", "sum", "profit", "value"),
            help="The sum of your KPI across the day, not the average per visitor or order.",
        )
    return [
        ColumnSpec("ds", "Date", aliases=("date", "day"), keywords=("date", "period")),
        count_spec,
        value_spec,
    ]


def _render_forecast_chart(forecast_data: pd.DataFrame, unit: str, forecast_confidence: float) -> None:
    """Daily forecast of the unit count, with its interval."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=forecast_data["ds"],
        y=forecast_data["pred_count"],
        mode="lines",
        name=f"Predicted {unit}",
        line=dict(color="#0072B2"),
    ))
    fig.add_trace(go.Scatter(
        x=forecast_data["ds"],
        y=forecast_data["count_upper"],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=forecast_data["ds"],
        y=forecast_data["count_lower"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(0, 114, 178, 0.2)",
        name=f"Confidence Interval ({int(forecast_confidence * 100)}%)",
    ))
    fig.update_layout(
        title=f"Daily {unit} Forecast",
        yaxis_title=unit,
        xaxis_title="Date",
        hovermode="x",
    )
    st.plotly_chart(fig, width="stretch")


def _render_seasonal_mde(forecast_records: list[dict], seasonal_inputs: BaselineInputs, unit: str, cv: float) -> None:
    """MDE per forecast week, from the forecast volume and mean."""
    is_binomial = seasonal_inputs.kpi_type == "Binomial"
    analysis_unit = seasonal_inputs.analysis_unit
    results = perform_mde_calculation_forecast(forecast_records, seasonal_inputs)

    table: dict[str, list] = {
        "Week": [r.week for r in results],
        f"Avg {unit} / Variant": [r.visitors_per_variant for r in results],
    }
    if not is_binomial:
        table["Forecasted mean (KPI / unit)"] = [
            f"{r.period_mean:,.2f}" if r.period_mean is not None else "N/A"
            for r in results
        ]
    table["Relative MDE (%)"] = [format_mde(r.relative_mde_pct) for r in results]
    res_df = pd.DataFrame(table)

    st.write("### Seasonal MDE Results")
    if is_binomial:
        st.write(
            "MDE calculated using **predicted** traffic and conversion rate for each "
            "specific week, accounting for seasonality."
        )
    else:
        denom = "visitors" if analysis_unit == "per_visitor" else "transactions"
        mean_name = (
            "revenue per visitor" if analysis_unit == "per_visitor"
            else "average order value"
        )
        st.write(
            f"MDE calculated using **predicted** {denom} and {mean_name} for each "
            f"specific week, with variance from your coefficient of variation "
            f"(CV = {cv:.2f}), accounting for seasonality."
        )
    st.table(res_df)
    if (
        seasonal_inputs.variance_scaling == "cv_constant"
        and any(np.isnan(r.relative_mde_pct) for r in results)
    ):
        st.caption(NO_MDE_NOTE)
