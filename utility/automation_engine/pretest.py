"""
Pre-test MDE tables from a pre-experiment baseline: a flat weekly average or
a seasonal (Prophet) forecast.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from foe.pretest import PretestEngine

from .common import _TAIL_MAP


def run_pretest_analysis(
    weekly_visitors: float,
    weekly_conversions: float,
    weeks_used: int,
    kpi_label: str,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    trust_pct: float = 80.0,
) -> dict:
    """
    Runs the FOE PretestEngine's 6-week MDE table on a pre-experiment baseline,
    fixed to num_variants=2 (this automation flow only supports one control +
    one variation). `weekly_visitors`/`weekly_conversions` are the pre-period
    total for the chosen KPI, already averaged down to a single full
    Monday-Sunday week (see utility/automation_ui/fetch.py's baseline-fetch
    step, which sums the whole pre-period and divides by the number of weeks
    queried).
    """
    alternative = _TAIL_MAP[tail]
    risk_pct = confidence_level * 100

    result = PretestEngine.calculate_mde_table(
        num_variants=2,
        baseline_visitors=int(round(weekly_visitors)),
        baseline_conversions=int(round(weekly_conversions)),
        risk_pct=risk_pct,
        trust_pct=trust_pct,
        alternative=alternative,
    )

    return {
        "method": "pretest",
        "kpi": kpi_label,
        "weekly_visitors": weekly_visitors,
        "weekly_conversions": weekly_conversions,
        "weeks_used": weeks_used,
        "table": result["table"],
        "conclusion": result["conclusion"],
    }


def run_pretest_analysis_seasonal(
    daily_df: "pd.DataFrame",
    value_col: str,
    kpi_label: str,
    weeks_used: int,
    confidence_level: float,
    tail: Literal["Two-sided", "Greater", "Less"],
    trust_pct: float = 80.0,
) -> dict:
    """
    Seasonal counterpart to run_pretest_analysis: fits a Prophet model to daily
    baseline visitors/conversions (via FOE's TrafficForecastingEngine) and
    projects a 6-week MDE table from that forecast instead of a flat weekly
    average, so weekday/holiday patterns in the baseline period inform the
    projection rather than being averaged away.

    The Pre-Test Analysis page's seasonal mode
    (utility/pre_test_analysis_ui/seasonal.py) uses the same FOE pair
    (TrafficForecastingEngine + PretestEngine.calculate_mde_from_forecast), so
    the two seasonal paths share one implementation. This engine calls FOE
    directly rather than that module's Streamlit wrappers.

    daily_df needs a 'report_date' column (as produced by
    BaselineParams(output_shape="daily")) plus 'visitors' and `value_col`
    (either 'conversions' or 'add_to_cart_conversions', matching the chosen
    pretest KPI). Falls back to an explanatory empty-table result if there
    isn't enough daily history (Prophet needs >= 14 days) or the forecast
    comes back empty.
    """
    from foe.core.models import AnalysisUnit
    from foe.pretest import TrafficForecastingEngine

    alternative = _TAIL_MAP[tail]
    risk_pct = confidence_level * 100

    df = daily_df.rename(columns={"report_date": "ds"})
    df["ds"] = pd.to_datetime(df["ds"])
    forecast_result = TrafficForecastingEngine.run_seasonal_forecast(
        df, periods=42, interval=confidence_level,
        unit=AnalysisUnit.PER_VISITOR, count_col="visitors", value_col=value_col,
    )
    records = forecast_result.get("forecast") or []
    if not records:
        return {
            "method": "pretest",
            "seasonal": True,
            "kpi": kpi_label,
            "weeks_used": weeks_used,
            "table": [],
            "conclusion": forecast_result.get(
                "conclusion",
                "Not enough daily baseline history for a seasonal forecast (need at least 14 days).",
            ),
        }

    result = PretestEngine.calculate_mde_from_forecast(
        forecast_records=records,
        num_variants=2,
        risk_pct=risk_pct,
        trust_pct=trust_pct,
        alternative=alternative,
        unit=AnalysisUnit.PER_VISITOR,
    )

    return {
        "method": "pretest",
        "seasonal": True,
        "kpi": kpi_label,
        "weeks_used": weeks_used,
        "table": result["table"],
        "conclusion": result["conclusion"],
        "forecast_summary": forecast_result["conclusion"],
    }


def format_pretest_table(table: list[dict]) -> str:
    """
    Renders the pre-test MDE table as plain text, one line per week, instead
    of json.dumps(...) — Airtable long-text fields don't render JSON or
    markdown tables, so a JSON blob just shows up as raw markup in the field.

    row['MDE'] is already a percentage (PretestEngine.relative_mde multiplies
    by 100 internally, matching the Pre-Test Analysis page's relative_mde_pct
    convention) -- NOT a 0-1 fraction. Using Python's ':.2%' format spec here
    would multiply it by 100 a second time (12.42 -> "1242.29%" instead of
    "12.42%"), inflating every MDE in the table by exactly 100x before it
    ever reaches Airtable.

    MDE can be None on the seasonal path (PretestEngine.calculate_mde_from_forecast
    leaves a week's MDE unset when that week's forecasted volume is zero or
    negative) -- run_pretest_analysis's flat-average path never produces None,
    but this function is shared by both, so it's guarded here either way.
    """
    lines = []
    for row in table:
        size_key = next((k for k in row if k not in ("Week", "MDE")), None)
        size_label = size_key.replace("_", " ").lower() if size_key else ""
        size_val = row.get(size_key) if size_key else None
        size_part = f"{size_val:,} {size_label}" if size_val is not None else ""
        mde_val = row.get("MDE")
        mde_part = f"{mde_val:.2f}%" if mde_val is not None else "N/A"
        lines.append(f"Week {row['Week']}: {size_part} — MDE {mde_part}")
    return "\n".join(lines)
