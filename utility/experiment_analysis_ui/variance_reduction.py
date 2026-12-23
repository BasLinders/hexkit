"""The optional overdispersion correction from a historical daily upload."""

import io
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from foe.frequentist import FrequentistEngine

# ─────────────────────────────────────────────────────────────────────────────
# AGGREGATE TIME-SERIES VARIANCE ADJUSTMENT
#
# Core idea:
#   The standard frequentist test assumes binomial variance p*(1-p)/n.
#   We compare the *observed* day-to-day variance of the historical conversion
#   rate against what pure binomial sampling would predict.
#
#   Dispersion φ = observed_variance / expected_binomial_variance
#     φ < 1  ->  the rate is MORE stable than binomial theory assumes
#     φ ≈ 1  ->  binomial assumption is accurate -> no adjustment
#     φ > 1  ->  the rate is NOISIER than binomial -> SE is inflated (conservative)
#
#   The day-of-week baseline is fit from the same rows whose residuals
#   we then measure. Fitting k DoW means from n days shrinks each in-sample
#   residual, biasing φ DOWNWARD on short windows (the anti-conservative
#   direction). A degrees-of-freedom correction n/(n-k) restores an unbiased
#   estimate of the residual variance under the null.
#
#   The estimate itself (DoW baseline, dof correction, clipping and regime)
#   runs in FOE: FrequentistEngine.calculate_aggregate_variance_factor.
# ─────────────────────────────────────────────────────────────────────────────

PHI_LOWER_CLIP = 0.10  # FOE's fixed lower clip; only used in the UI message.
PHI_UPPER_CLIP = 5.0  # Guard a single bad data day from spiking SE unboundedly.


def get_timeseries_template() -> str:
    """
    Returns a minimal CSV template: one row per day with total visitors
    and total conversions. Easily exported from any analytics tool without
    requiring a user-level join across periods.
    """
    template_df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=14).strftime("%Y-%m-%d"),
        "visitors": [1200, 980, 1100, 1350, 900, 800, 1050,
                     1180, 1020, 1090, 1300, 950, 820, 1070],
        "conversions": [48, 39, 44, 54, 36, 32, 42,
                        47, 41, 43, 52, 38, 33, 43],
    })
    buffer = io.StringIO()
    template_df.to_csv(buffer, index=False)
    return buffer.getvalue()


def validate_timeseries_data(
    df: pd.DataFrame,
    visitors_col: str,
    conversions_col: str,
    date_col: str
) -> Tuple[bool, str, int]:
    """
    Validates uploaded aggregate time-series data before computing the
    dispersion ratio.

    Returns:
        is_valid bool - whether the data passes all checks
        message str - human-readable status or error description
        n_periods int - number of rows (days) in the upload
    """
    n_periods = len(df)

    # A valid mapping requires three distinct columns.
    if len({visitors_col, conversions_col, date_col}) < 3:
        return False, "Date, visitors and conversions must be three different columns.", n_periods

    if n_periods < 14:
        return (
            False,
            f"Too few periods ({n_periods} rows). At least 14 days are needed "
            "for a reliable dispersion estimate.",
            n_periods,
        )

    if (df[visitors_col] <= 0).any():
        return False, "Some rows have zero or negative visitor counts.", n_periods

    if (df[conversions_col] < 0).any():
        return False, "Conversion column contains negative values.", n_periods

    if (df[conversions_col] > df[visitors_col]).any():
        return (
            False,
            "Some rows show more conversions than visitors - check your column mapping.",
            n_periods,
        )

    rates = df[conversions_col] / df[visitors_col]
    if rates.std() == 0:
        return False, "Conversion rate is identical across all periods (zero variance).", n_periods

    return True, "Data quality looks good.", n_periods


def parse_uploaded_timeseries(uploaded_file) -> pd.DataFrame:
    """
    Pure parsing step, separated from the Streamlit rendering logic so
    it can be unit-tested without a Streamlit runtime.
    """
    return pd.read_csv(uploaded_file)


def render_variance_reduction_ui() -> float:
    """
    Renders the variance adjustment section and returns a reduction_factor
    to be passed into calculate_frequentist_statistics().

    reduction_factor < 1.0 -> SE shrunk (process more stable than binomial)
    reduction_factor = 1.0 -> no adjustment
    reduction_factor > 1.0 -> SE inflated (overdispersion detected)
    """
    template_csv = get_timeseries_template()
    st.download_button(
        label="Download CSV Template",
        data=template_csv,
        file_name="timeseries_template.csv",
        mime="text/csv",
        help=(
            "One row per day: date, visitors, conversions. "
            "Export this from GA4, Piano, or any BI tool; "
            "no user-level join required."
        ),
    )

    use_vr = st.checkbox("Apply Overdispersion Safety Net via Historical Benchmark")
    reduction_factor = 1.0

    if not use_vr:
        return reduction_factor

    st.info(
        "**How this works:** Upload a daily aggregate export from a comparable "
        "historical period (e.g., the 4-8 weeks before your experiment). "
        "We compare the observed day-to-day volatility of your conversion rate "
        "to the theoretical minimum (pure coin flips). The standard error will be adjusted "
        "to reflect the true noise of your traffic stream."
    )

    uploaded_file = st.file_uploader(
        "Upload Historical Daily Aggregate CSV",
        type="csv",
        help="Columns required: a date column, a visitors column, a conversions column.",
    )

    if not uploaded_file:
        return reduction_factor

    df_hist = parse_uploaded_timeseries(uploaded_file)
    cols = df_hist.columns.tolist()

    date_col, visitors_col, conversions_col = _render_column_mapping(cols)

    if date_col is None or visitors_col is None or conversions_col is None:
        st.warning("Please select the date, visitors and conversions columns.")
        return reduction_factor

    is_valid, message, n_periods = validate_timeseries_data(
        df_hist, visitors_col, conversions_col, date_col
    )

    if not is_valid:
        st.warning(message)
        return reduction_factor

    # φ is always day-of-week controlled here (date_col is passed). Row-level
    # checks were done above, so FOE's own ValueErrors aren't expected.
    dispersion = FrequentistEngine.calculate_aggregate_variance_factor(
        df_hist,
        visitors_col=visitors_col,
        conversions_col=conversions_col,
        date_col=date_col,
        phi_upper=PHI_UPPER_CLIP,
    )
    reduction_factor = dispersion["reduction_factor"]
    phi = dispersion["phi"]
    regime = dispersion["regime"]
    was_clipped = dispersion["clipped"]

    _render_dispersion_result(phi, reduction_factor, regime, was_clipped, n_periods)

    return reduction_factor


def _render_column_mapping(cols: list) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Which uploaded columns hold the date, visitors and conversions (None until picked)."""
    # Detect a sensible default where possible, but use index=None +
    # placeholder when nothing matches so we never silently grab column 0.
    def detect(col_keywords) -> Optional[int]:
        match = next(
            (i for i, c in enumerate(cols)
             if any(k in c.lower() for k in col_keywords)),
            None
        )
        return match

    st.write("### Map your columns")
    c1, c2, c3 = st.columns(3)
    with c1:
        date_col = st.selectbox(
            "Date column", cols, index=detect(["date", "day", "period"]),
            placeholder="Select date column…", key="ts_date"
        )
    with c2:
        visitors_col = st.selectbox(
            "Visitors column", cols, index=detect(["visit", "session", "traffic"]),
            placeholder="Select visitors column…", key="ts_visitors"
        )
    with c3:
        conversions_col = st.selectbox(
            "Conversions column", cols, index=detect(["conv", "purchas", "order"]),
            placeholder="Select conversions column…", key="ts_conversions"
        )
    return date_col, visitors_col, conversions_col


def _render_dispersion_result(
    phi: float, reduction_factor: float, regime: str, was_clipped: bool, n_periods: int,
) -> None:
    """The measured φ, how it was applied, and what it means."""
    with st.expander("Data Quality & Adjustment Details", expanded=False):
        regime_labels = {
            # FOE regimes: stable < 0.80 <= neutral < 1.05 <= noisy < 1.50 <= high_noise.
            "stable": ("**Stable / Underdispersed**", "green", "Your conversion rate is more stable than pure binomial theory predicts, which is rarely seen in the wild."),
            "neutral": ("**Neutral**", "blue", "Your conversion rate behaves very closely to pure binomial theory."),
            "noisy": ("**Noisy / Overdispersed**", "orange", "Typical real-world noise detected. SE safely inflated to protect your false positive rate."),
            "high_noise": ("**High Noise / Highly Overdispersed**", "red", "Strong environmental noise detected. SE inflated substantially. Ensure no tracking errors are present."),
        }
        label, _, advice = regime_labels[regime]

        st.markdown(f"""
        | Metric | Value |
        | :--- | :--- |
        | **Historical periods** | {n_periods} days |
        | **Dispersion φ (raw)** | `{phi:.3f}` |
        | **φ applied (clipped)** | `{reduction_factor:.3f}` |
        | **Process regime** | {label} |
        | **Advice** | {advice} |
        """)

        st.caption(
            "φ = observed residual variance ÷ theoretical binomial minimum, "
            "after a degrees-of-freedom correction for the day-of-week fit. "
            "φ > 1 indicates real-world noise and triggers an honest inflation of confidence intervals."
        )

        if was_clipped:
            st.warning(
                f"Raw φ = {phi:.2f} fell outside the safe range "
                f"[{PHI_LOWER_CLIP}, {PHI_UPPER_CLIP}] and was clipped to "
                f"{reduction_factor:.2f}. Check for outlier days (tracking gaps, "
                f"campaign spikes) before relying on this adjustment."
            )

    if regime in ("stable", "neutral"):
        pct_change = abs(1 - reduction_factor) * 100
        st.success(f"**φ = {phi:.2f}**: Traffic is clean and highly predictable.")
        st.metric(
            "Standard Error Adjustment",
            f"{pct_change:.1f}% change applied",
            delta=None
        )
    else:
        pct_inflation = (reduction_factor - 1) * 100
        st.warning(
            f"**φ = {phi:.2f}**: Real-world overdispersion detected. "
            f"SE securely inflated by {pct_inflation:.1f}%."
        )
        st.metric(
            "Standard Error Adjustment",
            f"+{pct_inflation:.1f}% (Conservative Inflation)",
            delta=f"+{pct_inflation:.1f}% caution added",
            delta_color="inverse",
        )


def calculate_time_savings(reduction_factor, days_running) -> float:
    """
    Estimates how many additional days would have been needed to achieve
    the same precision without variance adjustment.

    Only meaningful when reduction_factor < 1.0 (i.e. SE was shrunk).
    Returns 0 for neutral or inflated cases.
    """
    if reduction_factor >= 1.0 or days_running <= 0:
        return 0
    total_days_required_without_adjustment = days_running / reduction_factor
    days_saved = total_days_required_without_adjustment - days_running
    return round(days_saved, 1)
