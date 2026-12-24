"""Distribution charts of the KPI and the model's residuals."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from scipy import stats

from .data import GROUP_COL


LOG_QQ_MAX_POINTS = 2000  # per variant; evenly spaced quantiles, so the tails stay in
LOG_QQ_MIN_POSITIVE = 8   # FOE's lognormal check needs 8 positive values per variant


def log_qq_points(frame, kpi):
    """Per variant: normal quantiles against the standardized logs of its positive values.

    This is what FOE's lognormal check looks at (D'Agostino's test on the logs
    of each variant's positive values). Each variant is standardized on its
    own, so all variants share the 45° line. Variants with fewer than
    LOG_QQ_MIN_POSITIVE positive values or no spread are left out. Returns
    {label: (theoretical, sample)}; empty if the KPI has negative values.
    """
    values = pd.to_numeric(frame[kpi], errors="coerce")
    if (values < 0).any():
        return {}
    points = {}
    for label, group in values.groupby(frame[GROUP_COL].astype(str)):
        logs = np.sort(np.log(group[group > 0].to_numpy(dtype=float)))
        if len(logs) < LOG_QQ_MIN_POSITIVE or logs.std(ddof=1) == 0:
            continue
        z = (logs - logs.mean()) / logs.std(ddof=1)
        theoretical = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        if len(z) > LOG_QQ_MAX_POINTS:
            keep = np.unique(np.linspace(0, len(z) - 1, LOG_QQ_MAX_POINTS).round().astype(int))
            z, theoretical = z[keep], theoretical[keep]
        points[label] = (theoretical, z)
    return points


def render_log_qq(points):
    """QQ plot of the log positive values per variant (see log_qq_points)."""
    fig, ax = plt.subplots()
    colors = sns.color_palette("hls", len(points))
    for color, (label, (theoretical, sample)) in zip(colors, sorted(points.items())):
        ax.scatter(theoretical, sample, s=10, alpha=0.4, color=color, label=label)
    lims = [min(t.min() for t, _ in points.values()), max(t.max() for t, _ in points.values())]
    ax.plot(lims, lims, color="black", linewidth=1)
    ax.set_title("Lognormal QQ Plot (log of positive values, per variant)")
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Standardized log values")
    ax.legend(title="Variant", fontsize="small")
    st.pyplot(fig)
    st.caption(
        "Points along the line: the variant's positive values look lognormal, so the "
        "Heuristic route can use the lognormal test of means (FOE checks this per "
        "variant with D'Agostino's test on the logs). Right end bending above the "
        "line: a heavier tail than lognormal — the case where tests of means reject "
        "too often with small variants. Zeros are left out."
    )
    plt.clf()


def distribution_plot_frame(frame, kpi, unit):
    """Pick the rows and y-axis window for the distribution charts.

    Per-visitor revenue is heavily zero-inflated (most visitors don't convert),
    which crushes the box plot to a flat line at 0 and the histogram to a single
    spike — no axis scaling fixes that, because the quartiles really are 0. We
    therefore chart only the non-zero rows in both modes and return a note
    saying how many zeros were set aside. Per visitor they remain in the
    statistical test; per transaction the analysis drops them as well, so the
    chart matches the tested data. The window is +/- 3.5
    std around the mean of the plotted rows, floored at 0 only for non-negative
    data so genuine negatives (e.g. profit) stay visible.
    """
    plot_frame = frame[frame[kpi] != 0]
    n_zero = len(frame) - len(plot_frame)
    if not n_zero:
        note = None
    elif unit == "per_visitor":
        note = (
            f"Showing the {len(plot_frame):,} converting (non-zero) rows; "
            f"{n_zero:,} zero-value visitors are omitted from this chart for "
            f"readability (they remain included in the statistical test)."
        )
    else:
        # Per transaction: the analysis itself drops zero rows (they are not
        # orders), so the chart must too — otherwise a file with many zero
        # rows collapses the box plot to 0 and the histogram to one bar.
        note = (
            f"Showing the {len(plot_frame):,} non-zero rows; {n_zero:,} zero-value "
            f"(non-order) rows are omitted, as they are excluded from the "
            f"per-transaction analysis."
        )

    series = plot_frame[kpi]
    if len(series) < 2:
        return plot_frame, None, None, note
    mean, std = series.mean(), series.std()
    lower = mean - 3.5 * std
    low = lower if series.min() < 0 else max(0, lower)
    return plot_frame, low, mean + 3.5 * std, note


def _render_box_plot(plot_df, kpi, num_variants, low, high, title, note):
    """Box plot of the KPI per variant within the window from distribution_plot_frame."""
    fig_box, ax_box = plt.subplots()
    sns.boxplot(x='experience_variant_label', y=kpi, data=plot_df, palette=sns.color_palette("hls", num_variants), hue='experience_variant_label', legend=False)
    if low is not None:
        ax_box.set_ylim(low, high)
    plt.title(title)
    st.pyplot(fig_box)
    if note:
        st.caption(note)
    plt.clf()


def render_raw_charts(df, kpi, unit):
    """Box plot and histogram of the uploaded KPI, before any processing.

    For zero-inflated per-visitor data, the converting (non-zero) rows are
    charted so the zero spike doesn't crush the scale.
    """
    num_variants = len(df['experience_variant_label'].unique())
    raw_plot_df, raw_min, raw_max, raw_note = distribution_plot_frame(df, kpi, unit)

    col1, col2 = st.columns(2)
    with col1:
        _render_box_plot(raw_plot_df, kpi, num_variants, raw_min, raw_max, "Raw Data Box Plot", raw_note)

    with col2:
        fig_hist, ax_hist = plt.subplots()
        hist_kwargs = {"kde": True, "bins": 30, "ax": ax_hist}
        if raw_min is not None:
            # Bin within the visible window so a long tail/outlier doesn't make
            # the bins so wide the data collapses into one bar.
            hist_kwargs["binrange"] = (raw_min, raw_max)
        sns.histplot(x=raw_plot_df[kpi], **hist_kwargs)
        if raw_min is not None:
            ax_hist.set_xlim(raw_min, raw_max)
        plt.title("Raw Data Histogram with KDE")
        st.pyplot(fig_hist)
        if raw_note:
            st.caption(raw_note)
        plt.clf()


def render_processed_charts(processed_df, kpi, unit, model_after, log_qq):
    """Charts of the processed data: box plot, a QQ plot and the residual histogram.

    The QQ plot shows the log positive values (`log_qq`, from log_qq_points)
    when there are any, otherwise the OLS model's standardized residuals.
    """
    num_variants = len(processed_df['experience_variant_label'].unique())
    proc_plot_df, processed_min, processed_max, proc_note = distribution_plot_frame(processed_df, kpi, unit)

    rfcol1, rfcol2 = st.columns(2)

    with rfcol1:
        _render_box_plot(proc_plot_df, kpi, num_variants, processed_min, processed_max,
                         "Refitted Data Box Plot", proc_note)

        if log_qq:
            render_log_qq(log_qq)
            left_out = sorted(set(processed_df[GROUP_COL].astype(str)) - set(log_qq))
            if left_out:
                st.caption(f"Not shown (fewer than {LOG_QQ_MIN_POSITIVE} positive "
                           f"values or no spread): {', '.join(left_out)}.")
        elif model_after is not None:
            _render_residual_qq(model_after)

    with rfcol2:
        if model_after is not None:
            _render_residual_histogram(model_after, processed_df, kpi, unit)


def _render_residual_qq(model_after):
    """QQ plot of the OLS model's standardized residuals (at most 5,000 points)."""
    influence = model_after.get_influence()
    std_residuals = pd.Series(influence.resid_studentized_internal)
    plot_data = std_residuals
    caption_text = ""

    if len(std_residuals) > 5000:
        plot_data = std_residuals.sample(5000, random_state=42)  # Sample to avoid performance issues
        caption_text = f"Note: Due to a large dataset, only a 5000 points (out of {len(std_residuals):,}) are plotted for efficiency."

    fig_qq = plt.figure()
    ax_qq = fig_qq.add_subplot(111)

    sm.qqplot(plot_data, line='45', ax=ax_qq, alpha=0.2, markersize=4, marker='o')
    plt.title("QQ Plot of Standardized Residuals")
    plt.ylabel("Standardized Residuals (Z-Score)")
    plt.xlabel("Theoretical Quantiles")

    st.pyplot(fig_qq)
    if caption_text:
        st.caption(caption_text)

    plt.clf()


def _render_residual_histogram(model_after, processed_df, kpi, unit):
    """Histogram of the OLS model's residuals; per visitor, of the converting rows only."""
    resid_series = model_after.resid
    resid_note = None
    if unit == "per_visitor":
        # Residuals are zero-inflated too; show converting rows so the
        # zero spike doesn't collapse the histogram into a single bar.
        resid_series = resid_series[processed_df[kpi] != 0]
        resid_note = "Residuals shown for converting (non-zero) rows only."
    resid_mean, resid_std = resid_series.mean(), resid_series.std()
    resid_min = resid_mean - 3.5 * resid_std
    resid_max = resid_mean + 3.5 * resid_std
    fig_hist, ax_hist = plt.subplots()
    hist_kwargs = {"kde": True, "bins": 30, "ax": ax_hist}
    if pd.notna(resid_std) and resid_std > 0:
        hist_kwargs["binrange"] = (resid_min, resid_max)
    sns.histplot(resid_series, **hist_kwargs)  # residuals from the refit
    if pd.notna(resid_std) and resid_std > 0:
        ax_hist.set_xlim(resid_min, resid_max)
    plt.title("Histogram of Residuals with KDE")
    st.pyplot(fig_hist)
    if resid_note:
        st.caption(resid_note)
    plt.clf()
