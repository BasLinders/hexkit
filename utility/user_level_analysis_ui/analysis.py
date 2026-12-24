"""Outlier scan and the analysis behind the "Calculate my test results" button."""

import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st

from foe.continuous import ContinuousMetricEngine
from utility.automation_engine import winsorize_continuous_data

from .charts import log_qq_points, render_processed_charts
from .data import log_transform_data
from .settings import AnalysisSettings
from .stat_tests import perform_stat_tests_and_conclusions


def scan_outliers(df, kpi, detect_k):
    """Flag outliers with FOE (zero rows never count) and report them; returns the row mask."""
    with st.spinner("Scanning for outliers…"):
        try:
            outlier_res = ContinuousMetricEngine.detect_outliers(
                df, kpi, group_col='experience_variant_label',
                threshold=detect_k, exclude_zeros=True,
            )
            outliers_mask = pd.Series(outlier_res.mask, index=df.index)
        except Exception as e:
            st.error(f"Error during outlier detection: {e}")
            outlier_res = None
            outliers_mask = pd.Series(False, index=df.index)

    if outlier_res is not None:
        st.info(f"Dataset has {len(df):,} rows ({outlier_res.n_considered:,} non-zero).")
        if outlier_res.n_outliers > 0:
            if outlier_res.method == "per_variant_sd":
                how = (f"With more than 10,000 non-zero rows, values outside each variant's "
                       f"mean ± {detect_k} standard deviations were flagged.")
            else:
                how = (f"A row is flagged when its studentized residual (its distance from its "
                       f"variant's mean, in standard deviations) exceeds {detect_k}.")
            st.warning(f"{outlier_res.n_outliers:,} outlier(s) detected. {how} Zero-value rows are "
                       "never flagged. You can adjust the outlier handling method in the options above.")
    return outliers_mask


def run_analysis(df, settings: AnalysisSettings, outliers_mask):
    """Process the rows as chosen, chart them and show the test results."""
    kpi, unit = settings.kpi, settings.unit
    action_bar = st.progress(0, text="Preparing data…")
    processed_df = _filter_for_unit(df, kpi, unit)

    action_bar.progress(20, text="Applying outlier handling…")
    processed_df = _handle_outliers(processed_df, settings, outliers_mask)

    action_bar.progress(45, text="Fitting model…")
    model_after = _fit_residual_model(processed_df, kpi, settings.approach)

    action_bar.progress(60, text="Rendering diagnostic charts…")
    render_processed_charts(processed_df, kpi, unit, model_after, _log_qq(processed_df, settings))

    action_bar.progress(80, text="Running statistical tests…")
    perform_stat_tests_and_conclusions(
        processed_df, kpi, settings.approach, unit,
        control_label=settings.control_label,
        count_max_unique=settings.count_max_unique,
        count_max_unique_ratio=settings.count_max_unique_ratio / 100.0,
        include_business_case=settings.include_business_case,
        test_duration_days=settings.test_duration_days,
        visitor_counts=settings.visitor_counts,
    )
    action_bar.progress(100, text="Analysis complete.")
    action_bar.empty()


def _filter_for_unit(df, kpi, unit):
    """Per transaction, drop the zero-value rows (non-orders); per visitor, keep them."""
    processed_df = df.copy()

    # --- Analysis-unit zero handling ---
    # Per transaction: a row must be an actual order, so drop zero-value rows.
    # Per visitor: keep all rows (the zeros are non-converting visitors).
    if unit == "per_transaction":
        initial_rows = len(processed_df)
        processed_df = processed_df[processed_df[kpi] != 0]
        rows_removed = initial_rows - len(processed_df)
        if rows_removed > 0:
            st.info(f"Per-transaction analysis: filtered out {rows_removed:,} zero-value (non-order) rows.")
    else:
        if (processed_df[kpi] == 0).any():
            st.info("Per-visitor analysis: zero-value (non-converting) rows are kept.")
    return processed_df


def _handle_outliers(processed_df, settings, outliers_mask):
    """Winsorize, log-transform or remove outliers, as chosen."""
    kpi = settings.kpi
    outlier_handling, method = settings.outlier_handling, settings.method
    outlier_stdev, percentile = settings.outlier_stdev, settings.percentile
    # --- Outlier Handling ---
    if outlier_handling == 'Winsorizing (STD/Percentile)':
        # FOE's winsorize_series with exclude_zeros=True: caps come from
        # the non-zero rows and zero rows stay at 0.
        assert method in ('Standard Deviation', 'Percentile')  # set by the selectbox above
        processed_df, lower_cap, upper_cap, cap_desc = winsorize_continuous_data(
            processed_df, kpi, method, outlier_stdev, percentile,
        )

        # Display a message based on the description returned by the function
        if lower_cap is not None and upper_cap is not None:
            st.success(f"Winsorizing applied: Values capped between {lower_cap:.4f} and {upper_cap:.4f} (based on {cap_desc}).")
        else:
            st.warning(f"Winsorizing attempted but no capping applied ({cap_desc}).")
    elif outlier_handling == 'Log Transform':
        processed_df = log_transform_data(processed_df, kpi)
        st.warning(r"""
                    **Important: Log Transformation Detected**
                    
                    By selecting Log Transformation, the statistical tests will be performed on the 
                    **log-scaled values** (using log1p). 
                    
                    * **Interpretation:** You are now evaluating **proportional (rate-based) changes** rather than absolute differences. 
                    * **Requirement:** Ensure your KPI does not contain negative values. Zeros are safely handled.
                    * **Back-transformation:** The reported means will represent the **Geometric Mean** of your data, which is less sensitive to extreme right-skewed outliers.
                """)
    elif outlier_handling == 'Removal':
        # Align the precomputed mask to the (possibly zero-filtered) rows.
        mask_aligned = outliers_mask.reindex(processed_df.index, fill_value=False)
        variants_before = set(processed_df['experience_variant_label'].unique())
        processed_df = processed_df[~mask_aligned]
        st.write(f"Outliers removed: {int(mask_aligned.sum())} rows affected.")
        emptied = variants_before - set(processed_df['experience_variant_label'].unique())
        if emptied:
            st.warning(
                f"Outlier removal removed every row of variant(s) "
                f"{', '.join(repr(str(v)) for v in sorted(emptied, key=str))}. This can "
                "happen when a variant has only a few rows and they all lie far from its "
                "mean. Consider Winsorizing or a higher threshold instead."
            )
    else:
        st.warning("No outlier handling applied.")
    return processed_df


def _fit_residual_model(processed_df, kpi, analysis_approach):
    """OLS on the processed rows, refitted after outlier handling.

    Only used for the residual charts; the tests run in FOE.
    """
    model_after = None
    if analysis_approach != "Gamma GLM":
        try:
            model_after = smf.ols(f'{kpi} ~ C(experience_variant_label)', data=processed_df).fit()
        except Exception as e:
            st.warning(f"Could not fit the OLS model for the residual charts: {e}")
    return model_after


def _log_qq(processed_df, settings):
    """QQ points of the log positive values; empty for count KPIs or negative values.

    For non-negative, non-count KPIs (revenue) the logs of the positive values
    decide the lognormal test; for negative values (profit) or count KPIs the
    charts show the OLS residuals instead.
    """
    kpi = settings.kpi
    kpi_values = pd.to_numeric(processed_df[kpi], errors="coerce").dropna()
    is_count = (
        settings.approach == "Heuristic (Auto-detect)"
        and ContinuousMetricEngine.is_count_kpi(
            kpi_values, settings.count_max_unique, settings.count_max_unique_ratio / 100.0)
    )
    log_qq = {} if is_count else log_qq_points(processed_df, kpi)
    return log_qq
