"""The analysis options above the results: unit, control, business case, approach, outliers."""

from dataclasses import dataclass

import streamlit as st

from utility.automation_engine import central_percentile_label

from .data import UNIT_COL, count_visitors_per_variant
from .stat_tests import APPROACHES


@dataclass
class AnalysisSettings:
    """What the user chose above the "Calculate my test results" button."""
    kpi: str
    unit: str  # "per_visitor" or "per_transaction"
    control_label: object
    include_business_case: bool
    test_duration_days: int | None
    visitor_counts: dict | None
    approach: str  # a key of APPROACHES
    count_max_unique: int
    count_max_unique_ratio: float  # in %, as entered
    outlier_handling: str
    method: str | None
    outlier_stdev: int | None
    percentile: int | None

    @property
    def detect_k(self):
        """Outlier detection threshold: the chosen SD count, else a default of 5 SD
        (for reporting under None / Log Transform / Percentile, and for Removal +
        Percentile)."""
        if self.method == 'Standard Deviation' and self.outlier_stdev is not None:
            return self.outlier_stdev
        return 5


def render_settings(df, kpi) -> AnalysisSettings:
    """All analysis options for `kpi`, in the order they appear on the page."""
    unit = _render_unit_choice(df, kpi)
    control_label = _render_control_choice(df)
    include_business_case, test_duration_days, visitor_counts = (
        _render_business_case_inputs(df, kpi, unit))
    approach = _render_approach_choice(df, kpi)
    count_max_unique, count_max_unique_ratio = _render_count_settings(approach)
    outlier_handling, method, outlier_stdev, percentile = _render_outlier_settings()
    return AnalysisSettings(
        kpi=kpi, unit=unit, control_label=control_label,
        include_business_case=include_business_case,
        test_duration_days=test_duration_days, visitor_counts=visitor_counts,
        approach=approach, count_max_unique=count_max_unique,
        count_max_unique_ratio=count_max_unique_ratio,
        outlier_handling=outlier_handling, method=method,
        outlier_stdev=outlier_stdev, percentile=percentile,
    )


def _render_unit_choice(df, kpi):
    """Per visitor or per transaction, with what that means for this file."""
    # --- Analysis unit selector (per visitor vs per transaction) ---
    # Generic wording: this selector applies to whichever KPI is chosen
    # (revenue, item quantity, profit, etc.), not just revenue, so the
    # labels use the KPI's own name rather than hardcoding "Revenue".
    kpi_label = kpi.replace('_', ' ')
    unit_choice = st.selectbox(
        "Select the analysis unit:",
        [
            f"{kpi_label} per visitor (includes zero-value rows)",
            f"{kpi_label} per transaction (positive rows only)",
        ],
        help=(
            "Per visitor averages over every visitor, counting non-buyers as 0 "
            "(captures conversion-rate and volume/spend effects together; needs "
            "zero rows in your file). Per transaction looks at the value among "
            "buyers/orders only."
        ),
    )
    unit = "per_visitor" if "per visitor" in unit_choice else "per_transaction"

    # Inspect the zero structure of the chosen KPI to guide the user.
    kpi_series = df[kpi].dropna()
    n_zeros = int((kpi_series == 0).sum())

    if unit == "per_visitor":
        if n_zeros == 0:
            st.info(
                "No zero-value rows were found for this KPI, so per-visitor and "
                "per-transaction analysis are equivalent here. To capture "
                "non-converting visitors, upload visitor-level data with 0 for non-buyers."
            )
        else:
            st.success(f"Per-visitor analysis will include all rows, "
                       f"of which {n_zeros:,} are non-converting (zero-value) visitors.")
    else:  # per_transaction
        if n_zeros > 0:
            st.info(f"Per-transaction analysis will exclude {n_zeros:,} zero-value row(s) (non-orders).")
        if UNIT_COL in df.columns:
            st.success("A buyer's orders will be grouped by visitor id, so repeat "
                       "orders don't count as independent.")
        else:
            st.info("No visitor id column is mapped, so every order counts as "
                    "independent. If a buyer can place more than one order, map the "
                    "visitor (user) id in the column mapping to group their orders.")
    return unit


def _render_control_choice(df):
    # --- Control variant (one selector for post-hocs and business case) ---
    return st.selectbox(
        "Select the control (baseline) variant:",
        df['experience_variant_label'].unique(),
        key="control_label",
        help=(
            "Used as the baseline for the post-hoc comparisons of the Gamma, count "
            "and lognormal tests (3+ variants) and for the business case. "
            "The Tukey and Games-Howell post-hocs (and Dunn, in the small-sample "
            "rank-test fallback) compare all pairs and don't need a control."
        ),
    )


def _render_business_case_inputs(df, kpi, unit):
    """(include, test duration in days, visitors per variant) for the business case."""
    # --- Business case (optional) ---
    st.write("#### Business Case (optional)")
    include_business_case = st.checkbox(
        "Calculate a monetary business case",
        value=False,
        help=(
            "Projects the KPI difference between each challenger and the control "
            "into a future € impact, using your test's traffic and duration."
        ),
    )
    test_duration_days = None
    visitor_counts_input = None
    if include_business_case:
        test_duration_days = st.number_input(
            "Test duration so far (days):", min_value=1, value=14, step=1,
        )
        if unit == "per_transaction":
            visitor_counts_input = count_visitors_per_variant(df, kpi)
            if visitor_counts_input is not None:
                counts_text = ", ".join(
                    f"'{label}': {n:,}" for label, n in visitor_counts_input.items()
                )
                st.caption(
                    f"Visitors per variant, counted from your file (one row per "
                    f"visitor): {counts_text}. The business case uses these to "
                    "derive each variant's order rate."
                )
            else:
                # Orders-only file: the visitors aren't in it, so there is
                # nothing to count.
                st.caption(
                    "Your file has no zero-value rows for at least one variant, so "
                    "visitors can't be counted from it. Enter each variant's total "
                    "visitor count; the business case needs it to derive the order rate."
                )
                visitor_counts_input = {}
                for group in df['experience_variant_label'].unique():
                    visitor_counts_input[group] = st.number_input(
                        f"Total visitors for '{group}':",
                        min_value=1, value=1000, step=1, key=f"bc_visitors_{group}",
                    )
    return include_business_case, test_duration_days, visitor_counts_input


def _render_approach_choice(df, kpi):
    """Heuristic or Gamma GLM, with a warning when Gamma meets negative values."""
    n_neg = int((df[kpi].dropna() < 0).sum())

    # Select analysis approach. Heuristic is the default for every KPI,
    # revenue included (FOE 3.2.0: its lognormal test keeps the error rate
    # on skewed revenue far better than the Gamma route).
    analysis_approach = st.selectbox(
        "Select Statistical Approach:",
        list(APPROACHES),
        index=0,
        help="Heuristic (default, also for revenue) follows a count-data gate (Welch's test on the counts for discrete counts) then a Normality/Variance decision tree, with a lognormal test of means for skewed data that look lognormal. Gamma GLM assumes strictly positive, right-skewed continuous data with a Gamma shape; it adds a distribution test and a fit check, but rejects too often on heavy tails with small or unequal variants. See 'How to use the app' → Choosing an Approach."
    )

    # Guard: the Gamma family needs non-negative data.
    if analysis_approach == "Gamma GLM" and n_neg > 0:
        st.warning(
            f"The Gamma model requires non-negative values, but '{kpi}' contains "
            f"{n_neg:,} negative value(s). Use the Heuristic approach for this metric, "
            "or pick a non-negative KPI."
        )
    return analysis_approach


def _render_count_settings(analysis_approach):
    """(max distinct values, max distinct/rows ratio in %) for the count-KPI check."""
    # --- Count-data detection thresholds (Heuristic path only) ---
    # What "looks like a count metric" varies a lot by business context —
    # a low-volume B2B funnel might have counts spanning dozens of
    # distinct values, while a high-volume consumer funnel might have a
    # coincidentally-round continuous KPI with few distinct values.
    # Exposed here rather than hardcoded so it can be tuned per dataset.
    count_max_unique = 50
    count_max_unique_ratio = 5.0
    if analysis_approach == "Heuristic (Auto-detect)":
        with st.expander("Count-metric detection settings (advanced)"):
            st.markdown(
                "The Heuristic path checks whether the KPI looks like a discrete "
                "count (e.g. items/tickets per buyer) before running normality "
                "checks, and routes count metrics to Welch's test on the counts "
                "instead. Adjust these thresholds if your KPI is being "
                "mis-classified as continuous or as a count."
            )
            count_max_unique = st.number_input(
                "Max distinct values to still call it a count metric",
                min_value=2, max_value=1000, value=50, step=1,
                help=(
                    "If the KPI has this many or fewer distinct values (and is "
                    "non-negative and integer-valued), it's treated as a count "
                    "metric regardless of dataset size."
                ),
            )
            count_max_unique_ratio = st.number_input(
                "Max distinct-values / row-count ratio (%) to still call it a count metric",
                min_value=0.1, max_value=99.9, value=5.0, step=0.5,
                help=(
                    "Fallback for large datasets: even if distinct values exceed "
                    "the cap above, the KPI is still treated as a count metric if "
                    "distinct values are below this percentage of total rows."
                ),
            )
    return count_max_unique, count_max_unique_ratio


def _render_outlier_settings():
    """(handling, detection method, SD threshold, percentile) for outliers."""
    # Select how to handle outliers
    outlier_handling = st.selectbox("Select how to handle outliers:", ['None', 'Winsorizing (STD/Percentile)', 'Log Transform', 'Removal'], help='Choose the method for handling outliers. "None" uses a default > 5 standard deviation definition for detection purposes. Only use Log Transform when your data does not contain negative numbers.')

    method = None
    outlier_stdev = None
    percentile = None

    if outlier_handling not in ['None', 'Log Transform']:
        method = st.selectbox("Select outlier detection method:", ['Standard Deviation', 'Percentile'])
        if method == 'Standard Deviation':
            outlier_stdev = st.selectbox("How many standard deviations define an outlier?", [2, 3, 4, 5])
        elif method == 'Percentile':
            percentile = st.selectbox(
                "Share of values to keep (Winsorization):", [90, 95, 99],
                format_func=central_percentile_label,
                help="Caps the values outside the central share, e.g. 'Keep central 99%' "
                     "caps at the 0.5th and 99.5th percentiles of the non-zero rows.",
            )
    return outlier_handling, method, outlier_stdev, percentile
