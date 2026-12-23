import pandas as pd
import numpy as np
import csv
import statsmodels.api as sm
import statsmodels.formula.api as smf
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats

from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
)
from utility.automation_engine import central_percentile_label, winsorize_continuous_data
from utility.continuous_notes import (
    LOGNORMAL_TEST,
    NB_TEST,
    RATIO_MIN_UNITS,
    RATIO_TEST,
    heavy_tail_note,
    min_ratio_units,
    orders_note,
    ratio_group_stats,
    test_reason,
)
from utility.column_mapping import ColumnSpec, apply_mapping, render_column_mapper
from utility.csv_upload import read_uploaded_csv
from utility.numeric_parsing import parse_numeric_column

st.set_page_config(
    page_title="User level analysis",
    page_icon="🔢",
    layout="wide",
)

# Documentation
def render_documentation():
    # --- Expander 1: What the app does ---
    with st.expander("What this app does"):
        st.markdown(r"""
        This tool automates the selection and execution of statistical tests to compare different experimental variants. It uses two primary logic paths:

        ### 1. The Heuristic Framework
        This is a decision-engine that evaluates the underlying distribution of your data to pick the most mathematically sound test. It is the default for every KPI, including revenue, and the only route for metrics with negative values (i.e. profit) or discrete counts.
        * **Count-Data Gate:** Before anything else, checks whether the KPI is a discrete, non-negative count (e.g. items or tickets per buyer). If so, routes straight to **Welch's test on the counts** instead of the continuous-data tree below, since count metrics violate the continuous assumptions those tests are built on regardless of what a normality test reports.
        * **Normality Check:** Uses D'Agostino's K² omnibus test (skewness + kurtosis) to see if residuals follow a normal distribution.
        * **Homogeneity Check:** Uses Levene’s test to verify if groups have equal variances.
        * **The Branches:**
            * *Welch test on counts:* Used when the KPI is a discrete count metric. Welch's ANOVA compares the mean counts, each variant with its own variance; a Negative Binomial fit reports the dispersion α (overdispersion) but does not drive the test.
            * *Standard ANOVA:* Used when data is normal and variances are equal.
            * *Welch's ANOVA:* Used when variances are unequal, and also when data is **not normal** (and not lognormal, see below). Welch's ANOVA compares **means**; it needs the group *averages* to be roughly normal. On heavy-tailed data with small or unequal variants that holds only approximately, and the test can reject too often (see *Heavy tails* below).
            * *Lognormal test of means:* Used when data is not normal but each variant's positive values look **lognormal** (D'Agostino's test on their logs, at least 8 positive values per variant). The means are compared with a generalized-variable test for lognormal means (per visitor including the share of visitors who buy), which keeps its error rate on skewed revenue far better than Welch's ANOVA. Post-hocs compare each variant with the control.
            * *Distribution test (non-normal data):* Mann-Whitney U (2 variants) or Kruskal-Wallis (3+) is reported next to the test of means. These rank tests ask whether values in one variant *tend to be larger*, not whether its average is higher, so they never name a winner. Below 20 rows (too few to test normality), the rank test is the main test. **Exception:** per visitor, when at least half of the rows are zero, the rank test mostly compares how many zeros each variant has, so it is not reported; the result is split into conversion and spend per buyer instead (see *Two-part breakdown* below).

        ### 2. The Gamma Model
        For continuous, strictly positive, right-skewed data with a Gamma shape. For revenue, the Heuristic route is the default (see *Choosing an Approach* under *How to use the app*). Discrete count metrics (e.g. items or tickets per buyer) are handled by the Heuristic path's count-data gate instead — see below.
        * The main result is a **Welch test of equal means** on the log-means of a Gamma GLM (log link, a dispersion per variant). Per visitor, the mean is conversion × spend (two-part hurdle).
        * The probability density function used is: $$f(x; k, \theta) = \frac{x^{k-1} e^{-x/\theta}}{\theta^k \Gamma(k)}$$
        * A secondary **distribution test** (a Likelihood Ratio Test that gives every variant its own Gamma shape and scale) says whether the revenue distributions differ in shape or spread. It can be significant at identical averages, so it never names a winner.
        """)

    # --- Expander 2: Analysis unit (per visitor vs per transaction) ---
    with st.expander("Analysis unit: per visitor vs per transaction"):
        st.markdown(r"""
        Before testing, choose **what one row represents** for the comparison. This must
        match how you plan the experiment (and how you size it in the pre-test tool).
        The same choice applies whatever KPI you're analyzing — revenue, item quantity,
        profit, etc.

        ### Per transaction (positive rows only)
        * The unit is a **transaction**; the metric is e.g. average order value or items per order.
        * Rows with a value of **0 are excluded** — they aren't orders.
        * Gamma path: a single Gamma per variant (strictly positive data).
        * **With a visitor id column** (mapped as *Visitor id*), a buyer's orders are grouped:
          each variant's total over its number of orders is compared with the
          **delta-method test of the ratio of totals**, which takes the buyer as the unit.
          This replaces both paths above. A buyer's orders are related (big spenders place
          big orders), so testing every order as independent rejects too often: up to 35%
          at a nominal 5% with many repeat buyers. Without the column, the result says that
          orders were taken as independent; that is fine only when no buyer placed more
          than one order.
        * Answers *"did the value/quantity of an order change?"* It does **not** capture a change
          in how many people buy, and carries a mild selection effect (the set of orders
          is itself influenced by the treatment).

        ### Per visitor (includes zero rows)
        * The unit is a **visitor**; non-buyers count as **0**.
        * **All rows are kept**, including the zeros.
        * This is usually the real business outcome, and the unit you randomise on, so it
          captures both *more people buying* and *buyers buying/spending more*.
        * Gamma path: a **two-part (hurdle) model** — a Bernoulli component for the
          probability of converting, multiplied by a Gamma component for the value of
          those who do. The test of means compares conversion × spend per variant (the
          two parts combined by the delta method, Welch's test on the log-means); the distribution test adds the
          log-likelihoods of both parts. This is how the Gamma approach is made to
          *accept zeros* instead of dropping them.

        **Note:** the per-visitor option needs zero-value rows in your file (the
        non-converting visitors). If your CSV only contains orders, the two units are
        equivalent and you should upload visitor-level data to use per-visitor analysis.
        """)

    # --- Expander 3: How to use the app ---
    with st.expander("How to use the app"):
        st.markdown(r"""
        ### Data Prerequisites
        Your CSV must be in "long format" and contain at least two columns:
        1.  **Variant Label:** A categorical column (e.g., `experience_variant_label`) identifying the group (Control, Treatment A, etc.).
        2.  **KPI:** A numeric column (e.g., `purchase_revenue`, `profit`) containing the metric to test.

        Your headers don't have to match the template. After uploading, the
        **Column mapping** form shows which column the app will use for each field;
        change any choice that's wrong. Other columns in your file are ignored.

        For **per-visitor** analysis, include one row per visitor, with `0` in the KPI
        column for visitors who didn't buy. For **per-transaction** analysis, one row per
        order is enough; add a visitor (user) id column so that a buyer's repeat orders
        are grouped (see *Analysis unit*). The per-transaction business case also needs the visitors per
        variant: they are counted from your file when it includes the non-buyers, and
        asked for when it only has orders.

        ### Outlier Handling
        Before running tests, you can choose how to handle extreme values. Zero-value rows
        (non-converting visitors) are never treated as outliers and are never capped.
        * **None:** Keep all data points as-is. Outliers (at 5 standard deviations) are still detected and reported.
        * **Capping (Winsorization):** Replaces values outside mean ± $n$ standard deviations, or outside the central $n$% of values ("Keep central 95%" → caps at the 2.5th and 97.5th percentiles), with that bound. The bounds come from the non-zero rows. This reduces noise without losing sample size.
        * **Log Transform:** Tests $\log(1 + x)$ instead of the raw values.
        * **Removal:** Entirely deletes rows flagged as outliers. Up to 10,000 non-zero rows, a row is flagged when its studentized residual (its distance from its variant's mean, in standard deviations) is beyond the threshold; above that, by each variant's mean ± $n$ standard deviations. With the Percentile method, removal uses a 5 standard deviation threshold. Use this if you suspect outliers are tracking errors.

        ### Control Variant
        The control you select is the baseline for the business case and for the post-hoc
        comparisons of the Gamma, count and lognormal tests (each variant against the control).
        The Tukey and Games-Howell post-hocs (and Dunn, when a rank test is the main test)
        compare all pairs and don't use it.

        ### Choosing an Approach
        **Start with Heuristic (Auto-detect).** It is the default for every KPI, revenue included:
        * **Revenue and other skewed, positive values:** when each variant's positive values look lognormal (typical for order values), it uses the **lognormal test of means**. At a nominal 5%, that test keeps false positives at or below about 7% even with small variants of different sizes, where the Gamma route reaches up to 31%.
        * **Metrics that can be negative** (e.g. profit) and **discrete counts** (e.g. items or tickets per buyer): only the Heuristic route handles these; counts get Welch's test on the counts.
        * **Normal-looking data:** standard ANOVA or Welch's ANOVA.

        **Use Gamma GLM only when** all of these hold:
        * the values are strictly positive (per transaction) or zero/positive (per visitor), and continuous;
        * the tail is light to moderate — the *Gamma goodness of fit* row shows no poor fit (p ≥ 0.05) — **or** the variants are large and of similar size. The Gamma route's excess error shrinks as variants grow: per visitor, with a 4 : 1 split, FOE measured 12.7% false positives at 2,000 / 500 visitors, 7.3% at 40,000 / 10,000 and 5.9% at 160,000 / 40,000 (nominal 5%);
        * you want what only this route reports: the **distribution test** (does the shape or spread of spend differ?) and a goodness-of-fit check per variant.

        **How to decide in practice:** run Heuristic first. If it reports *Lognormal test of means*, keep that result. If it falls back to *Welch's ANOVA* on non-normal revenue, the data have a tail that is neither lognormal nor normal; a Gamma run is then a useful second opinion, and with small or unequal variants treat any significant result from either route as provisional (see *Heavy Tails* under *How to read the results*). Don't pick the route afterwards by which one gives the significant p-value.
        """)

    # --- Expander 4: How to read the results ---
    with st.expander("How to read the results"):
        st.markdown(r"""
        ### 1. The P-Value
        The end statistic, always from a **test of means** (except for the small-sample rank-test fallback). We typically use a threshold of **0.05**.
        * **p < 0.05:** Significant result. The averages differ by more than random noise would plausibly produce; the conclusion names the variant with the highest mean.
        * **p ≥ 0.05:** Not significant. We fail to reject the null hypothesis that the averages are equal.

        ### 2. Distribution Test (secondary)
        On the Gamma route and for non-normal data on the Heuristic route, a second test is shown: does the **shape or spread** of the values differ between variants? A variant with more small orders *and* more very large ones can differ here while having the same average. A significant distribution test alone **never makes a variant a winner** — it is context, not a result. On the Heuristic route with mostly-zero per-visitor data, no rank test is shown; the two-part breakdown (2b) takes its place.

        ### 2b. Two-Part Breakdown (mostly-zero per-visitor data)
        Per visitor, when at least half of the rows are zero (most visitors do not buy), the mean per visitor is split into its two parts, each with its own test:
        * **Conversion:** Pearson's χ² test of equal conversion rates (share of visitors with a value above zero).
        * **Spend per buyer:** a test of means on the buyers only: Welch's ANOVA (F) on the Heuristic route, the Gamma GLM Welch test of means (F) on the Gamma route.

        The main result is still the test of means per visitor. The breakdown shows *where* a difference comes from; neither part names a winner on its own.

        ### 3. Effect Size
        While the p-value tells you *if* there is a difference, the effect size tells you *how much it matters*.
        * For Standard ANOVA, we report **Eta-Squared** (between-group share of the total variance); for Welch's ANOVA, **Partial Eta-Squared** (the same quantity in a one-way design).
        * For the rank-based distribution test: **Eta-squared_H** (Kruskal-Wallis, clamped at 0) or the **Rank-Biserial Correlation** (Mann-Whitney U; positive means the second variant, in alphabetical order, tends to be higher).
        * For count metrics, we report the Negative Binomial dispersion parameter **α** and defer to the relative lift in means for practical magnitude. The Gamma test has no effect size; use the business case or the relative lift.

        ### 4. Post-Hoc Analysis
        If you have more than two groups and the main test is significant, look at the **Post-Hoc** table.
        * After ANOVA (**Tukey HSD**) or Welch's ANOVA (**Games-Howell**), every pair is compared. **"X vs Y"** reads as X minus Y, with the mean difference and its confidence interval. (When a rank test is the main test, **Dunn**, Bonferroni, is used.)
        * After the Gamma test and the Welch test on counts, each variant is compared against the control you selected with a pairwise **Welch t-test of means** (Bonferroni); a positive t means the variant's mean is higher.
        * After the lognormal test of means, each variant is compared against the control with a pairwise **lognormal test of means** (Bonferroni). The statistic is the log of the ratio of the means (positive: the variant's mean is higher); the interval is for the difference of the means, at the Bonferroni level.
        * The corrections prevent "p-hacking" or false positives that occur when running multiple simultaneous tests.
        * If a model can't be fitted (e.g. too few positive values in a variant), the test is treated as not significant (p = 1) and a warning explains why.

        ### 5. Gamma GLM Specifics
        * **Welch test of means:** the main p-value (F). It compares the variant means on the log scale of a Gamma GLM with a log link, giving each variant its own (Pearson) dispersion, so a variant with a wider spread does not borrow the others' precision. For **per-visitor** analysis the mean is conversion rate × spend per buyer.
        * **Distribution test (Likelihood Ratio Test):** gives every variant its own Gamma shape and scale (and conversion rate, per visitor). It is significant when the shape or spread differs, even at equal averages.
        * **Goodness of fit:** a Kolmogorov-Smirnov p-value per variant (20+ positive values) of its values against its own fitted Gamma. A low value (< 0.05) means the Gamma curve fits poorly; the distribution test is sensitive to that, the test of means is not.

        ### 6. Count Metric Specifics
        Used automatically for discrete count KPIs (e.g. items or tickets per buyer) inside the Heuristic path:

        * **Why not a binomial z-test or the normality tree:** Count metrics are typically overdispersed (variance > mean) and, when conditioned on buyers, can have a mean above 1 — the binomial `p(1-p)` variance formula and continuous-data assumptions don't apply.
        * **Welch test on counts:** Welch's ANOVA on the counts compares the mean count per variant, each variant with its own variance, so variants with different dispersions don't distort the test.
        * **Dispersion parameter (α):** From a Negative Binomial fit, reported for context only. Higher α indicates more overdispersion relative to a Poisson model.
        * **Post-Hoc:** Pairwise Welch t-tests on the counts against a chosen control, Bonferroni-corrected.

        ### 7. Heavy Tails (revenue)
        A test of means on heavy-tailed values needs each variant's mean to be nearly normal. When most of a mean comes from rare large orders that the sample mostly doesn't contain, **no test that uses the sample alone keeps its error rate**, and nothing in the data shows it. The error is largest when the variants are small (tens of buyers) and differ in size or shape, especially when the smaller variant has the heavier tail. The lognormal test covers data that look lognormal; other heavy-tailed data still reject too often. Plan variants of similar size, prefer the Heuristic route for revenue, and treat a significant revenue result with few buyers per variant as provisional. FOE lists the measured rates in its [risk-flags page](https://github.com/BasLinders/first-order-engine/blob/v3.3.0/docs/risk-flags.md#what-no-flag-can-catch-heavy-tails-in-tests-of-means).
        """)
    st.write("---")

# Risk flags this page already explains in its own words; others are listed.
HANDLED_RISK_FLAGS = {"orders_not_clustered", "relative_interval_unbounded"}

# Columns this page works with. Headers in the uploaded file don't have to
# match: the user maps them in the column-mapping form.
COLUMN_SPECS = [
    ColumnSpec(
        "experience_variant_label", "Variant label",
        aliases=("variant", "variant_label", "variant_name", "experience_variant"),
        keywords=("variant", "group", "arm", "bucket", "experience"),
        help="The column that says which variant (A, B, control, …) each row belongs to.",
    ),
    ColumnSpec(
        "purchase_revenue", "Revenue", required=False,
        aliases=("revenue",),
        keywords=("revenue", "sales", "spend", "order_value", "amount"),
    ),
    ColumnSpec(
        "total_item_quantity", "Item quantity", required=False,
        aliases=("quantity", "items", "item_quantity"),
        keywords=("quantity", "qty", "items", "units"),
    ),
    ColumnSpec(
        "profit", "Profit", required=False,
        keywords=("profit", "margin"),
    ),
    ColumnSpec(
        "visitor_id", "Visitor id", required=False,
        aliases=("user_pseudo_id", "variant_user_pseudo_id", "user_id", "visitor",
                 "client_id", "customer_id", "unit_id"),
        # Narrow keywords: a wrong guess (e.g. a count column) would break the test.
        keywords=("pseudo_id", "user_id", "visitor_id"),
        help=("The id of the visitor or user that was randomised. Per transaction, a "
              "buyer's orders are then grouped, so repeat orders don't count as "
              "independent."),
    ),
]
UNIT_COL = "visitor_id"


# Preprocess data
def preprocess_data(df):
    errors = []
    notes = []
    # Columns arrive already renamed by the column-mapping form; normalising
    # here keeps template-shaped files working when called directly.
    df.columns = df.columns.str.strip().str.lower()

    # Validate that experience_variant_label exists
    if 'experience_variant_label' not in df.columns:
        errors.append("Column 'experience_variant_label' is missing after preprocessing. Please check your CSV file.")
        return df, errors, notes  # Prevent further processing

    # Check for missing values in label
    if df['experience_variant_label'].isnull().any():
        errors.append("'experience_variant_label' contains null values.")

    # Ensure categorical variable
    df['experience_variant_label'] = pd.Categorical(df['experience_variant_label'])

    # Parse numeric columns, detecting decimal commas ("2942,37"). Values that
    # can't be parsed stop the analysis: coercing them to 0 would silently turn
    # buyers into non-buyers. Only genuinely empty cells are treated as 0.
    numeric_cols = ['total_item_quantity', 'purchase_revenue', 'profit']
    for col in numeric_cols:
        if col not in df:
            continue
        res = parse_numeric_column(df[col])
        if res.error:
            errors.append(f"Column '{col}' {res.error}.")
            continue
        if res.n_invalid:
            examples = ", ".join(repr(v) for v in res.invalid_examples)
            errors.append(
                f"Column '{col}' has {res.n_invalid:,} value(s) that are not numbers "
                f"(e.g. {examples}). Fix these in your CSV and upload it again."
            )
            continue
        if res.decimal == ",":
            notes.append(f"'{col}' uses a decimal comma; values were read accordingly.")
        if res.n_blank:
            notes.append(f"'{col}' has {res.n_blank:,} empty cell(s), treated as 0.")
        df[col] = res.values.fillna(0)

    return df, errors, notes

def count_visitors_per_variant(df, kpi):
    """Visitors per variant: {label: count}.

    Counted as distinct visitor ids when the file has a visitor id column (a
    buyer with several orders has several rows), otherwise as rows. Needs
    visitor-level data (every visitor, 0 for non-buyers) before zero rows are
    filtered out. Returns None when any variant has no zero rows: the file
    then holds orders only, and counting them would give an order rate of 100%.
    """
    labels = df['experience_variant_label']
    if UNIT_COL in df.columns:
        counts = df[UNIT_COL].groupby(labels, observed=True).nunique()
    else:
        counts = labels.groupby(labels, observed=True).size()
    zeros = (df[kpi] == 0).groupby(labels, observed=True).sum()
    if counts.empty or (zeros == 0).any():
        return None
    return {label: int(n) for label, n in counts.items()}


def _fmt_pair(a, b, p=None):
    """Format a post-hoc pair for the conclusion, e.g. 'B vs A (p=0.0012)'."""
    label = f"{a} vs {b}"
    if p is not None and pd.notna(p):
        label += f" (p={p:.4g})"
    return label

# Log transform data
def log_transform_data(df, kpi):
    df_copy = df.copy() # Create a copy to avoid SettingWithCopyWarning
    df_copy[kpi] = np.log1p(df_copy[kpi])  # log1p prevents log(0) issues
    return df_copy

# Perform statistical tests and provide conclusions

def _fmt_money(x):
    """Formats a monetary value for display, handling unbounded CI edges."""
    if x is None or (isinstance(x, float) and (np.isinf(x) or np.isnan(x))):
        return "Unbounded"
    return f"€{x:,.0f}"


GROUP_COL = 'experience_variant_label'

APPROACHES = {
    "Heuristic (Auto-detect)": ContinuousApproach.HEURISTIC,
    "Gamma GLM": ContinuousApproach.GAMMA_GLM,
}

STAT_LABELS = {
    "F": "F-statistic",
    "H": "H-statistic",
    "U": "U-statistic",
    "D2": "D² (squared Mahalanobis distance of the lognormal test)",
    # Not produced by FOE 3.2.0 (the Gamma and count routes report F); kept for
    # older results.
    "LR": "Likelihood Ratio Statistic",
    "Wald": "Wald statistic (χ²)",
}


def _label(labels: dict[str, str], name: str | None) -> str:
    """Display label for a FOE statistic/effect name, which may be None."""
    if name is None:
        return ""
    return labels.get(name, name)

EFFECT_LABELS = {
    "eta_squared": "Eta-Squared",
    "partial_eta_squared": "Partial Eta-Squared",
    "eta_squared_h": "Eta-squared_H",
    "rank_biserial": "Rank-Biserial Correlation",
}

ADJUSTMENT_LABELS = {
    "bonferroni": "Bonferroni",
    "tukey": "Tukey",
    "games-howell": "Games-Howell",
}


def _posthoc_method(statistic_name):
    """How a vs-control post-hoc compares each pair, by its statistic_name."""
    if statistic_name == "t":
        return ("a pairwise Welch t-test of means (positive t: the variant's mean is "
                "higher than the control's)")
    if statistic_name == "log_ratio":
        return ("a pairwise lognormal test of means (log of the ratio of means; "
                "positive: the variant's mean is higher than the control's)")
    if statistic_name == "z":  # FOE before 3.2.0
        return ("a pairwise Wald z-test of means (positive z: the variant's mean is "
                "higher than the control's)")
    if statistic_name == "LR":  # FOE before 3.2.0
        return "a pairwise Likelihood Ratio Test"
    return f"a pairwise test ({statistic_name})"


def _posthoc_table(posthoc):
    """One row per PairwiseComparisonResult; 'X vs Y' means X minus Y."""
    adjustment = ADJUSTMENT_LABELS.get(posthoc[0].adjustment, posthoc[0].adjustment)
    stat_name = posthoc[0].statistic_name
    # The Welch t post-hocs (Gamma and count routes) fill mean_diff without a
    # CI; the lognormal post-hoc fills both. So the two are checked separately.
    has_diff = any(r.mean_diff is not None for r in posthoc)
    has_ci = any(r.ci_low is not None and r.ci_high is not None for r in posthoc)
    rows = []
    for r in posthoc:
        row = {"Comparison": r.comparison, f"Statistic ({stat_name})": round(r.statistic, 4)}
        if posthoc[0].adjustment == "bonferroni":
            # Tukey / Games-Howell p-values are adjusted by construction, so
            # only Bonferroni has a separate raw p-value worth showing.
            row["p-value"] = round(r.p_value, 4)
        row[f"p-adj ({adjustment})"] = round(r.p_adj, 4)
        if has_diff:
            row["Mean diff (X − Y)"] = round(r.mean_diff, 4) if r.mean_diff is not None else None
        if has_ci:
            row["CI low"] = round(r.ci_low, 4) if r.ci_low is not None else None
            row["CI high"] = round(r.ci_high, 4) if r.ci_high is not None else None
        row["Significant"] = "✅" if r.is_significant else "❌"
        rows.append(row)
    return pd.DataFrame(rows)


def _significance_vs_control(result, control, labels):
    """Per-challenger significance against the control, for the business case.

    Always from the test of means (result.is_significant, or the post-hoc's
    per-pair is_significant), never from distribution_is_significant: a
    distribution difference at equal means is not a revenue effect.
    """
    if len(labels) == 2:
        return {label: result.is_significant for label in labels if label != control}
    significance = {}
    for r in result.posthoc_results or []:
        if control in (r.group_a, r.group_b):
            other = r.group_b if r.group_a == control else r.group_a
            significance[other] = r.is_significant
    return significance


def _render_distribution_test(result, labels):
    """Secondary line: the distribution test and, on the Gamma route, the fit.

    The distribution test only says whether the values are distributed
    differently (shape, spread, typical values). It is never a winner.
    """
    if result.distribution_test_name:
        st.write(f"**Distribution test (secondary): {result.distribution_test_name}**")
        parts = []
        if result.distribution_test_statistic is not None:
            parts.append(f"statistic = {result.distribution_test_statistic:.4f}")
        if result.distribution_p_value is not None:
            parts.append(f"p-value = {result.distribution_p_value:.4g}")
        if result.distribution_effect_size is not None:
            name = _label(EFFECT_LABELS, result.distribution_effect_size_name)
            parts.append(f"{name} = {result.distribution_effect_size:.4f}")
        if parts:
            st.write("* " + ", ".join(parts))
        if result.distribution_is_significant and not result.is_significant:
            st.caption(
                "The distributions differ (shape, spread or typical values), but the "
                "means do not differ significantly. This is not a winner: no variant "
                "changes the average."
            )
        else:
            st.caption(
                "Says only whether the values are distributed differently (shape, spread "
                "or typical values). It does not test the means and never names a winner."
            )
        if result.distribution_effect_size_name == "rank_biserial" and len(labels) == 2:
            st.caption(f"Rank-biserial: positive values mean '{labels[1]}' tends to be "
                       f"higher than '{labels[0]}'.")

    if result.gof_p_values:
        fit = ", ".join(f"'{k}': p = {v:.4g}" for k, v in result.gof_p_values.items())
        # FOE adds a warning (shown below) when any p < 0.05.
        st.write(f"* Gamma goodness of fit (Kolmogorov-Smirnov): {fit}")


def _render_two_part(result):
    """Two-part breakdown of a mostly-zero per-visitor KPI (FOE's TwoPartResult).

    One row for conversion and one for spend per buyer. Context for the test
    of means per visitor, which stays the main result; neither row names a
    winner.
    """
    tp = result.two_part
    if tp is None:
        return

    def per_variant(values, fmt):
        return ", ".join(f"'{k}': {fmt(v)}" for k, v in values.items())

    def p_text(p):
        return "could not be tested" if p is None else f"{p:.4g}"

    spend_stat = tp.spend_test_statistic_name
    rows = [
        {
            "Part": "Conversion",
            "Per variant": per_variant(tp.conversion_rates, lambda v: f"{v:.2%}"),
            "Test": tp.conversion_test_name,
            "Statistic": f"χ² = {tp.conversion_statistic:.4f}",
            "p-value": p_text(tp.conversion_p_value),
            "Significant": "✅" if tp.conversion_is_significant else "❌",
        },
        {
            "Part": "Spend per buyer",
            "Per variant": per_variant(tp.spend_means, lambda v: f"{v:.2f}"),
            "Test": tp.spend_test_name,
            "Statistic": (f"{spend_stat} = {tp.spend_statistic:.4f}"
                          if tp.spend_statistic is not None else "—"),
            "p-value": p_text(tp.spend_p_value),
            "Significant": ("—" if tp.spend_is_significant is None
                            else "✅" if tp.spend_is_significant else "❌"),
        },
    ]
    st.write(f"**Two-part breakdown ({tp.zero_share:.0%} of the rows are zero)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Mean per visitor = conversion rate × mean spend per buyer. These tests show "
        "where a difference comes from; the test of means per visitor above is the "
        "main result, and neither part names a winner on its own."
    )


def _ratio_ci_text(r):
    if np.isinf(r.ratio_ci_low) or np.isinf(r.ratio_ci_high):
        return "unbounded"
    return f"{r.ratio_ci_low:.4f} to {r.ratio_ci_high:.4f}"


def _render_mean_comparisons(result):
    """Each variant against the control (FOE MeanComparison).

    The lognormal route and the ratio test (with a control) fill
    result.mean_comparisons. Intervals are at 1 − alpha (not
    Bonferroni-adjusted, unlike the post-hoc table's).
    """
    rows = result.mean_comparisons or []
    if not rows:
        return
    level = rows[0].confidence_level
    is_delta = rows[0].method == "delta"
    value = "Value per order" if is_delta else "Mean"
    table = pd.DataFrame([
        {
            "Variant": r.variant,
            f"{value} (variant)": round(r.mean_variant, 4),
            f"{value} (control)": round(r.mean_control, 4),
            "Difference": round(r.mean_diff, 4),
            "Difference CI": f"{r.ci_low:.4f} to {r.ci_high:.4f}",
            "Ratio": round(r.ratio, 4),
            "Ratio CI": _ratio_ci_text(r),
        }
        for r in rows
    ])
    if is_delta:
        st.write(f"**Value per order against the control '{rows[0].control}' (ratio of "
                 f"totals, {level:.0%} intervals)**")
    else:
        st.write(f"**Means against the control '{rows[0].control}' (lognormal test, "
                 f"{level:.0%} intervals)**")
    st.dataframe(table, hide_index=True)
    if is_delta:
        st.caption(
            "Each variant's total over its number of orders, with orders grouped by "
            "buyer (delta method). The ratio CI is Fieller's interval; 'unbounded' means "
            "the control's value is too imprecise to bound a ratio, so read the "
            "difference instead. A ratio of 1.05 means the variant's value per order is "
            "5% higher."
        )
    else:
        st.caption(
            "Means estimated under the lognormal model, so they can differ slightly from "
            "the sample means below. A ratio of 1.05 means the variant's mean is 5% higher. "
            "These intervals are not adjusted for multiple comparisons; the post-hoc "
            "table's are."
        )


def _business_case_range_note(rows, grouped_orders=False):
    """Which interval each business-case row's confidence range comes from."""
    methods = {r.get("interval_method") for r in rows}
    if "lognormal" in methods:
        return ("Confidence range: the lognormal test's own interval for the difference "
                "of the means per visitor (two-sided), so it agrees with the test.")
    if grouped_orders:
        return ("Confidence range: normal approximation (delta method) from the order "
                "rates and the standard errors of the value per order, with orders "
                "grouped by buyer.")
    return ("Confidence range: normal approximation from the standard errors of the "
            "means (delta method).")


def perform_stat_tests_and_conclusions(
    df, kpi, approach, unit="per_transaction", control_label=None,
    count_max_unique=50, count_max_unique_ratio=0.05,
    include_business_case=False, test_duration_days=None, visitor_counts=None,
):
    st.write("---") # Separator
    st.write("## Statistical Test Results")
    kpi_label = kpi.replace('_', ' ')
    unit_label = f"{kpi_label} per visitor" if unit == "per_visitor" else f"{kpi_label} per transaction"
    st.write(f"_Analysis unit: **{unit_label}**._")

    # Per transaction with a visitor id column, FOE groups a buyer's orders
    # (delta-method test of the ratio of totals). Per visitor the rows already
    # are visitors, so the column isn't passed.
    unit_col = UNIT_COL if unit == "per_transaction" and UNIT_COL in df.columns else None

    # FOE compares variant labels as strings. Casting once keeps the control,
    # the post-hoc labels and the business-case keys aligned, also for
    # numeric labels such as 0 / 1.
    analysis_df = df[[GROUP_COL, kpi] + ([unit_col] if unit_col else [])].copy()
    analysis_df[GROUP_COL] = analysis_df[GROUP_COL].astype(str)
    if unit_col:
        # The "string" dtype keeps empty ids missing (astype(str) would make
        # them "nan"), so FOE reports them instead of grouping them as one buyer.
        analysis_df[unit_col] = analysis_df[unit_col].astype("string")
    control = str(control_label) if control_label is not None else None

    try:
        config = ContinuousMetricConfig(
            kpi=kpi,
            group_col=GROUP_COL,
            approach=APPROACHES[approach],
            unit=AnalysisUnit(unit),
            unit_col=unit_col,
            control_label=control,
            count_max_unique=int(count_max_unique),
            count_max_unique_ratio=float(count_max_unique_ratio),
        )
        result = ContinuousMetricEngine().run_comparison_suite(analysis_df, config)
    except ValueError as e:
        st.error(f"The analysis could not be run: {e}")
        return
    except Exception as e:
        st.error(f"An error occurred during the statistical analysis: {e}")
        return

    is_heuristic = config.approach == ContinuousApproach.HEURISTIC
    is_count = result.test_name == NB_TEST
    is_ratio = result.test_name == RATIO_TEST
    labels = [row[GROUP_COL] for row in result.summary_stats]  # sorted, as FOE tests them
    num_groups = len(labels)

    # --- 1. Assumption Checks ---
    if is_ratio:
        # Replaces both routes per transaction; no normality or variance checks run.
        st.write("### 1. Assumption Checks")
        st.info("Diagnostic tests (normality/Levene) skipped. With orders grouped by "
                "buyer, the ratio of totals is compared with the delta method, which "
                "relies on the number of buyers rather than on the shape of the order "
                "values.")
    elif is_heuristic:
        st.write("### 1. Assumption Checks")
        if is_count:
            st.info("**Detected: discrete count metric.** Testing the mean counts with "
                    "Welch's test on the counts instead of the continuous-data decision "
                    "tree; a Negative Binomial fit reports the dispersion α.")
            kpi_values = pd.to_numeric(analysis_df[kpi], errors="coerce").dropna()
            ratio = result.variance_mean_ratio
            ratio_text = f" (Variance/Mean ratio = {ratio:.2f})" if ratio is not None else ""
            st.write(f"* Mean = {kpi_values.mean():.4f}, Variance = {kpi_values.var():.4f}{ratio_text}")
            if ratio is not None and ratio <= 1.05:
                st.caption("_Variance ≈ Mean: little overdispersion; a Poisson model "
                           "would likely also fit._")
            else:
                st.caption("_Variance > Mean: overdispersion present, which is why a "
                           "binomial or Poisson z-test would understate the noise here. "
                           "Welch's test uses each variant's own variance._")
        else:
            st.write("_(Based on Normality of Residuals and Homogeneity of Variance)_")
            st.write("**Normality of Residuals (D'Agostino's K² Test):**")
            if result.normality_stat is not None:
                st.write(f"* Statistic (K²) = {result.normality_stat:.4f}")
                st.write(f"* p-value = {result.normality_p:.4f}")
                st.write(f"* _Conclusion: Residuals are likely {'normally distributed' if result.is_normal else 'NOT normally distributed'}._")
            else:
                st.caption(
                    "Fewer than 20 residuals — too few for a reliable omnibus "
                    "normality test; a rank test is used as the main test."
                )

            st.write("**Homogeneity of Variance (Levene's Test):**")
            if result.levene_stat is not None:
                st.write(f"* Statistic = {result.levene_stat:.4f}")
                st.write(f"* p-value = {result.levene_p:.4f}")
            else:
                st.write("* Levene's test could not be computed (e.g. a variant without spread).")
            st.write(f"* _Conclusion: Variances are likely {'homogeneous (equal)' if result.is_homogeneous else 'NOT homogeneous (unequal)'}._")
    else:
        if unit == "per_visitor":
            st.info("Diagnostic tests (normality/Levene) skipped. Using a two-part hurdle model (Bernoulli × Gamma) that includes non-converting visitors (zeros).")
        else:
            st.info("Diagnostic tests (normality/Levene) skipped. Gamma GLM is robust to non-normal, skewed data.")

    # --- 2. Main Statistical Test ---
    st.write("### 2. Main Comparison Test")
    st.info(f"**Test Chosen:** {result.test_name}")
    reason = test_reason(result)
    if reason:
        st.markdown(f"_Reason: {reason}_")
    few_buyers = min_ratio_units(result)
    if few_buyers is not None and few_buyers < RATIO_MIN_UNITS:
        st.warning(f"Treat the result as provisional: a variant has only {few_buyers:,} "
                   f"buyers, and FOE measured this test's error rate from "
                   f"{RATIO_MIN_UNITS} buyers a variant.")

    if result.test_statistic is not None:
        stat_line = f"* {_label(STAT_LABELS, result.test_statistic_name)} = {result.test_statistic:.4f}"
        if result.test_statistic_name == "U":
            stat_line += f" (for '{labels[0]}')"
        st.write(stat_line)
    st.write(f"* p-value = {result.p_value:.4g}")
    if result.dispersion_alpha is not None:
        st.write(f"* Estimated dispersion (α): {result.dispersion_alpha:.4f}")
        if result.dispersion_alpha == 0.0:
            st.caption("α = 0: the counts show no overdispersion, so the Negative Binomial "
                       "fit reduces to Poisson. The test of means does not depend on α.")
    if result.effect_size is not None:
        effect_label = _label(EFFECT_LABELS, result.effect_size_name)
        st.write(f"* _Effect Size ({effect_label}): {result.effect_size:.4f}_")
        if result.effect_size_name == "rank_biserial":
            st.caption(f"Positive values mean '{labels[1]}' tends to be higher than '{labels[0]}'.")
        elif result.effect_size_name == "eta_squared_h":
            st.caption("Clamped at 0: values below 0 mean no effect.")

    _render_distribution_test(result, labels)
    _render_two_part(result)
    _render_mean_comparisons(result)

    for warning in result.warnings:
        st.warning(warning)
    note = orders_note(result, fix=(
        "Map the visitor id column in the column mapping above to group a buyer's orders."))
    if note:
        st.warning(note)
    other_flags = [getattr(f, "value", f) for f in result.risk_flags]
    other_flags = [f for f in other_flags if f not in HANDLED_RISK_FLAGS]
    if other_flags:
        st.caption(f"FOE risk flags: {', '.join(other_flags)}.")

    # --- Post-hoc ---
    significant_pairs = []
    posthoc = result.posthoc_results
    if posthoc:
        st.info(f"**Post-Hoc Test ({result.posthoc_test_name}):**")
        if is_ratio:
            st.markdown(f"_Each treatment variant's value per order is compared against the "
                        f"control **'{control}'** with a delta-method z test (orders grouped "
                        f"by buyer), Bonferroni-corrected. The global p-value is the "
                        f"smallest adjusted one._")
        elif "vs control" in (result.posthoc_test_name or ""):
            st.markdown(f"_Reason: the global test was significant. Each treatment variant is "
                        f"compared against the control **'{control}'** with "
                        f"{_posthoc_method(posthoc[0].statistic_name)}, Bonferroni-corrected._")
            if posthoc[0].statistic_name == "log_ratio":
                st.caption("CI low / CI high: interval for the difference of the means, "
                           "at the Bonferroni level (1 − α / comparisons).")
        else:
            st.markdown("_Reason: the global test was significant. Every pair of variants is "
                        "compared to identify which specific groups differ. **'X vs Y'** "
                        "reads as X minus Y._")
        st.dataframe(_posthoc_table(posthoc), hide_index=True)
        significant_pairs = [_fmt_pair(r.group_a, r.group_b, r.p_adj) for r in posthoc if r.is_significant]
    elif num_groups > 2 and not result.is_significant:
        st.info("Global test is not significant; pairwise comparisons are not required.")

    # --- 3. Summary Statistics ---
    st.write("### 3. Descriptive Statistics")
    summary_stats = pd.DataFrame(result.summary_stats).set_index(GROUP_COL)
    if is_ratio:
        st.caption(f"Per variant: total {kpi_label} over the number of orders, its "
                   "standard error with orders grouped by buyer (delta method), the "
                   "buyers and the orders.")
        st.dataframe(summary_stats.rename(columns={
            "ratio": f"{kpi_label} per order", "se": "Standard error",
            "units": "Buyers", "orders": "Orders",
        }))
        if not summary_stats.empty:
            best = summary_stats["ratio"].idxmax()
            st.write(f"* The variant with the highest {kpi_label} per order is **'{best}'** "
                     f"({summary_stats['ratio'].max():.4f}).")
    else:
        st.caption(f"Means and standard deviations are computed per {unit_label.split(' per ')[-1]} (analysis unit: {unit_label}).")
        st.dataframe(summary_stats)
    if not summary_stats.empty and not is_ratio:
        highest_mean_variant = summary_stats['mean'].idxmax()
        highest_mean_value = summary_stats['mean'].max()
        st.write(f"* The variant with the highest mean is **'{highest_mean_variant}'** ({highest_mean_value:.4f}).")

        # Check if std calculation is possible (requires >1 sample per group)
        if summary_stats['count'].min() > 1:
            highest_std_variant = summary_stats['std'].idxmax()
            highest_std_value = summary_stats['std'].max()
            st.write(f"* The variant with the highest standard deviation is **'{highest_std_variant}'** ({highest_std_value:.4f}).")
        else:
            st.write("* Standard deviation calculation requires more than one sample per group.")

    # --- Business Case (optional) ---
    if include_business_case and test_duration_days:
        st.write("### Business Case")
        with st.expander("How is this calculated?"):
            st.markdown(
                "For **per visitor** analysis, each variant's mean KPI value already "
                "represents € (or units) per visitor, since non-converting visitors "
                "are counted as 0. For **per transaction** analysis, the mean is € "
                "per order, so it's combined with each variant's order rate "
                "(orders ÷ total visitors) to get the same per-visitor economics. "
                "The difference between a variant and the control is then projected "
                "over 183 days using the site's average daily visitor volume, with a "
                "95% confidence range from the standard errors of the underlying means "
                "(and order rates, for per-transaction; with a visitor id column the "
                "value per order is the ratio of totals, its standard error with a "
                "buyer's orders grouped). When the lognormal test of "
                "means was used per visitor, the difference and its range come from "
                "that test instead (means estimated under the lognormal model), so the "
                "range agrees with the test."
            )

        st.caption(f"_Control (baseline) variant: **{control}**._")
        if is_ratio:
            group_stats = ratio_group_stats(result.summary_stats, GROUP_COL)
        else:
            group_stats = {row[GROUP_COL]: row for row in result.summary_stats}

        if control is None or control not in group_stats:
            st.error(
                f"Control variant '{control}' has no data after processing "
                "(e.g. it may have been entirely removed by outlier handling)."
            )
        elif unit == "per_transaction" and not visitor_counts:
            st.info(
                "Provide total visitor counts per variant above to enable the "
                "business case for per-transaction analysis."
            )
        else:
            try:
                if unit == "per_visitor":
                    daily_visitors = len(analysis_df) / test_duration_days
                    bc_counts = None
                else:
                    assert visitor_counts  # guaranteed by the per_transaction check above
                    daily_visitors = sum(visitor_counts.values()) / test_duration_days
                    bc_counts = {str(k): v for k, v in visitor_counts.items()}

                bc_results = ContinuousMetricEngine().run_business_case(
                    group_stats=group_stats,
                    control_label=control,
                    unit=config.unit,
                    daily_visitors=daily_visitors,
                    visitor_counts=bc_counts,
                    alternative=AlternativeHypothesis.TWO_SIDED,
                    projection_period=183,
                    significance_by_variant=_significance_vs_control(result, control, labels),
                    # Lognormal route: project from the test's own interval. FOE
                    # accepts it per visitor only (per transaction the order
                    # rates have to enter the interval too).
                    mean_comparisons=(result.mean_comparisons
                                      if unit == "per_visitor" else None),
                )
                st.caption(_business_case_range_note(bc_results, grouped_orders=is_ratio))

                for res in bc_results:
                    st.write(f"**{res['variant']}** vs **{control}**")
                    bc_col1, bc_col2 = st.columns(2)
                    bc_col1.metric(
                        f"Projected Impact ({res['projection_period']}d)",
                        _fmt_money(res["point_estimate"]),
                    )
                    bc_col2.metric(
                        "Confidence Range",
                        f"{_fmt_money(res['ci_low'])} to {_fmt_money(res['ci_high'])}",
                    )
                    st.caption(res["conclusion"])
            except Exception as e:
                st.error(f"Business case calculation failed: {e}")

        st.write("---")

    # --- 4. Conclusion ---
    st.write("### 4. Conclusion")
    effect_size = result.effect_size

    if result.is_significant:
        st.success(f"**A statistically significant difference was detected between the groups (p = {result.p_value:.4g}, using {result.test_name}).**")
        heavy_tail = heavy_tail_note(result, analysis_df, kpi, GROUP_COL)
        if heavy_tail:
            (st.info if result.test_name == LOGNORMAL_TEST else st.warning)(heavy_tail)

        if num_groups > 2:
            if significant_pairs:
                st.write("**Significant pairwise differences** (after multiple-comparison correction):")
                for pair in significant_pairs:
                    st.markdown(f"* {pair}")
                st.markdown("_Refer to the summary statistics above to see which side of each pair is higher._")
            elif posthoc:
                st.write("The global test is significant, but no individual pair remained significant after multiple-comparison correction. See the post-hoc table above.")
            else:
                st.write("No post-hoc comparisons were available; see the warnings above.")

        elif num_groups == 2:
            means = {row[GROUP_COL]: row["ratio" if is_ratio else "mean"]
                     for row in result.summary_stats}
            if result.test_name in ("Mann-Whitney U", "Kruskal-Wallis"):
                # Rank-test fallback: compares typical values, not means.
                st.write(f"Values in '{labels[0]}' and '{labels[1]}' differ significantly, "
                         "but this rank test does not compare averages, so no variant "
                         "can be named as having the higher mean.")
            elif is_ratio:
                best = max(means, key=lambda label: means[label])
                st.write(f"The {kpi_label} per order of '{labels[0]}' and '{labels[1]}' differs "
                         f"significantly; **'{best}'** has the higher value per order "
                         f"({means[best]:.4f}).")
            else:
                best = max(means, key=lambda label: means[label])
                st.write(f"The means of '{labels[0]}' and '{labels[1]}' differ significantly; "
                         f"**'{best}'** has the higher mean ({means[best]:.4f}).")

        # Effect Size Guidance
        if effect_size is not None:
            st.write(f"_Consider the effect size ({effect_size:.4f}) to evaluate the practical importance of this difference._")
        else:
            st.write("_Consider evaluating the relative lift to understand the practical importance of this difference._")

    else:
        st.info(f"**No statistically significant difference was detected between the groups (p = {result.p_value:.4g}, using {result.test_name}).**")
        # Add advice on checking effect size even if not significant
        if effect_size is not None:
            st.write(f"_The observed differences are likely due to chance. The effect size ({effect_size:.4f}) may indicate the magnitude of any observed, non-significant difference._")
        else:
            st.write("_The observed differences are likely due to chance. Consider calculating the effect size if understanding the magnitude of non-significant differences is important._")
        st.markdown("_If a meaningful difference was expected, potential reasons include insufficient data (low power) or a truly small effect. Consider effect size and sample size._")
        if result.distribution_is_significant:
            st.warning(
                f"The distribution test ({result.distribution_test_name}, "
                f"p = {result.distribution_p_value:.4g}) is significant: the variants' values "
                "are distributed differently (shape, spread or typical values). The means do "
                "not differ significantly, so **no winner can be named**."
            )

    st.write("---")

@st.cache_data(show_spinner=True)
def _read_csv_cached(uploaded_file):
    sample = uploaded_file.read(2048).decode('utf-8', errors='ignore')
    uploaded_file.seek(0)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=';,')
        sep = dialect.delimiter
    except csv.Error:
        sep = ','  # fallback default
    return pd.read_csv(uploaded_file, sep=sep)


LOG_QQ_MAX_POINTS = 2000  # per variant; evenly spaced quantiles, so the tails stay in
LOG_QQ_MIN_POSITIVE = 8   # FOE's lognormal check needs 8 positive values per variant


def _log_qq_points(frame, kpi):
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


def _render_log_qq(points):
    """QQ plot of the log positive values per variant (see _log_qq_points)."""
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


def _distribution_plot_frame(frame, kpi, unit):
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

# Main Streamlit app
def run():
    st.title("User Level Analysis")
    """
    This calculator lets you analyze revenue data or the amount of items of ecommerce transactions (or leads) for your online experiments. See the example CSV file for what you need to upload. 
    You're not limited to just A and B, but can add more labels when applicable (C, D, etc.).

    The app will identify outliers, fit models, and perform statistical tests. Based on the test results and the output of the highest average and highest standard deviation, you can determine which variant won.
    """
    # Load documentation
    render_documentation()

    st.download_button(
        label="Download CSV Template",
        data=pd.DataFrame({
            "experience_variant_label": ["A", "B", "B", "A"],
            "visitor_id": ["u1", "u2", "u2", "u3"],
            "total_item_quantity": [5, 2, 4, 1],
            "purchase_revenue": [114.35, 45.74, 91.48, 22.87],
            "profit": [34.10, 12.50, 27.30, 5.60]
        }).to_csv(index=False),
        file_name="template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        # --- Preprocessing progress bar ---
        prep_bar = st.progress(0, text="Reading the uploaded file…")
        raw_df, read_error = read_uploaded_csv(uploaded_file, _read_csv_cached)
        prep_bar.empty()
        if read_error:
            st.error(read_error)
            return

        mapping = render_column_mapper(raw_df, COLUMN_SPECS, key_prefix="ula")
        if mapping is None:
            return

        prep_bar = st.progress(55, text="Cleaning and validating columns…")
        df, errors, notes = preprocess_data(apply_mapping(raw_df, mapping))
        prep_bar.progress(100, text="Preprocessing complete.")
        prep_bar.empty()

        if errors:
            for error in errors:
                st.error(error)
            return
        for note in notes:
            st.info(note)

        st.write("### A random sample of your data:")
        st.write(df.sample(min(10, len(df))))

        possible_kpis = ['purchase_revenue', 'total_item_quantity', 'profit']
        available_kpis = [col for col in possible_kpis if col in df.columns]

        if 'profit' in df.columns:
            # Check for negative values
            if df['profit'].min() < 0:
                st.warning("Warning: Your 'profit' column contains negative values. This is common (losses), but be aware of how this impacts log transformations or specific tests.")

        # If no valid KPIs are found, stop
        if not available_kpis:
            st.error("Choose at least one KPI column (revenue, item quantity or profit) in the column mapping above.")
            return

        kpi = st.selectbox("Select the KPI to analyze:", available_kpis)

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
        n_neg = int((kpi_series < 0).sum())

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

        # --- Control variant (one selector for post-hocs and business case) ---
        control_label_input = st.selectbox(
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

        # Detection threshold: the chosen SD count, else a default of 5 SD
        # (for reporting under None / Log Transform / Percentile, and for
        # Removal + Percentile).
        detect_k = outlier_stdev if method == 'Standard Deviation' and outlier_stdev is not None else 5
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

        # Distribution charts. For zero-inflated per-visitor data, chart the
        # converting (non-zero) rows so the zero spike doesn't crush the scale.
        num_variants = len(df['experience_variant_label'].unique())
        raw_plot_df, raw_min, raw_max, raw_note = _distribution_plot_frame(df, kpi, unit)

        col1, col2 = st.columns(2)
        with col1:
            #st.write("### Raw Data Box Plot")
            fig_box, ax_box = plt.subplots()
            sns.boxplot(x='experience_variant_label', y=kpi, data=raw_plot_df, palette=sns.color_palette("hls", num_variants), hue='experience_variant_label', legend=False)
            if raw_min is not None:
                ax_box.set_ylim(raw_min, raw_max)
            plt.title("Raw Data Box Plot")
            st.pyplot(fig_box)
            if raw_note:
                st.caption(raw_note)
            plt.clf()

        with col2:
            #st.write("### Raw Data Histogram with KDE")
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


        if st.button("Calculate my test results", type="primary"):
            action_bar = st.progress(0, text="Preparing data…")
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

            action_bar.progress(20, text="Applying outlier handling…")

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

            action_bar.progress(45, text="Fitting model…")

            # --- Refit the OLS model after outlier handling ---
            # Only used for the residual charts below; the tests run in FOE.
            model_after = None
            if analysis_approach != "Gamma GLM":
                try:
                    model_after = smf.ols(f'{kpi} ~ C(experience_variant_label)', data=processed_df).fit()
                except Exception as e:
                    st.warning(f"Could not fit the OLS model for the residual charts: {e}")

            action_bar.progress(60, text="Rendering diagnostic charts…")

            # --- Processed Data Plots (using the processed data) ---
            num_variants = len(processed_df['experience_variant_label'].unique())
            proc_plot_df, processed_min, processed_max, proc_note = _distribution_plot_frame(processed_df, kpi, unit)

            # QQ plot: for non-negative, non-count KPIs (revenue) the logs of the
            # positive values, which is what decides the lognormal test; for
            # negative values (profit) or count KPIs the OLS residuals.
            kpi_values = pd.to_numeric(processed_df[kpi], errors="coerce").dropna()
            is_count = (
                analysis_approach == "Heuristic (Auto-detect)"
                and ContinuousMetricEngine.is_count_kpi(
                    kpi_values, count_max_unique, count_max_unique_ratio / 100.0)
            )
            log_qq = {} if is_count else _log_qq_points(processed_df, kpi)

            rfcol1, rfcol2 = st.columns(2)

            with rfcol1:
                #st.write("### Refitted Data Box Plot")
                fig_box, ax_box = plt.subplots()
                sns.boxplot(x='experience_variant_label', y=kpi, data=proc_plot_df, palette=sns.color_palette("hls", num_variants), hue='experience_variant_label', legend=False)
                if processed_min is not None:
                    ax_box.set_ylim(processed_min, processed_max)
                plt.title("Refitted Data Box Plot")
                st.pyplot(fig_box)
                if proc_note:
                    st.caption(proc_note)
                plt.clf()

                if log_qq:
                    _render_log_qq(log_qq)
                    left_out = sorted(set(processed_df[GROUP_COL].astype(str)) - set(log_qq))
                    if left_out:
                        st.caption(f"Not shown (fewer than {LOG_QQ_MIN_POSITIVE} positive "
                                   f"values or no spread): {', '.join(left_out)}.")
                elif model_after is not None:
                    #st.write("### Refitted QQ Plot")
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

            with rfcol2:
                if model_after is not None:
                    #st.write("### Refitted Data Histogram with KDE")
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

            action_bar.progress(80, text="Running statistical tests…")
            perform_stat_tests_and_conclusions(
                processed_df, kpi, analysis_approach, unit,
                control_label=control_label_input,
                count_max_unique=count_max_unique,
                count_max_unique_ratio=count_max_unique_ratio / 100.0,
                include_business_case=include_business_case,
                test_duration_days=test_duration_days,
                visitor_counts=visitor_counts_input,
            )
            action_bar.progress(100, text="Analysis complete.")
            action_bar.empty()
            
if __name__ == "__main__":
    run()
