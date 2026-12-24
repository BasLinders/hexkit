"""The page's "how to use" expanders."""

import streamlit as st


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
