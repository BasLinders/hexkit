"""The method documentation shown above the inputs."""

import streamlit as st


def display_dynamic_documentation(analysis_method):
    st.subheader(f"Documentation: {analysis_method}")

    if analysis_method == "Frequentist Analysis":
        with st.expander("Frequentist Analysis: What it provides"):
            st.markdown("""
            This engine focuses on **Null Hypothesis Statistical Testing (NHST)** to determine if the observed difference between variants is statistically significant.

            * **Fixed-Horizon Testing:** Ideal for tests where you have a pre-determined sample size.
            * **Error Control:** Strictly controls for **Type I Errors** (False Positives) via $p$-values.
            * **Dual-Gate Evaluation:** First, it checks for a traditional superior win ($p < 0.05$). If that isn't met, it automatically pivots to a **Non-Inferiority Test**.
            * **Risk Mitigation:** Specifically designed for feature parity tests or migrations where the primary goal is "Do No Harm."
            * **Overdispersion Correction (Safety Net):** Uses historical daily aggregate data to detect environmental traffic noise, safely inflating confidence intervals to protect against false positives that standard A/B testing calculators miss.
            """)

        with st.expander("Frequentist: How it works"):
            st.markdown(r"""
            1.  **Metric Calculation:** Calculates the standard conversion rates and uses a $z$-test for proportions.
            2.  **Standard Error Calculation:** The engine uses an **unpooled standard error** $(SE_{unpooled})$ that incorporates the variance adjustment factor ($\varphi$):
                $$SE = \sqrt{\frac{p_c(1-p_c)\varphi}{n_c} + \frac{p_v(1-p_v)\varphi}{n_v}}$$
            3.  **Non-Inferiority Z-Score:** We calculate the $Z$-stat by adding the **Non-Inferiority Margin ($\Delta$)** back into the observed difference:
                $$Z_{NI} = \frac{(CR_v - CR_c) + \Delta}{SE_{unpooled}}$$
            4.  **Lower Bound Estimation:** The engine calculates the lower bound of the difference. If this bound stays above $-\Delta$, the variant is considered "safe."
            5.  **Overdispersion Correction:** Real-world web traffic is never as perfectly stable as a theoretical coin flip. If historical daily data is provided, the engine compares your actual day-to-day variance against the pure binomial minimum, after stripping day-of-week seasonality and correcting for the degrees of freedom consumed by that fit. The ratio $\varphi = \sigma^2_{observed} / \sigma^2_{binomial}$ is used to scale the standard error.
            """)

        with st.expander("Frequentist: Interpretation"):
            st.markdown(r"""
            * **p-value (Z-test):** If $p < 0.05$, we reject the null hypothesis. There is less than a 5% chance the observed lift is due to random noise.
            * **Confidence Intervals (CI):** The difference CI uses the family-wise (Šidák) level when 3+ variants are present, so it agrees with the significance verdict. If the CI for the *relative lift* does not cross $0\%$, the result is statistically significant.
            * **P-value (Non-Inferiority):** Tests the null hypothesis that the Variant is worse than the Control by more than the margin. If $p \le \alpha$, we reject the idea that the variant is a "loser" and label it non-inferior.
            * **Lower Bound of Difference:** Represents the "worst-case scenario" for the variant's performance. If the bound is $-0.5\%$ and your limit is $-1.0\%$, the test passes.
            * **Success Status:** A green success message indicates that while the variant might not be a "winner," it is statistically unlikely to cause a regression beyond your defined tolerance.
            """)

    else:  # Bayesian
        with st.expander("Bayesian Analysis: What it provides"):
            st.markdown("""
            This engine provides a **probabilistic** view of the experiment, moving away from "significant/not significant" to "how much better is it?"

            * **Risk-Aware Decisioning:** Quantifies the **Expected Monetary Risk**: the literal monetary amount you stand to lose if the variant is actually worse.
            * **Business Impact:** Translates the result into a **6-month revenue projection**, valuing each variant at its own AOV and treating that AOV as an uncertain average.
            * **Direct Probabilities:** Gives you a clear "Chance to Beat Control" percentage, plus a "Chance of Higher Revenue" once AOVs are entered.
            """)

        with st.expander("Bayesian: How it works"):
            st.markdown(r"""
            1.  **Prior & Posterior:** Each variant's conversion rate starts from a flat **Beta-Binomial conjugate prior** ($\alpha=1, \beta=1$) and is updated with the observed visitors and conversions.
            2.  **Lift prior:** A normal prior on the log relative lift of every challenger vs control reweights the simulations. By default it is *wide* and centred on 0% (95% of prior mass within roughly −86% to +610%): it favours neither variant and has practically no effect on realistic lifts. A custom prior is centred on your expected lift, with a *narrow* (roughly −18% to +22% at 0%) or *medium* (−39% to +63%) width. Only a prior centred on 0% is skeptical: a narrow prior around a non-zero expected lift is a confident belief in that direction.
            3.  **Monte Carlo Simulation:** 100,000 simulations for the winning probabilities, 20,000 for the uplift distribution and 50,000 for the business case. A warning appears when the lift prior makes the Monte Carlo error of the probabilities visible.
            4.  **Uplift Distribution:** The relative difference in conversion rate between each challenger and the control, across all simulations.
            5.  **Revenue Modeling:** In each simulation, the revenue difference between challenger and control (each variant's conversion rate times its own AOV) at the average daily visitors per variant, over a **183-day horizon**. Each variant's AOV is treated as an uncertain average that becomes more precise the more conversions it has. Using the same traffic for every variant means an uneven traffic split cannot decide the result.

            All calculations run in the First Order Engine (FOE) Bayesian engine.
            """)

        with st.expander("Bayesian: Interpretation"):
            st.markdown(r"""
            * **Chance to win:** The probability that a variant has the highest conversion rate of all variants (bar chart and Results Summary). The verdict compares it with your minimum probability for a winner: at or above it, the challenger is a winner; if the control reaches it, a loss is averted; otherwise the test is inconclusive.
            * **Chance to Beat Control:** The probability that a challenger's conversion rate is higher than the control's. With two variants, this equals the chance to win.
            * **Chance of Higher Revenue:** The probability that a challenger earns more than the control once each variant's AOV is included. It differs from the Chance to Beat Control whenever the AOVs differ.
            * **Expected Total Contribution:** The net expected monetary gain over 6 months. This accounts for both the upside and the downside risk.
            * **Uplift distribution:** One histogram per challenger, showing the relative conversion-rate uplift vs control across all simulations. Green bars are simulations where the challenger is better, red where the control is better, and the dashed line is the observed uplift. A narrower distribution means more certainty.
            """)
