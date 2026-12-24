"""The mSPRT documentation expanders."""

import streamlit as st


def show_documentation():
    with st.expander("Benefits of mSPRT", expanded=False):
        st.markdown("""
        #### Benefits of mSPRT
        Compared to fixed-horizon testing, mSPRT has certain advantages.
        * **Stop winners early:** Deploy successful features days or weeks faster.
        * **Cut losers fast:** A variant that is significantly worse crosses the upper boundary too, and is flagged as a significant loss.
        * **Stop flat tests early:** "Futility" means the data favour no difference over one the size of your MDE, so you can stop and save traffic and/or money. A smaller effect is not ruled out.
        * **Rigorous:** Mathematically valid stopping rules, unlike standard z-tests (The mSPRT boundaries are "always-valid.").
        """)

    with st.expander("Tradeoffs & Limitations of mSPRT", expanded=False):
        st.markdown("""
        #### What mSPRT costs you: statistical power

        The always-valid peeking guarantee is not free. To be valid at *every* point in time,
        mSPRT requires wider decision boundaries than a fixed-horizon test at the same α and β.
        In practice, this means:

        * **More observations on average** to reach a decision when the true effect is small-to-moderate.
          At typical CRO lifts (1–5% relative), expect to need roughly 20–50% more total traffic
          compared to an equivalently-powered fixed-horizon test.
        * **MDE calibration matters.** The sensitivity parameter τ is derived from your Minimum
          Detectable Effect and should match the lift you actually expect to find. If your MDE is
          set too high relative to the real effect, power drops further.
          A rough rule: τ = MDE² (absolute lift, squared). This tool derives τ for you automatically.
        * **Large effects are where mSPRT wins.** When an experiment turns out to have a big effect,
          mSPRT stops early and more than compensates. The power deficit hurts most when effects are
          small and you have to run all the way to the maximum sample size anyway.

        #### When is fixed-horizon the more efficient choice?
        If your primary goal is detecting a small lift with the fewest possible observations, a
        fixed-horizon test is structurally more efficient. The tradeoff above is not a calibration
        artifact — it is a mathematical consequence of always-valid inference. You are paying for
        the right to peek continuously.
        """)

    with st.expander("When to use mSPRT", expanded=False):
        st.markdown("""
        ### When to use mSPRT
        Sequential probability ratio testing is an agile tool. You should use it when:
        * **Safety is a concern:** You want to kill a 'losing' experiment immediately if it's tanking metrics.
        * **The observed effect is huge:** If the new feature is a massive success, mSPRT will let you ship it in (for example) 3 days instead of 14.
        * **The cost of testing is high:** If every user in the experiment costs money, stopping early saves budget.
        * **If you don't believe in p-values:** This tool looks for the Log-Likelihood ratio to cross upper- and lower boundaries, calculated from your alpha and beta values (still technically frequentist, but practical).

        ### When to use fixed-horizon testing
        * If you have a **strict deadline**.
        * mSPRT requires **more average observations** to reach the same power as a fixed-horizon test —
          a structural tradeoff for the always-valid peeking guarantee.
          For small targeted lifts (< 5% relative), this gap is meaningful.
        * If stakeholders are better aligned with clear deadlines and mid- to long-term planning of experiments.
        """)

    with st.expander("How to use mSPRT", expanded=False):
        st.markdown("""
        #### How to use mSPRT
        1.  **Start New:** Generate a unique ID and define your success metrics (Alpha / significance, Beta / power).
            * *Note: These are locked once the test starts to ensure integrity.*
        2.  **Update Regularly:** Come back daily/weekly to input your **cumulative** data.
        3.  **Check the Graph:**
            * **Upper Limit:** Significant difference (Reject Null). The test is two-sided: check the result card for the direction, a significant win or a significant loss.
            * **Lower Limit:** Futility. The data favour no difference over one the size of your MDE; a smaller effect is not ruled out.
            * **In Between lines:** Inconclusive - keep testing.
        4.  **Read the always-valid p-value and interval** on each variant's card, not a
            z-test p-value of the counts so far: that one is wrong after repeated looks.

        > * **Important:** Data is stored for **42 days (6 weeks)** and then automatically deleted.
        > * **Save your Experiment ID!** It is the only key to retrieve your data.
        """)
