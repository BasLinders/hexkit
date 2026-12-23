"""Bayesian analysis: the FOE run and its results."""

import string
from dataclasses import dataclass
from typing import List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps

from foe.bayesian import BayesianEngine, LiftPrior, mc_margin
from foe.core.models import BusinessCaseInput, ExperimentInput

from .inputs import get_bayesian_inputs, validate_inputs

# All Bayesian math (posteriors, lift-prior weighting, P(best), uplift
# distributions, monetary projection) lives in FOE's BayesianEngine. This
# page only builds the inputs and renders the outputs.

BAYES_SEED = 42
# Monte Carlo margin (95%, in percentage points) of a probability to be best
# above which the page warns. With equal weights and 100,000 simulations the
# margin is at most about 0.3 pp; past 1 pp the lift prior and the data
# disagree enough that the error shows in the output.
MC_MARGIN_WARN_PP = 1.0
# Below this share of effectively-used simulations the weights have collapsed
# onto a handful of draws. The standard error is then unreliable too: if those
# few draws agree it reads 0, so the page warns regardless of the margin.
MIN_ESS_FRACTION = 0.01


@dataclass(frozen=True)
class BayesianOutput:
    probabilities_to_be_best: List[float]  # index 0 = control
    # Monte Carlo SE of each challenger's prob_being_best (index 0 = variant B).
    prob_being_best_mc_se: List[float]
    uplift_distributions: List[np.ndarray]  # one per challenger
    effective_sample_size: float
    n_samples: int
    business_case: Optional[pd.DataFrame]


def run_bayesian_analysis(
    visitor_counts,
    conversion_counts,
    aovs,
    aov_cv: float,
    runtime_days: int,
    lift_prior: Optional[LiftPrior],
) -> BayesianOutput:
    """
    Runs the full Bayesian flow through FOE. lift_prior=None means FOE's
    default prior, DEFAULT_LIFT_PRIOR: N(0, 1) on the log lift, the same as
    get_lift_prior(0, "wide"). There is no way to run without a lift prior.
    """
    num_variants = len(visitor_counts)
    labels = list(string.ascii_uppercase[:num_variants])
    data = ExperimentInput(
        visitors=list(visitor_counts),
        conversions=list(conversion_counts),
        labels=labels,
    )
    engine = BayesianEngine(seed=BAYES_SEED)

    results = engine.run_probability_analysis(data, lift_prior=lift_prior)
    challenger_best = [r.prob_being_best for r in results]
    probabilities_to_be_best = [max(0.0, 1.0 - sum(challenger_best))] + challenger_best

    uplift_distributions = engine.simulate_uplift_distributions(data, lift_prior=lift_prior)

    business_case = None
    if runtime_days > 0 and all((a or 0) > 0 for a in aovs):
        monetary = engine.run_monetary_projection(
            visitors=list(visitor_counts),
            conversions=list(conversion_counts),
            biz_case=BusinessCaseInput(
                aovs={label: float(aovs[i]) for i, label in enumerate(labels)},
                runtime_days=runtime_days,
                projection_period=183,
            ),
            variant_labels=labels,
            lift_prior=lift_prior,
            aov_cv=aov_cv,
        )
        business_case = pd.DataFrame([
            {
                "Variant": r["variant_label"],
                "Chance to Beat Control": round(r["prob_beat_control"] * 100, 2),
                "Chance of Higher Revenue": round(r["prob_revenue_better"] * 100, 2),
                # Same 100k-draw estimate as the chart and results summary, so the
                # page shows one number (the projection's own draws differ by ~0.01).
                "Chance to be Best Overall": round(probabilities_to_be_best[r["variant_index"]] * 100, 2),
                "Expected Monetary Uplift": r["expected_uplift"],
                # FOE reports risk as a non-negative magnitude; this page shows it as a loss.
                "Expected Monetary Risk": -r["expected_risk"],
                "Expected Total Contribution": r["expected_total_contribution"],
            }
            for r in monetary
        ])

    # FOE types these as Optional, but run_probability_analysis always sets them.
    ess, n_samples = results[0].effective_sample_size, results[0].n_samples
    mc_se = [r.prob_being_best_mc_se for r in results]
    if ess is None or n_samples is None or any(se is None for se in mc_se):
        raise ValueError("FOE returned no simulation precision for the Bayesian analysis.")

    return BayesianOutput(
        probabilities_to_be_best=probabilities_to_be_best,
        prob_being_best_mc_se=mc_se,
        uplift_distributions=uplift_distributions,
        effective_sample_size=ess,
        n_samples=n_samples,
        business_case=business_case,
    )


def display_monte_carlo_precision(output: BayesianOutput):
    """
    Warns when the Monte Carlo error of a probability to be best is large
    enough to matter, using FOE's per-result standard error (prob_being_best_mc_se).

    The margin is that of the challenger with the least precise probability.
    With two variants the control's probability (1 - p) has the same margin;
    with more, FOE reports no standard error for the control's.
    """
    ess, n = output.effective_sample_size, output.n_samples
    margins = [mc_margin(se=se) * 100 for se in output.prob_being_best_mc_se]
    worst = int(np.argmax(margins))
    margin = margins[worst]
    if ess < MIN_ESS_FRACTION * n:
        st.warning(
            f"The lift prior and the data disagree strongly: only about {ess:,.0f} of "
            f"{n:,} simulations carry meaningful weight, too few to estimate the "
            f"probabilities or their precision reliably. Collect more data, or choose a "
            f"wider prior."
        )
    elif margin >= MC_MARGIN_WARN_PP:
        label = string.ascii_uppercase[worst + 1]
        st.warning(
            f"The lift prior and the data disagree: Variant {label}'s chance to be best "
            f"is only accurate to roughly ±{margin:.1f} percentage points (simulation "
            f"error). Treat results within that distance of your winner threshold as "
            f"undecided. Collect more data, or choose a wider prior."
        )


def plot_uplift_histograms(uplift_distributions, observed_uplifts):
    num_challengers = len(uplift_distributions)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    fig, axes = plt.subplots(
        nrows=num_challengers,
        ncols=1,
        figsize=(14, 8 * num_challengers),
        squeeze=False
    )
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        diffs_percentage = uplift_distributions[i] * 100
        observed_uplift = float(observed_uplifts[i] * 100)

        challenger_label = alphabet[i + 1]
        control_label = alphabet[0]

        def calculate_optimal_bins(data):
            n = len(data)
            iqr = np.percentile(data, 75) - np.percentile(data, 25)
            if iqr == 0:
                return int(1 + np.log2(n))
            bin_width_fd = 2 * iqr * (n ** (-1 / 3))
            if bin_width_fd == 0:
                return int(1 + np.log2(n))
            return min(int(np.ceil((np.max(data) - np.min(data)) / bin_width_fd)), 200)

        num_bins = calculate_optimal_bins(diffs_percentage)
        _, _, patches = ax.hist(diffs_percentage, bins=num_bins, edgecolor='black', alpha=0.6)

        for patch in patches:
            if patch.get_x() < 0:
                patch.set_facecolor('lightcoral')
            else:
                patch.set_facecolor('lightgreen')

        mean_diff = np.mean(diffs_percentage)
        std_diff = np.std(diffs_percentage)
        range_min, range_max = mean_diff - 3.5 * std_diff, mean_diff + 3.5 * std_diff
        ax.set_xlim(range_min, range_max)

        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.2f}%'))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        line_label = f'Observed Uplift ({challenger_label} vs {control_label}): {observed_uplift:.2f}%'
        line_observed_uplift = ax.axvline(x=observed_uplift, color='red', linestyle='--', linewidth=2, label=line_label)

        patch_a = mpatches.Patch(color='lightcoral', label=f'{control_label} is better')
        patch_b = mpatches.Patch(color='lightgreen', label=f'{challenger_label} is better')

        ax.set_title(f'Distribution of Simulated Uplift: Variant {challenger_label} vs. Variant {control_label}')
        ax.set_xlabel('Percentage Uplift in Conversion Rate (%)')
        ax.set_ylabel('Frequency')
        ax.legend(handles=[line_observed_uplift, patch_a, patch_b])
        ax.grid(True, linestyle='--', alpha=0.6)

    fig.tight_layout(pad=3.0, rect=(0, 0, 1, 1))
    st.pyplot(fig)
    plt.close(fig)


def plot_winner_probabilities_chart(probabilities_to_be_best):
    num_variants = len(probabilities_to_be_best)
    alphabet = string.ascii_uppercase
    variant_labels = [f"Variant {alphabet[i]}" for i in range(num_variants)]
    cmap = colormaps['viridis']
    colors = cmap(np.linspace(0, 1, num_variants))

    fig_height = 2 + num_variants * 0.8
    fig, ax = plt.subplots(figsize=(10, fig_height))

    ax.barh(variant_labels, probabilities_to_be_best, color=colors, edgecolor='black', alpha=0.8)
    ax.set_xlabel('Chance for Variants to be the Best')
    ax.set_title('Chance per Variant to generate the most Conversions')
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    def get_contrast_color(rgb):
        r, g, b = rgb[:3]
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return 'black' if luminance > 0.5 else 'white'

    for index, (value, color) in enumerate(zip(probabilities_to_be_best, colors)):
        text_color = get_contrast_color(color)
        if value > 0.9:
            ax.text(value - 0.02, index, f"{value:.2%}", ha='right', va='center',
                    color=text_color, fontweight='bold', fontsize=12)
        else:
            ax.text(value + 0.01, index, f"{value:.2%}",
                    ha='left', va='center', color='black', fontsize=11)

    st.pyplot(fig)
    plt.close(fig)


def display_results_per_variant(
    probabilities_to_be_best,
    observed_uplifts,
    probability_winner,
    aovs,
    runtime_days,
    df=None
):
    num_variants = len(probabilities_to_be_best)

    st.write("### Results Summary")
    st.write("")

    for i in range(1, num_variants):
        _render_variant_verdict(i, probabilities_to_be_best, observed_uplifts, probability_winner, df)

        if num_variants > 2:
            st.write("---")

    _render_business_risk_assessment(aovs, runtime_days, df)


def _render_variant_verdict(i, probabilities_to_be_best, observed_uplifts, probability_winner, df) -> None:
    """Winner / loss averted / inconclusive for challenger i, plus a note when
    its conversion rate and revenue point in opposite directions."""
    alphabet = string.ascii_uppercase
    challenger_index = i
    control_index = 0

    challenger_label = alphabet[challenger_index]
    probability_challenger_better = probabilities_to_be_best[challenger_index]
    probability_control_better = probabilities_to_be_best[control_index]
    observed_uplift_challenger = observed_uplifts[i - 1] * 100

    if round(probability_challenger_better * 100, 2) >= probability_winner:
        bayesian_result = "a <span style='color: green; font-weight: bold;'>winner</span>"
    elif round(probability_control_better * 100, 2) >= probability_winner:
        bayesian_result = "a <span style='color: red; font-weight: bold;'>loss averted</span>"
    else:
        bayesian_result = "<span style='color: black; font-weight: bold;'>inconclusive</span>. There is no real effect to be found, or you need to collect more data"

    st.write(f"#### Variant {challenger_label} vs Control (A)")
    st.markdown(
        f"Variant {challenger_label} has a {round(probability_challenger_better * 100, 2)}% chance to win with a relative change of {round(observed_uplift_challenger, 2)}%. "
        f"Because your winning threshold was set to {int(probability_winner)}%, this experiment is {bayesian_result}.",
        unsafe_allow_html=True
    )

    # Conversion rate and revenue can point in opposite directions when the AOVs differ.
    if df is not None and "Chance of Higher Revenue" in df.columns:
        row = df.loc[df["Variant"] == challenger_label]
        if not row.empty:
            p_rate = float(row["Chance to Beat Control"].iloc[0])
            p_revenue = float(row["Chance of Higher Revenue"].iloc[0])
            if (p_rate - 50) * (p_revenue - 50) < 0:
                if p_rate > 50:
                    st.info(
                        f"Variant {challenger_label} likely converts better than control "
                        f"({p_rate:.1f}% chance), but is likely to earn **less** "
                        f"({p_revenue:.1f}% chance of higher revenue) because of its AOV. "
                        f"Check the Business Risk Assessment before shipping it."
                    )
                else:
                    st.info(
                        f"Variant {challenger_label} likely converts worse than control "
                        f"({p_rate:.1f}% chance to beat it), but is likely to earn **more** "
                        f"({p_revenue:.1f}% chance of higher revenue) because of its AOV. "
                        f"Check the Business Risk Assessment before discarding it."
                    )


def _render_business_risk_assessment(aovs, runtime_days, df) -> None:
    if all(aov > 0 for aov in aovs) and runtime_days > 0:
        if df is not None:
            st.write("#### Business Risk Assessment")
            st.write("""
                The table below shows the potential contribution to revenue over 6 months, with
                each variant valued at its own AOV. The AOVs you entered are averages over a
                limited number of orders, so they are treated as uncertain too: the fewer
                conversions a variant has, the more its average AOV can vary.
                On smaller datasets of < 1000 conversions, interpret with care.
            """)
            with st.expander("How is the business case calculated?"):
                st.markdown(r"""
                    The business risk assessment translates the Bayesian simulation into a 6-month monetary projection.
                    It runs 50,000 simulations and applies the following logic:

                    **Conversion rate sampling**
                    In each simulation, every variant's conversion rate is drawn from its posterior Beta distribution,
                    updated with the observed visitors and conversions.

                    **AOV sampling**
                    The AOV you enter is an average over the variant's orders, so it is uncertain. In each simulation,
                    every variant's average AOV is drawn from a log-normal distribution whose expected value equals your
                    input exactly, with standard deviation
                    $$\text{SD} = \frac{\text{AOV} \times \text{CV}}{\sqrt{\text{Conversions}}}$$
                    where CV is the AOV Variability slider (how much individual order values vary: std / mean). A variant
                    with many conversions has a precisely known average AOV; one with few conversions does not.

                    **Revenue difference**
                    Each simulation compares revenue at the same traffic for every variant, so an uneven traffic split
                    cannot decide the result, and values each variant at its own AOV:
                    $$\text{Daily Revenue Difference} = (CR_{challenger} \times AOV_{challenger} - CR_{control} \times AOV_{control}) \times \frac{\text{Average visitors per variant}}{\text{Runtime (days)}}$$
                    A variant with the same conversion rate but a higher AOV therefore shows a gain, and one with a
                    lower AOV shows a loss.

                    **Lift prior**
                    Importance weights are computed for each simulation based on how plausible its simulated lifts
                    (every challenger vs control) are under the lift prior: the default wide prior, or your custom
                    one. These weights adjust all monetary figures without discarding any simulations. Under the
                    default prior the weights are nearly equal.

                    **Uplift and risk**
                    The daily revenue difference is split into its positive and negative parts across all simulations:

                    | | Formula |
                    |---|---|
                    | Expected Monetary Uplift | 183 days × average of the revenue difference over all simulations, counting losses as 0 |
                    | Expected Monetary Risk | 183 days × average of the revenue difference over all simulations, counting gains as 0 |
                    | Expected Total Contribution | Monetary Uplift + Monetary Risk |
                    | Chance of Higher Revenue | Share of simulations in which the challenger earns more than the control |
                    | Chance to Beat Control | Share of simulations in which the challenger's conversion rate is higher (AOV not included) |

                    **Interpretation**
                    - Chance to Beat Control is about conversion rate only; Chance of Higher Revenue also includes AOV.
                    When they point in different directions, the variant converts differently from how it earns, and a
                    note appears in the Results Summary.
                    - A positive Total Contribution means the expected gain outweighs the expected loss over 6 months.
                    - Monetary Risk is always negative or zero. It represents the downside if the variant underperforms.
                    - The AOV Variability slider doesn't change the Total Contribution, but a higher value widens the range
                    of outcomes, so Uplift and Risk both grow.
                    - On datasets with fewer than 1,000 conversions, the simulation may surface more extreme values.
                    Treat projections on small samples as directional, not precise.

                    _This table is a measurement of potential impact only; not a guarantee of future revenue._
                """)
            st.dataframe(df)
    else:
        st.write("")
        st.warning("Business case data is missing or incomplete. Skipping monetary calculations.")


def render_bayesian_analysis():
    """The Bayesian flow: inputs, then results once Calculate is clicked."""
    st.header("Bayesian Analysis Inputs")

    (
        visitor_counts,
        conversion_counts,
        aovs,
        aov_cv,
        lift_prior,
        probability_winner,
        runtime_days
    ) = get_bayesian_inputs()

    st.write("")
    if not st.button("Calculate Bayesian Results", type="primary"):
        return
    if not validate_inputs(visitor_counts, conversion_counts, aovs):
        return

    st.write("---")
    try:
        cr_control = conversion_counts[0] / visitor_counts[0] if visitor_counts[0] > 0 else 0
        observed_uplifts = [
            ((conversion_counts[i] / visitor_counts[i]) - cr_control) / cr_control if cr_control > 0 and visitor_counts[i] > 0 else 0.0
            for i in range(1, len(visitor_counts))
        ]

        output = run_bayesian_analysis(
            visitor_counts, conversion_counts, aovs,
            aov_cv=aov_cv, runtime_days=runtime_days, lift_prior=lift_prior,
        )

        display_monte_carlo_precision(output)

        col1, col2 = st.columns(2)
        with col1:
            plot_winner_probabilities_chart(output.probabilities_to_be_best)
        with col2:
            plot_uplift_histograms(output.uplift_distributions, observed_uplifts)
        display_results_per_variant(
            output.probabilities_to_be_best, observed_uplifts,
            probability_winner, aovs, runtime_days, df=output.business_case
        )

    except Exception as e:
        st.error(f"An error occurred during calculation: {e}")
