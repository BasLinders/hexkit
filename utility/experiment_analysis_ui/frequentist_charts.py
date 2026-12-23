"""The Frequentist result charts."""

import math
import string

import altair as alt
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm


def display_ci_chart(results, current_variant_idx, alphabet) -> alt.LayerChart | alt.FacetChart:
    indices = [0, current_variant_idx]
    names = [f"({alphabet[0]}) Control", f"({alphabet[current_variant_idx]}) Challenger"]

    data = pd.DataFrame({
        'Variant': names,
        'CR': [results['conversion_rates'][i] * 100 for i in indices],
        'Lower': [results['confidence_intervals'][i][0] * 100 for i in indices],
        'Upper': [results['confidence_intervals'][i][1] * 100 for i in indices]
    })

    points = alt.Chart(data).mark_point(
        filled=True, size=100, color='#009900'
    ).encode(
        x=alt.X('CR:Q', scale=alt.Scale(zero=False), title='Conversion Rate (%)'),
        y=alt.Y('Variant:N', title=None),
        tooltip=['Variant', alt.Tooltip('CR:Q', format='.2f')]
    )

    error_bars = alt.Chart(data).mark_errorbar(thickness=3, color='#b7e1cd').encode(
        x='Lower:Q',
        x2='Upper:Q',
        y='Variant:N'
    )

    chart = (error_bars + points).properties(width='container', height=150)
    return chart


# Shared size of the two side-by-side Frequentist result charts.
RESULT_CHART_SIZE = (9, 6)


def plot_conversion_distributions(results, reduction_factor=1.0):
    if not results:
        st.warning("Cannot generate visualization because calculation results are missing.")
        return

    conversion_rates = results['conversion_rates']
    se_list = results['standard_errors']
    num_variants = results['num_variants']
    significant_results = results['is_significant']
    sidak_alpha = results['sidak_alpha']

    st.write("")
    st.write("### Conversion Rate Distributions")

    # A variant at 0% or 100% conversion has SE = 0: no density to draw, only a
    # point. Plotting it with a clamped tiny SE creates a ~1e8 spike that hides
    # the other curves, and with every variant at SE = 0 the near-zero-width
    # axis pushes the labels so far out that the figure can't be rendered.
    has_variance = [se > 0 for se in se_list]
    if not any(has_variance):
        st.info(
            "No distribution to plot: no variant's conversion rate has any variance "
            "(for example, 0% or 100% conversion in every variant)."
        )
        return

    fig, ax = plt.subplots(figsize=RESULT_CHART_SIZE)

    all_means = np.array(conversion_rates)
    all_ses = np.array(se_list)
    plot_min = min(np.min(all_means), np.min((all_means - 4 * all_ses)[has_variance]))
    plot_max = max(np.max(all_means), np.max((all_means + 4 * all_ses)[has_variance]))
    x_min = max(0, plot_min)
    x_max = min(1, plot_max)
    # Keep the axis at least 0.1 percentage point wide so labels stay inside it.
    min_width = 0.001
    if x_max - x_min < min_width:
        centre = (x_min + x_max) / 2
        x_min = max(0.0, centre - min_width / 2)
        x_max = min(1.0, x_min + min_width)
        x_min = max(0.0, x_max - min_width)
    x_range = np.linspace(x_min, x_max, 1000)

    colors = ['#808080', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    shade_colors = {'better': '#90EE90', 'worse': '#F08080'}
    base_alpha = 0.9
    shade_alpha = 0.3

    pdfs = []
    for i in range(num_variants):
        variant_label = f'Variant {string.ascii_uppercase[i]}' if i > 0 else 'Control (A)'
        line_color = colors[i % len(colors)]

        if has_variance[i]:
            pdf = norm.pdf(x_range, conversion_rates[i], se_list[i])
            ax.plot(x_range * 100, pdf, label=variant_label, color=line_color, alpha=base_alpha, linewidth=1.5)
            ax.axvline(conversion_rates[i] * 100, color=line_color, linestyle='--', alpha=base_alpha * 0.8)
        else:
            pdf = None
            ax.axvline(conversion_rates[i] * 100, color=line_color, linestyle='--', linewidth=2,
                       alpha=base_alpha, label=f'{variant_label} (no variance)')
        pdfs.append(pdf)

        text_left_margin = 0.005
        ax.text(conversion_rates[i] * 100 + text_left_margin,
                ax.get_ylim()[1] * 0.03,
                f' {string.ascii_uppercase[i]}: {conversion_rates[i]*100:.2f}%',
                color=line_color, ha='left', rotation=90, va='bottom', fontsize=9)

    control_cr = conversion_rates[0]
    control_se = max(se_list[0], 1e-9)

    for i in range(1, num_variants):
        # No density to shade for a variant without variance.
        if significant_results[i - 1] and pdfs[i] is not None:
            variant_cr = conversion_rates[i]
            variant_se = max(se_list[i], 1e-9)
            pdf_variant = pdfs[i]
            is_better = variant_cr > control_cr
            shade_color = shade_colors['better'] if is_better else shade_colors['worse']
            variant_label_char = string.ascii_uppercase[i]
            control_label_char = string.ascii_uppercase[0]

            mean_diff = variant_cr - control_cr
            se_diff = math.sqrt(variant_se ** 2 + control_se ** 2)
            prob_variant_better = 0.5
            if se_diff > 1e-9:
                z_score = mean_diff / se_diff
                prob_variant_better = norm.cdf(z_score)
            prob_control_better = 1 - prob_variant_better

            if is_better:
                lower_bound = norm.ppf(sidak_alpha, loc=variant_cr, scale=variant_se)
                fill_condition = (x_range >= lower_bound)
                bound_line_value = lower_bound * 100
            else:
                upper_bound = norm.ppf(1 - sidak_alpha, loc=variant_cr, scale=variant_se)
                fill_condition = (x_range <= upper_bound)
                bound_line_value = upper_bound * 100

            if prob_variant_better > prob_control_better:
                label_text = f'{variant_label_char} vs {control_label_char} (Significant)'
            elif prob_control_better > prob_variant_better:
                label_text = f'{control_label_char} vs {variant_label_char} (Significant)'
            else:
                label_text = ''

            ax.fill_between(x_range * 100, pdf_variant, 0, where=fill_condition.tolist(),
                            color=shade_color, alpha=shade_alpha, label=label_text)

            prob_text_display = f"P({variant_label_char}>{control_label_char}): {prob_variant_better*100:.1f}%"
            ax.axvline(float(bound_line_value), color='grey', linestyle=':', linewidth=1, alpha=0.7)

            mid_point_cr = (control_cr + variant_cr) / 2.0
            current_ylim = ax.get_ylim()
            y_pos_text = current_ylim[1] * 0.85
            ax.text(mid_point_cr * 100, y_pos_text, prob_text_display,
                    color='black', ha='center', va='center', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7, ec='none'))
            ax.set_ylim(current_ylim)

    ax.set_xlabel('Conversion rate (%)')
    ax.set_ylabel('Probability density')

    if reduction_factor < 1.0:
        pct = (1 - reduction_factor) * 100
        adjustment_note = f" | SE reduced {pct:.1f}% (φ = {reduction_factor:.2f})"
    elif reduction_factor > 1.0:
        pct = (reduction_factor - 1) * 100
        adjustment_note = f" | SE inflated {pct:.1f}% (φ = {reduction_factor:.2f})"
    else:
        adjustment_note = ""

    ax.set_title(f'Comparison of Estimated Conversion Rate Distributions{adjustment_note}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.set_ylim(bottom=0)
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_uplift_vs_control(results):
    """
    Observed difference vs control per challenger, with the difference CI from
    run_synthesis (same tail, Šidák level and φ as the test itself). The open
    side of a one-sided interval is drawn as an arrow.
    """
    if not results:
        return

    rates = results['conversion_rates']
    diffs = [(rate - rates[0]) * 100 for rate in rates[1:]]
    intervals = [(low * 100, high * 100) for low, high in results['confidence_intervals_diff']]

    st.write("")
    st.write("### Uplift vs Control")

    finite = [0.0, *diffs, *(b for ci in intervals for b in ci if math.isfinite(b))]
    # Keep the axis at least 0.1 percentage point wide, as in the density chart.
    pad = max(max(finite) - min(finite), 0.1) * 0.25
    x_min, x_max = min(finite) - pad, max(finite) + pad

    fig, ax = plt.subplots(figsize=RESULT_CHART_SIZE)
    ax.set_xlim(x_min, x_max)
    ax.axvline(0, color='black', linestyle='--', linewidth=1.2, alpha=0.7)

    styles = {
        'better': ('#2ca02c', 'Significantly better'),
        'worse': ('#d62728', 'Significantly worse'),
        'none': ('#808080', 'Not significant'),
    }
    used = []
    has_open_side = False
    for row, (diff, (low, high)) in enumerate(zip(diffs, intervals)):
        if results['is_significant'][row]:
            outcome = 'better' if diff > 0 else 'worse'
        else:
            outcome = 'none'
        if outcome not in used:
            used.append(outcome)
        color = styles[outcome][0]

        for bound, edge in ((low, x_min), (high, x_max)):
            if math.isfinite(bound):
                ax.plot([diff, bound], [row, row], color=color, linewidth=3, solid_capstyle='butt')
                ax.plot(bound, row, marker='|', color=color, markersize=16, markeredgewidth=3)
            else:
                has_open_side = True
                ax.annotate(
                    '', xy=(edge, row), xytext=(diff, row),
                    arrowprops=dict(arrowstyle='-|>', color=color, linewidth=3,
                                    mutation_scale=22, shrinkA=0, shrinkB=0),
                )
        ax.plot(diff, row, marker='o', color=color, markersize=11, zorder=3)
        ax.annotate(f'{diff:+.2f} pp', xy=(diff, row), xytext=(0, 14), textcoords='offset points',
                    ha='center', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8, ec='none'))

    alphabet = string.ascii_uppercase
    ax.set_yticks(range(len(diffs)), [f'{alphabet[i + 1]} vs {alphabet[0]}' for i in range(len(diffs))])
    ax.set_ylim(len(diffs) - 0.4, -0.9)  # first challenger on top
    ax.set_xlabel('Difference in conversion rate (percentage points)')
    level = (1 - results['sidak_alpha']) * 100
    ax.set_title(f'Observed Difference with {level:.4g}% Confidence Interval')
    ax.grid(True, axis='x', linestyle='--', linewidth=0.5, alpha=0.3)
    ax.legend(
        handles=[mpatches.Patch(color=styles[o][0], label=styles[o][1]) for o in used],
        loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False,
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if has_open_side:
        st.caption("An arrow means the interval has no limit on that side, because the test is one-sided.")
