"""Experiment configuration: parameter key, matching, and each experiment's variant strings."""

from __future__ import annotations

from typing import Literal, cast

import streamlit as st

from utility.bq_client import autodetect_variants
from utility.sql_builder import ExperimentConfig, VariantPair


def render_variant_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    key_prefix: str = "main",
    show_multi_experiment: bool = True,
) -> tuple[str, Literal["exact", "like"], str, list[ExperimentConfig]]:
    """
    Returns: (param_key, match_strategy, exp_prefix, experiments)
    exp_prefix is the ID of the first experiment (or empty for multi-experiment mode).
    """
    st.subheader("Experiment configuration")

    param_key = _render_param_key(key_prefix)

    match_strategy = _render_match_strategy(key_prefix)

    multi_exp = False
    if show_multi_experiment:
        multi_exp = st.toggle(
            "Multi-experiment mode (queue multiple experiments in one run)",
            key=f"{key_prefix}_multi_exp",
        )

    n_experiments = 1
    if multi_exp:
        n_experiments = st.number_input(
            "Number of experiments",
            min_value=1,
            max_value=20,
            value=st.session_state.get(f"{key_prefix}_n_experiments", 1),
            step=1,
            key=f"{key_prefix}_n_experiments",
        )

    experiments: list[ExperimentConfig] = []
    first_exp_id = ""

    for exp_idx in range(int(n_experiments)):
        exp_id, experiment = _render_experiment(
            exp_idx, n_experiments, project, dataset, start_date, end_date, param_key, key_prefix,
        )
        if exp_idx == 0:
            first_exp_id = exp_id
        experiments.append(experiment)

    return param_key, match_strategy, first_exp_id, experiments


def _render_experiment(exp_idx, n_experiments, project, dataset, start_date, end_date, param_key, key_prefix):
    """One experiment's ID and variant strings (auto-detected and labelled, or typed in).

    Returns (the experiment ID as entered, its ExperimentConfig).
    """
    exp_label = f"Experiment {exp_idx + 1}" if n_experiments > 1 else "Experiment"
    with st.expander(exp_label, expanded=True):

        # --- Experiment ID (always first, always required for auto-detect) ---
        exp_id = st.text_input(
            "Experiment ID",
            placeholder="e.g. 1004194641",
            help=(
                "The numerical experiment ID as assigned by your testing tool. "
                "Used to filter auto-detect results to only this experiment's variant strings — "
                "any variant string containing this ID will be returned, "
                "regardless of tool-specific prefixes like 'CONV-' or 'EXP-'."
            ),
            key=f"{key_prefix}_exp_{exp_idx}_id",
        )
        # Auto-detect button — gated on experiment ID being filled
        can_autodetect = bool(param_key) and bool(exp_id)
        if not can_autodetect:
            st.caption("ℹ️ Enter an experiment ID above to enable auto-detect.")

        autodetect_key = f"{key_prefix}_exp_{exp_idx}_detected"
        if st.button(
            "🔍 Auto-detect variant strings",
            disabled=not can_autodetect or not project or not dataset,
            key=f"{key_prefix}_exp_{exp_idx}_autodetect_btn",
        ):
            with st.spinner("Querying distinct variant strings…"):
                found = autodetect_variants(
                    project, dataset, start_date, end_date,
                    param_key, exp_id,
                )
            st.session_state[autodetect_key] = found

        detected = st.session_state.get(autodetect_key, [])
        if detected:
            variants = _assign_detected_labels(detected, exp_idx, exp_id, key_prefix)
        else:
            # Manual entry — shown when auto-detect hasn't been run or returned nothing
            variants = _manual_variants(exp_idx, key_prefix)

        return exp_id, ExperimentConfig(
            experiment_id=exp_id or f"exp_{exp_idx + 1}",
            prefix=exp_id,
            variants=variants,
        )


def _assign_detected_labels(detected, exp_idx, exp_id, key_prefix):
    """A label (A–H, or Skip) for each auto-detected variant string; returns the labelled variants."""
    st.caption(
        f"{len(detected)} variant string(s) detected. "
        "Assign a label to each one. Set unused variants to **Skip**."
    )
    _label_opts = ["A — Control", "B", "C", "D", "E", "F", "G", "H", "Skip"]

    variants = []
    seen_labels: set[str] = set()
    has_control = False

    for vi, variant_str in enumerate(detected):
        default_idx = min(vi, len(_label_opts) - 2)
        col_str, col_sel = st.columns([3, 1])
        with col_str:
            st.text(variant_str)
        with col_sel:
            # Scoped by exp_id + the variant string itself, not
            # just position (vi) -- _label_opts never changes, so
            # a position-scoped key has no "options changed under
            # a stale key" fallback to even warn on: switching to
            # a different experiment ID and re-detecting (e.g.
            # via "Back to data fetch") silently keeps whatever
            # label was assigned at that same position before,
            # attached to whatever string now happens to sit
            # there. If the two experiments' variant strings
            # don't happen to sort in the same relative order,
            # that silently swaps which string means Control (A)
            # vs Variation (B) -- confirmed via a live Streamlit
            # test, with labels_present still coming out exactly
            # {"A", "B"} either way, so the existing "no A
            # assigned" guard below never catches it. Scoping by
            # exp_id + variant_str instead means a genuinely new
            # experiment's detection always starts from fresh
            # defaults, while re-detecting the SAME experiment
            # (e.g. after widening the date range) still
            # correctly remembers prior manual assignments for
            # strings it already knows about.
            assigned = st.selectbox(
                "Label",
                options=_label_opts,
                index=default_idx,
                key=f"{key_prefix}_exp_{exp_idx}_{exp_id}_assign_{variant_str}",
                label_visibility="collapsed",
            )

        if assigned == "Skip":
            continue

        label = assigned[0]  # "A — Control" → "A", "B" → "B"
        if label == "A":
            has_control = True
        if label in seen_labels:
            st.warning(f"Label **{label}** is assigned more than once — each variant needs a unique label.")
        seen_labels.add(label)
        variants.append(VariantPair(label=label, string=variant_str))

    if not has_control and variants:
        st.warning("No variant is assigned as **A (Control)**. Assign at least one variant to A.")

    return variants


def _manual_variants(exp_idx, key_prefix):
    """Typed-in variant strings, labelled A, B, C, … in order."""
    n_variants = st.number_input(
        "Number of variants",
        min_value=2,
        max_value=26,
        value=st.session_state.get(f"{key_prefix}_exp_{exp_idx}_n_variants", 2),
        step=1,
        key=f"{key_prefix}_exp_{exp_idx}_n_variants",
    )
    label_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    variants = []
    for vi in range(int(n_variants)):
        v_str = st.text_input(
            f"Variant {label_chars[vi]} string",
            key=f"{key_prefix}_exp_{exp_idx}_variant_{vi}",
        )
        variants.append(VariantPair(label=label_chars[vi], string=v_str))
    return variants


def _render_param_key(key_prefix):
    """The event_params key that identifies the experiment variants."""
    PARAM_KEY_OPTIONS = {
        "exp_variant_string": "Standard GA4 experiment integration (Optimizely, Convert.com, VWO, Wingify, AB Tasty)",
        "vwo_exp_variant_string": "VWO — GTM data-layer push variant",
        "varify_abTestShort": "Varify.io",
        "Other (custom)": None,
    }
    
    param_key_choice = st.selectbox(
        "Choose the test parameter key",
        list(PARAM_KEY_OPTIONS.keys()),
        help="The event_params key used to identify experiment variants.",
        key=f"{key_prefix}_param_key_choice",
    )
    
    if param_key_choice == "Other (custom)":
        param_key = st.text_input(
            "Custom variant parameter key",
            value="exp_variant_string",
            help="Enter the event_params key manually if it isn't in the list above.",
            key=f"{key_prefix}_param_key_custom",
        )
    else:
        param_key = param_key_choice

    return param_key


def _render_match_strategy(key_prefix):
    """Exact or prefix (LIKE) matching of the variant strings."""
    match_strategy = cast(
        Literal["exact", "like"],
        st.radio(
            "Variant matching strategy",
            options=["exact", "like"],
            format_func=lambda x: "Exact match" if x == "exact" else "Prefix / LIKE match",
            horizontal=True,
            key=f"{key_prefix}_match_strategy",
            help=(
                "Exact match: variant strings must equal the entered value exactly. "
                "Prefix / LIKE match: matches any string starting with the experiment ID — "
                "recommended for Convert and most tag-based platforms."
            ),
        ),
    )
    return match_strategy
