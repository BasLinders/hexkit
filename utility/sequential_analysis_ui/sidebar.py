"""The sidebar: test format, experiment ID and the locked test parameters."""

import uuid

import numpy as np
import streamlit as st

from .constants import REVENUE_SETTINGS_KEYS, TEST_TYPE_MULTI_SAMPLE, TEST_TYPE_ONE_SAMPLE
from .storage import get_experiment_params, save_experiment_params


def is_valid_uuid(val):
    """Validates if a string is a properly formatted UUID."""
    try:
        uuid.UUID(str(val))
        return True
    except ValueError:
        return False


def setup_sidebar(defaults, is_locked):
    with st.sidebar:
        st.header("1. Experiment Setup")
        test_type, num_variants, p0_label, p0_help = _render_test_format(defaults, is_locked)
        _render_experiment_id()

        st.divider()

        # --- PARAMETER INPUTS ---
        st.subheader("2. Test Parameters")

        if is_locked:
            st.info("Parameters are locked for this ID.")

        _render_parameter_form(defaults, is_locked, test_type, num_variants, p0_label, p0_help)

    return st.session_state.get("fetched_params", {})


def _render_test_format(defaults, is_locked):
    """One-sample or multi-sample: (test type, variants, p0 label, p0 help)."""
    # 1. Test Type Selection
    options = [TEST_TYPE_ONE_SAMPLE, TEST_TYPE_MULTI_SAMPLE]
    saved_type = defaults.get("test_type", options[0])
    default_index = options.index(saved_type) if saved_type in options else 0

    test_type = st.radio(
        "Test format", options, index=default_index, disabled=is_locked
    )

    if test_type == TEST_TYPE_MULTI_SAMPLE:
        num_variants_val = int(defaults.get("num_variants", 1))
        num_variants = st.number_input(
            "Number of Variants (excluding Control)",
            min_value=1,
            max_value=10,
            value=num_variants_val,
            step=1,
            disabled=is_locked,
        )
        p0_label = "Estimated baseline CR (p0)"
        p0_help = "Used only for sample size estimates. Control CR will be measured live."
    else:
        num_variants = 1
        p0_label = "Baseline CR (p0)"
        p0_help = "The fixed historical conversion rate (CR) you want to beat."

    return test_type, num_variants, p0_label, p0_help


def _render_experiment_id():
    """Generate a new experiment ID, or load an existing one with its locked parameters."""
    # 2. Mode Selection
    mode = st.radio(
        "Mode",
        ["Load Existing", "Start New"],
        label_visibility="collapsed",
    )

    # 3. ID Management
    if mode == "Start New":
        if st.button("Generate New ID"):
            st.session_state["exp_id"] = str(uuid.uuid4())
            st.session_state["params_locked"] = False
            st.session_state["fetched_params"] = {}
            for key in REVENUE_SETTINGS_KEYS:
                st.session_state.pop(key, None)
            st.rerun()

        if st.session_state.get("exp_id"):
            st.success("Save this ID to load your test later:")
            st.code(st.session_state["exp_id"])
    else:
        input_id = st.text_input("Paste Experiment UUID")
        if st.button("Load"):
            if is_valid_uuid(input_id):
                st.session_state["exp_id"] = input_id
                params = get_experiment_params(input_id)
                if params:
                    st.session_state["fetched_params"] = params
                    st.session_state["params_locked"] = True
                    for key in REVENUE_SETTINGS_KEYS:
                        st.session_state.pop(key, None)
                    st.toast("Parameters loaded and locked!", icon="🔒")
                else:
                    st.error("Experiment ID not found or no parameters set.")
                st.rerun()
            else:
                st.error("Invalid UUID format.")


def _render_parameter_form(defaults, is_locked, test_type, num_variants, p0_label, p0_help):
    """p0, MDE, safety cap, alpha and beta; saves and locks them on submit."""
    p0_param = float(defaults.get("p0", 0.10))

    with st.form("setup_form"):
        alpha_val = float(defaults.get("alpha", 0.05))
        beta_val = float(defaults.get("beta", 0.20))
        max_visitors_val = int(defaults.get("max_visitors", 10000))

        if test_type == TEST_TYPE_ONE_SAMPLE:
            p0_param = st.number_input(
                p0_label,
                value=p0_param,
                format="%.4f",
                disabled=is_locked,
                help=p0_help,
            )
        else:
            st.caption(
                f"**{p0_label}:** Not required for strict calculations in Multi-sample mode."
            )
            p0_param = 0.01

        # Derive display MDE from stored tau (sqrt), or use a sensible default.
        # Default tau 0.0004 = MDE 0.02 (a 2% absolute lift), a reasonable CRO starting point.
        saved_tau = float(defaults.get("tau") or 0.0004)
        default_mde = float(np.sqrt(saved_tau))

        mde_input = st.number_input(
            "Minimum Detectable Effect — MDE (absolute)",
            value=default_mde,
            min_value=0.0001,
            format="%.4f",
            disabled=is_locked,
            help=(
                "The smallest absolute lift in conversion rate you want to reliably detect. "
                "Example: to detect a move from 10% → 12% CR, enter 0.02. "
                "τ is derived as MDE² and is the single biggest lever on statistical power — "
                "a miscalibrated MDE quietly increases the sample size you need."
            ),
        )

        # Tau is always derived from MDE; never set manually.
        tau_param = mde_input ** 2
        st.caption(
            f"Derived τ = {tau_param:.6f} — stored and used in all calculations."
        )

        max_visitors = st.number_input(
            "Max Visitors (Safety Cap)",
            value=max_visitors_val,
            step=100,
            disabled=is_locked,
        )

        c1, c2 = st.columns(2)
        alpha = c1.number_input(
            "Alpha",
            value=alpha_val,
            step=0.01,
            disabled=is_locked,
            help="The risk of a False Positive.",
        )
        beta = c2.number_input(
            "Beta",
            value=beta_val,
            step=0.01,
            disabled=is_locked,
            help="The risk of a False Negative.",
        )

        if not is_locked:
            submitted = st.form_submit_button("Start & Lock Experiment")
            if submitted:
                if not st.session_state.get("exp_id"):
                    st.error("Generate an ID first!")
                elif tau_param <= 0:
                    st.error("MDE must be greater than 0.")
                else:
                    saved = save_experiment_params(
                        st.session_state["exp_id"],
                        p0_param,
                        tau_param,
                        alpha,
                        beta,
                        max_visitors,
                        test_type,
                        num_variants,
                    )
                    if saved:
                        st.session_state["params_locked"] = True
                        st.session_state["fetched_params"] = {
                            "p0": p0_param,
                            "tau": tau_param,
                            "alpha": alpha,
                            "beta": beta,
                            "max_visitors": max_visitors,
                            "test_type": test_type,
                            "num_variants": num_variants,
                        }
                        st.rerun()
        else:
            st.form_submit_button("Parameters Locked", disabled=True)
