"""Step 4 — Conclusion (optional AI conclusion and/or the user's own)."""

from typing import Optional

import streamlit as st

from utility import gemini_client
from utility.automation_engine import MONETARY_METHOD_NOTES, MONETARY_METHOD_GUIDANCE

from ._airtable import guess_custom_code_field, guess_hypothesis_field
from .lookup import lookup_experiment_record


# Friendly, non-raw headlines for gemini_client.generate_conclusion's
# "error_kind" — the raw exception text (often a large JSON blob, e.g. a 429
# quota error) goes in the "Technical details" expander instead, never
# directly into st.error(). None is the catch-all for an unrecognized/missing
# error_kind.
_GEMINI_ERROR_MESSAGES = {
    "not_configured": "No Gemini API key is configured.",
    "sdk_missing": "The Gemini SDK isn't installed in this environment.",
    "quota_exhausted": (
        "Gemini is out of quota on every model this tool tries — usually a "
        "free-tier limit on the API key's Google Cloud project. Try again "
        "later, or enable billing on that project."
    ),
    "server_busy": (
        "Gemini is experiencing high demand right now and didn't respond in "
        "time. Please try again in a few minutes."
    ),
    "empty_response": "Gemini returned an empty response. Please try again.",
    "client_error": (
        "Gemini rejected the request — check the Gemini API key in "
        "Streamlit secrets."
    ),
    "other": "Something went wrong while contacting Gemini. Please try again.",
    None: "Something went wrong while contacting Gemini. Please try again.",
}


def render_stage_ai():
    payload = st.session_state.get("auto_payload")
    results = st.session_state.get("auto_results") or {}
    if payload is None:
        st.session_state["auto_stage"] = 3
        st.rerun()
        return

    st.subheader("Step 4 — Conclusion")
    st.caption(
        "Optionally have Gemini write a short interpretation of the results, and/or "
        "write your own conclusion below — both can be sent to Airtable in Step 5. "
        "Entirely optional — skip straight to sending if you don't want either."
    )

    st.markdown("**Where's this experiment tracked in Airtable?**")
    st.caption(
        "Used to check the Hypothesis field before generating a conclusion, and to "
        "pull in Custom Code as extra context — independent of where you actually "
        "send results in Step 5."
    )
    table_fields, record_fields, lookup_message = lookup_experiment_record()

    hypothesis_field = guess_hypothesis_field(table_fields) if table_fields else None
    hypothesis_ok = bool(
        record_fields is not None and hypothesis_field
        and str(record_fields.get(hypothesis_field, "")).strip()
    )

    custom_code_field = guess_custom_code_field(table_fields) if table_fields else None
    custom_code = (
        str(record_fields.get(custom_code_field, "")).strip()
        if record_fields is not None and custom_code_field else ""
    )

    ai_input = _build_ai_input(payload, results, custom_code)
    with st.expander("Data that would be sent to Gemini", expanded=False):
        st.json(ai_input)

    if not gemini_client.is_configured():
        st.info(
            "No Gemini API key configured — set `GEMINI_API_KEY` in Streamlit secrets "
            "to enable this step. You can still continue without an AI conclusion."
        )
    else:
        if not hypothesis_ok:
            # Only append the "document it first" nudge once a record is
            # actually in hand — before that, lookup_message is itself the
            # instruction (pick a match, or search above), and pairing it
            # with "document the Hypothesis first" reads as contradictory.
            note = (
                " Document the Hypothesis in Airtable first — an AI conclusion "
                "can't be generated without it." if record_fields is not None else ""
            )
            st.warning(f"{lookup_message}{note}")
        _render_gemini_generation(ai_input, hypothesis_ok)

    payload = dict(payload)
    ai_conclusion = _render_ai_conclusion(payload)
    conclusion = _render_own_conclusion(payload, ai_conclusion)
    st.session_state["auto_payload"] = payload

    st.divider()
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back to results"):
            st.session_state["auto_stage"] = 3
            st.rerun()
    with col_next:
        label = "Continue to send →" if (ai_conclusion or conclusion) else "Skip — continue to send →"
        if st.button(label, type="primary"):
            st.session_state["auto_stage"] = 5
            st.rerun()


def _build_ai_input(payload: dict, results: dict, custom_code: str) -> dict:
    """What Gemini gets to write its conclusion from."""
    ai_input = {
        "payload": payload,
        # Each method's own written-output methods: "conclusion" is the
        # statistical read (significance only); "monetary_conclusion" (where
        # available) is the money-framed narrative — handles one-sided CI
        # wording, non-significant hedging, and Bayesian's risk/reward
        # framing correctly, which payload's bare numeric fields don't.
        "conclusions": {
            method: {
                key: result[key]
                for key in ("conclusion", "monetary_conclusion")
                if result.get(key)
            }
            for method, result in results.items()
            if result.get("conclusion") or result.get("monetary_conclusion")
        },
    }
    # Planned power, prior and the resulting false-positive / false-negative
    # risk per method -- also gives Gemini the power for its KPI headlines.
    decision_risk = {
        method: results[method]["decision_risk"]
        for method in ("frequentist", "continuous")
        if results.get(method) and results[method].get("decision_risk")
    }
    if decision_risk:
        ai_input["decision_risk"] = decision_risk
    active_monetary_methods = [
        m for m in ("frequentist", "bayesian", "continuous") if results.get(m)
    ]
    if active_monetary_methods:
        # Lets Gemini reason about which method's "effect on revenue" is most
        # defensible for this specific experiment (sample size, whether the
        # KPI is a rate or revenue itself, significance status) rather than
        # treating the three as interchangeable — same notes shown to the
        # human in Step 3.
        ai_input["monetary_method_notes"] = {
            m: MONETARY_METHOD_NOTES[m] for m in active_monetary_methods
        }
        if len(active_monetary_methods) > 1:
            ai_input["monetary_method_guidance"] = MONETARY_METHOD_GUIDANCE
    if custom_code:
        # Optional context, not gated on — helps Gemini interpret what was
        # actually being tested (e.g. which element/variant the code touches).
        ai_input["custom_code"] = custom_code
    return ai_input


def _render_gemini_generation(ai_input: dict, hypothesis_ok: bool):
    """Language picker and Generate button; stores auto_ai_conclusion on success."""
    language_labels = list(gemini_client.LANGUAGES.values())
    language_keys = list(gemini_client.LANGUAGES.keys())
    default_language_idx = language_keys.index(gemini_client.DEFAULT_LANGUAGE)
    language_choice = st.radio(
        "Conclusion language", options=language_labels,
        index=default_language_idx, horizontal=True, key="auto_ai_language",
    )
    generate_clicked = st.button(
        "🤖 Generate AI conclusion", type="primary",
        disabled=not hypothesis_ok, key="auto_generate_ai_btn",
    )
    if not generate_clicked:
        return

    language = language_keys[language_labels.index(language_choice)]
    with st.status("Asking Gemini…", expanded=True) as status_box:
        def _on_gemini_progress(message: str, _box=status_box) -> None:
            _box.update(label=message)
            st.write(message)

        result = gemini_client.generate_conclusion(
            ai_input, language=language, on_progress=_on_gemini_progress,
        )
        if result["ok"]:
            status_box.update(label="Gemini conclusion ready", state="complete", expanded=False)
        else:
            status_box.update(label="Gemini request failed", state="error", expanded=False)

    if result["ok"]:
        st.session_state["auto_ai_conclusion"] = result["text"]
        if result.get("model_used"):
            st.info(
                f"{result['model_requested']} was unavailable (high demand) — "
                f"generated with {result['model_used']} instead.",
                icon="ℹ️",
            )
    else:
        friendly_error = _GEMINI_ERROR_MESSAGES.get(
            result.get("error_kind"), _GEMINI_ERROR_MESSAGES[None],
        )
        models_tried = result.get("models_tried") or []
        if models_tried:
            friendly_error += f" (tried: {', '.join(models_tried)})"
        st.error(friendly_error, icon="🚨")
        with st.expander("Technical details"):
            st.code(result["error"] or "No further details.")


def _render_ai_conclusion(payload: dict) -> Optional[str]:
    """Shows the AI conclusion, if any, and adds it to payload unless excluded."""
    ai_conclusion = st.session_state.get("auto_ai_conclusion")
    if ai_conclusion:
        st.markdown("**AI conclusion**")
        st.markdown(ai_conclusion)
        include = st.checkbox(
            "Include the AI conclusion in the Airtable payload", value=True, key="auto_ai_include",
        )
        if include:
            payload["ai_conclusion"] = ai_conclusion
        else:
            payload.pop("ai_conclusion", None)
    return ai_conclusion


def _render_own_conclusion(payload: dict, ai_conclusion: Optional[str]) -> str:
    """The user's own conclusion, added to payload when filled in."""
    st.divider()
    st.markdown("**Your conclusion**")
    # Streamlit drops a widget's state once it stops being rendered (e.g.
    # moving on to Step 5), so the text lives under its own key and is
    # re-seeded into the widget whenever Step 4 renders again.
    if "auto_conclusion_input" not in st.session_state:
        st.session_state["auto_conclusion_input"] = st.session_state.get("auto_conclusion", "")
    if ai_conclusion and st.button("📋 Start from the AI conclusion", key="auto_conclusion_copy_ai"):
        # Must be set before the text_area below is instantiated this run.
        st.session_state["auto_conclusion_input"] = ai_conclusion
    conclusion = st.text_area(
        "Conclusion (sent to Airtable's Conclusion / Conclusie field)",
        key="auto_conclusion_input",
        height=180,
        placeholder="e.g. Variation B won on conversion rate; implement and follow up on AOV.",
    ).strip()
    st.session_state["auto_conclusion"] = conclusion
    if conclusion:
        payload["conclusion"] = conclusion
    else:
        payload.pop("conclusion", None)
    return conclusion
