"""
The Airtable payload (keyed by internal names) and the mapping of those names
onto a table's real field names.
"""
from __future__ import annotations

from typing import Literal, Optional

from .common import VariantData
from .pretest import format_pretest_table

# The Send step discovers each destination base/table's real field names live
# via Airtable's metadata API (see utility/airtable_client.list_tables) and
# lets the user assign them — no hardcoded-per-base mapping to maintain here.
# These two dicts are just cosmetic/convenience: friendly labels for the
# assignment UI, and a same-name-match hint to auto-preselect a sensible
# default when a base happens to already use these names.
FIELD_LABELS = {
    "start_date": "Start date",
    "end_date": "End date",
    "visitors_control": "Visitors — Control",
    "visitors_variation": "Visitors — Variation",
    "conversions_control": "Conversions — Control",
    "conversions_variation": "Conversions — Variation",
    "p_value": "P-value (Frequentist)",
    "probability_pct": "Probability to beat control % (Bayesian)",
    "continuous_p_value": "P-value (Continuous)",
    "continuous_test_name": "Test used (Continuous)",
    "effect_on_revenue": "Effect on revenue",
    "pretest_mde_table": "Pre-test MDE table",
    "ai_conclusion": "AI conclusion",
    "conclusion": "Conclusion",
    "description": "Short description",
}

# Each key maps to a list of candidate names, tried in order — covers common
# English/Dutch naming variants since Airtable bases here aren't necessarily
# English (e.g. "Startdatum" instead of "Start date").
DEFAULT_FIELD_NAME_HINTS: dict[str, list[str]] = {
    "start_date": ["start date", "startdate", "startdatum"],
    "end_date": ["end date", "enddate", "einddatum"],
    "visitors_control": ["visitors - control", "visitors control"],
    "visitors_variation": ["visitors - variation", "visitors variation"],
    "conversions_control": ["conversions - control", "conversions control"],
    "conversions_variation": ["conversions - variation", "conversions variation"],
    "probability_pct": ["probability (%)", "probability"],
    "p_value": ["p-value"],
    "continuous_p_value": ["p-value (continuous)"],
    "continuous_test_name": ["test used (continuous)"],
    "effect_on_revenue": ["effect on revenue", "effect op omzet"],
    "pretest_mde_table": ["pre-test mde table", "pre-test analysis"],
    "ai_conclusion": ["ai conclusion", "ai conclusie", "conclusion", "conclusie"],
    "conclusion": ["conclusion", "conclusie"],
    "description": ["description"],
}

# Field names a key's hints must never default to, even via the substring
# pass — the human-written "conclusion" would otherwise grab an "AI
# conclusion" field in a table that has no plain "Conclusie" field.
_FIELD_NAME_EXCLUDES: dict[str, list[str]] = {
    "conclusion": ["ai conclusion", "ai conclusie"],
}

# When two payload keys' hints land on the same field, the earlier key here
# claims it — the human-written conclusion outranks the AI one, since a
# base with a single "Conclusie" field should get what the user wrote.
_DEFAULT_CLAIM_PRIORITY = ["conclusion", "ai_conclusion"]


def build_airtable_payload(
    control: Optional[VariantData],
    variation: Optional[VariantData],
    frequentist_result: Optional[dict] = None,
    bayesian_result: Optional[dict] = None,
    continuous_result: Optional[dict] = None,
    revenue_source: Literal["frequentist", "bayesian", "continuous"] = "frequentist",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    pretest_result: Optional[dict] = None,
    ai_conclusion: Optional[str] = None,
    conclusion: Optional[str] = None,
) -> dict:
    """
    Builds the automation result keyed by internal semantic names (e.g.
    "visitors_control", "p_value") — NOT Airtable field names. Which base and
    table this is headed to (and therefore which field names exist) isn't
    known yet at this point in the flow; the Send step resolves that live and
    translates via apply_field_map.
    """
    fields: dict = {}
    if start_date:
        fields["start_date"] = start_date
    if end_date:
        fields["end_date"] = end_date

    if control is not None and variation is not None:
        fields.update({
            "visitors_control": control.visitors,
            "visitors_variation": variation.visitors,
            "conversions_control": control.conversions,
            "conversions_variation": variation.conversions,
        })

    if pretest_result:
        fields["pretest_mde_table"] = format_pretest_table(pretest_result["table"])

    if ai_conclusion:
        fields["ai_conclusion"] = ai_conclusion
    if conclusion:
        fields["conclusion"] = conclusion

    if frequentist_result:
        fields["p_value"] = round(frequentist_result["p_value"], 6)
    if bayesian_result:
        # Airtable's own Percent field format multiplies the stored value by
        # 100 for display, so it expects a raw proportion (0-1) — sending the
        # already-computed percentage (e.g. 83.42) makes Airtable show 8342%.
        fields["probability_pct"] = round(bayesian_result["probability_pct"] / 100, 6)
    if continuous_result:
        fields["continuous_p_value"] = round(continuous_result["p_value"], 6)
        fields["continuous_test_name"] = continuous_result["test_name"]

    revenue_result = {
        "frequentist": frequentist_result,
        "bayesian": bayesian_result,
        "continuous": continuous_result,
    }.get(revenue_source) or frequentist_result or bayesian_result or continuous_result
    if revenue_result:
        fields["effect_on_revenue"] = round(revenue_result["effect_on_revenue"], 2)

    return fields


def apply_field_map(payload: dict, field_map: dict) -> dict:
    """
    Translates an internal-key payload (from build_airtable_payload) into
    Airtable's actual field names for the chosen base/table, per field_map
    (internal key -> Airtable field name). Keys with no chosen mapping are
    omitted rather than sent under their internal name.
    """
    return {
        field_map[key]: value
        for key, value in payload.items()
        if field_map.get(key)
    }


def _normalize_field_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def guess_field_by_hints(hints: list[str], available_fields: list) -> Optional[str]:
    """
    Matches a list of candidate names against a table's real field names —
    shared by best_match_field (Airtable-push field assignment) and
    the automation page's read-side lookups (utility/automation_ui/_airtable.py:
    experiment ID, Hypothesis, Custom Code fields on an existing record). Returns None if there's no match.

    Tries, in order: case-insensitive exact match against any hint, then a
    normalized (spaces/punctuation stripped) exact match, then a normalized
    substring match — e.g. "start_date" matches a field named "Test start
    date" or "Startdatum" even though neither is an exact hint.
    """
    if not hints:
        return None

    lowered = {f.lower(): f for f in available_fields}
    for hint in hints:
        if hint.lower() in lowered:
            return lowered[hint.lower()]

    normalized_fields = {_normalize_field_name(f): f for f in available_fields}
    for hint in hints:
        norm_hint = _normalize_field_name(hint)
        if norm_hint in normalized_fields:
            return normalized_fields[norm_hint]

    for hint in hints:
        norm_hint = _normalize_field_name(hint)
        for norm_field, original in normalized_fields.items():
            if norm_hint in norm_field or norm_field in norm_hint:
                return original
    return None


def best_match_field(internal_key: str, available_fields: list) -> Optional[str]:
    """
    Matches internal_key's default hints (see DEFAULT_FIELD_NAME_HINTS)
    against a table's real field names — used only to auto-preselect a
    sensible default in the assignment UI. Returns None if there's no hint
    or no match, leaving the choice to the user.
    """
    return guess_field_by_hints(DEFAULT_FIELD_NAME_HINTS.get(internal_key, []), available_fields)


def default_field_map(keys: list, available_fields: list, stored_mapping: Optional[dict] = None) -> dict:
    """
    Pre-selected Airtable field per payload key for the Send step's mapping
    UI: the user's remembered choice if there is one, else a hint match
    (best_match_field). A hint-guessed field is never handed to two keys —
    the remembered choices and _DEFAULT_CLAIM_PRIORITY's keys claim first —
    so e.g. "AI conclusion" and "Conclusion" don't both default onto a
    single "Conclusie" column and silently overwrite each other.
    """
    stored_mapping = stored_mapping or {}
    defaults: dict = {k: stored_mapping[k] for k in keys if stored_mapping.get(k)}
    claimed = set(defaults.values())
    ordered = sorted(
        (k for k in keys if k not in defaults),
        key=lambda k: _DEFAULT_CLAIM_PRIORITY.index(k) if k in _DEFAULT_CLAIM_PRIORITY else len(_DEFAULT_CLAIM_PRIORITY),
    )
    for key in ordered:
        excludes = [_normalize_field_name(e) for e in _FIELD_NAME_EXCLUDES.get(key, [])]
        candidates = [
            f for f in available_fields
            if f not in claimed and not any(e in _normalize_field_name(f) for e in excludes)
        ]
        guess = best_match_field(key, candidates)
        if guess:
            defaults[key] = guess
            claimed.add(guess)
    return defaults
