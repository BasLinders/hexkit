"""default_field_map: Send-step default Airtable field per payload key."""

from utility.automation_engine import build_airtable_payload, default_field_map

KEYS = ["start_date", "ai_conclusion", "conclusion"]


def test_separate_fields_each_get_their_own():
    fields = ["Startdatum", "AI conclusion", "Conclusie"]
    assert default_field_map(KEYS, fields) == {
        "start_date": "Startdatum",
        "ai_conclusion": "AI conclusion",
        "conclusion": "Conclusie",
    }


def test_single_conclusie_field_goes_to_human_conclusion():
    defaults = default_field_map(KEYS, ["Conclusie"])
    assert defaults == {"conclusion": "Conclusie"}


def test_ai_conclusion_still_maps_to_conclusie_without_human_conclusion():
    assert default_field_map(["ai_conclusion"], ["Conclusie"]) == {"ai_conclusion": "Conclusie"}


def test_human_conclusion_never_defaults_to_ai_field():
    assert default_field_map(["conclusion"], ["AI conclusion"]) == {}


def test_stored_mapping_wins_and_claims_its_field():
    stored = {"ai_conclusion": "Conclusie"}
    assert default_field_map(KEYS, ["Conclusie"], stored) == {"ai_conclusion": "Conclusie"}


def test_payload_carries_conclusion():
    payload = build_airtable_payload(None, None, conclusion="Ship it")
    assert payload == {"conclusion": "Ship it"}
