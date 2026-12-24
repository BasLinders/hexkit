"""
utility/automation_engine
Non-UI pipeline for the Automation page: turns a control/variation pair of
(visitors, conversions, AOV) into FOE engine results and an Airtable payload.
Kept separate from pages/automation.py so it stays testable without Streamlit.

    common          VariantData, TAILS, assess_decision_risk
    binomial        run_frequentist_analysis, run_bayesian_analysis
    continuous      run_continuous_analysis and its per-visitor / winsorizing helpers
    pretest         run_pretest_analysis(_seasonal), format_pretest_table
    monetary_notes  MONETARY_METHOD_NOTES, MONETARY_METHOD_GUIDANCE
    airtable        build_airtable_payload and the field-mapping helpers
"""
from .airtable import (
    DEFAULT_FIELD_NAME_HINTS,
    FIELD_LABELS,
    apply_field_map,
    best_match_field,
    build_airtable_payload,
    default_field_map,
    guess_field_by_hints,
)
from .binomial import run_bayesian_analysis, run_frequentist_analysis
from .common import TAILS, VariantData, assess_decision_risk
from .continuous import (
    central_percentile_label,
    collapse_to_per_visitor,
    run_continuous_analysis,
    winsorize_continuous_data,
)
from .monetary_notes import MONETARY_METHOD_GUIDANCE, MONETARY_METHOD_NOTES
from .pretest import format_pretest_table, run_pretest_analysis, run_pretest_analysis_seasonal

__all__ = [
    "DEFAULT_FIELD_NAME_HINTS",
    "FIELD_LABELS",
    "MONETARY_METHOD_GUIDANCE",
    "MONETARY_METHOD_NOTES",
    "TAILS",
    "VariantData",
    "apply_field_map",
    "assess_decision_risk",
    "best_match_field",
    "build_airtable_payload",
    "central_percentile_label",
    "collapse_to_per_visitor",
    "default_field_map",
    "format_pretest_table",
    "guess_field_by_hints",
    "run_bayesian_analysis",
    "run_continuous_analysis",
    "run_frequentist_analysis",
    "run_pretest_analysis",
    "run_pretest_analysis_seasonal",
    "winsorize_continuous_data",
]
