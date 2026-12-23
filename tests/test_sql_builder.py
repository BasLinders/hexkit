"""
Custom KPI event in the binomial export.

BinomialParams.custom_kpi_event used to be dropped on the FOE path (the live
one): it was never passed to FOE, so the query had no custom KPI column and
Automation's "Other (<event>)" KPI silently disappeared. Only the native
fallback handled it.
"""

import warnings

import pytest

import utility.sql_builder as sb
from utility.sql_builder.shared_scan import _native_build_binomial_from_shared_scan


def binomial_params(custom_kpi_event=None, post_exposure_filter=True):
    return sb.BinomialParams(
        project="proj",
        dataset="ds",
        start_date="2026-01-01",
        end_date="2026-01-31",
        param_key="exp_variant_string",
        match_strategy="exact",
        experiments=[sb.ExperimentConfig("exp1", "EXP1_", [
            sb.VariantPair("A", "EXP1_ctrl"), sb.VariantPair("B", "EXP1_var"),
        ])],
        post_exposure_filter=post_exposure_filter,
        custom_kpi_event=custom_kpi_event,
    )


def build_without_fallback(builder, p):
    """Fails if FOE raises and the native fallback would take over."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return builder(p)


def test_foe_backend_is_live():
    assert sb.USING_FOE_BACKEND


@pytest.mark.parametrize("post_exposure_filter", [True, False])
@pytest.mark.parametrize("builder", [sb.build_binomial_from_shared_scan, sb.build_binomial])
def test_custom_kpi_event_reaches_the_foe_query(builder, post_exposure_filter):
    sql = build_without_fallback(builder, binomial_params("generate_lead", post_exposure_filter))
    assert "'generate_lead'" in sql
    assert f"AS {sb.CUSTOM_KPI_COLUMN}" in sql


def test_custom_kpi_event_is_escaped():
    sql = build_without_fallback(sb.build_binomial_from_shared_scan, binomial_params("it's_lead"))
    assert "'it\\'s_lead'" in sql


@pytest.mark.parametrize("event", [None, ""])
def test_no_custom_kpi_event_adds_no_column(event):
    sql = build_without_fallback(sb.build_binomial_from_shared_scan, binomial_params(event))
    assert sb.CUSTOM_KPI_COLUMN not in sql


def test_native_fallback_uses_the_same_column_name():
    sql = _native_build_binomial_from_shared_scan(binomial_params("generate_lead"))
    assert f"AS {sb.CUSTOM_KPI_COLUMN}" in sql


def test_automation_reads_the_custom_kpi_column():
    import pages.automation as automation

    assert automation.CONVERSION_KPI_COLUMNS["custom"] == sb.CUSTOM_KPI_COLUMN
