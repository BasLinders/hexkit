"""
utility.sql_builder: FOE builds every query; Hexkit translates its inputs.

Custom KPI event: BinomialParams.custom_kpi_event used to be dropped on the
FOE path, so the query had no custom KPI column and Automation's
"Other (<event>)" KPI silently disappeared.

SqlBuildError: inputs FOE rejects used to fall back, with only a warning, to
an older native implementation whose SQL differed from FOE's. They now raise
SqlBuildError with a message the UI shows as-is.
"""

import pytest

import utility.sql_builder as sb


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


@pytest.mark.parametrize("post_exposure_filter", [True, False])
@pytest.mark.parametrize("builder", [sb.build_binomial_from_shared_scan, sb.build_binomial])
def test_custom_kpi_event_reaches_the_foe_query(builder, post_exposure_filter):
    sql = builder(binomial_params("generate_lead", post_exposure_filter))
    assert "'generate_lead'" in sql
    assert f"AS {sb.CUSTOM_KPI_COLUMN}" in sql


def test_custom_kpi_event_is_escaped():
    sql = sb.build_binomial_from_shared_scan(binomial_params("it's_lead"))
    assert "'it\\'s_lead'" in sql


@pytest.mark.parametrize("event", [None, ""])
def test_no_custom_kpi_event_adds_no_column(event):
    sql = sb.build_binomial_from_shared_scan(binomial_params(event))
    assert sb.CUSTOM_KPI_COLUMN not in sql


def test_automation_reads_the_custom_kpi_column():
    from utility.automation_ui.configure import CONVERSION_KPI_COLUMNS

    assert CONVERSION_KPI_COLUMNS["custom"] == sb.CUSTOM_KPI_COLUMN


def test_rejected_inputs_raise_a_readable_error_instead_of_falling_back():
    p = sb.BaselineParams(
        project="proj", dataset="ds", start_date="2026-01-01", end_date="2026-01-31",
        output_type="binomial", output_shape="per_user",
    )
    with pytest.raises(sb.SqlBuildError, match="per_user' is only meaningful for output_type='revenue'"):
        sb.build_baseline(p)


def test_nested_input_errors_name_the_model():
    p = sb.InteractionParams(
        project="proj", dataset="ds", start_date="2026-01-01", end_date="2026-01-31",
        param_key="k",
        experiments=[sb.ExperimentConfig("e1", "E1", [sb.VariantPair("A", "a"), sb.VariantPair("B", "")])],
    )
    with pytest.raises(sb.SqlBuildError, match=r"^VariantPair\.string: String should have at least 1 character$"):
        sb.build_interaction(p)


def test_plain_value_errors_become_sql_build_errors():
    p = binomial_params()
    p.start_date, p.end_date = p.end_date, p.start_date
    with pytest.raises(sb.SqlBuildError, match="must be on or before end_date"):
        sb.build_binomial_from_shared_scan(p)


def test_sql_build_error_is_a_value_error():
    assert issubclass(sb.SqlBuildError, ValueError)


def test_the_ui_lists_each_problem(st_log):
    from utility.bq_ui_components import render_sql_build_error

    render_sql_build_error(sb.SqlBuildError("first problem\nsecond problem"))
    shown = st_log.texts("error")
    assert "The query can't be built from these inputs" in shown
    assert "- first problem\n- second problem" in shown
