"""
Optional foe.data backend for utility.sql_builder.

USING_FOE_BACKEND is the one switch every builder checks (as
_foe.USING_FOE_BACKEND, so patching it here affects them all). When foe
isn't installed, the foe names below are None and never touched.
"""
from __future__ import annotations
from datetime import date as _date
import warnings

from .params import BinomialParams, ContinuousParams, ExperimentConfig, CUSTOM_KPI_NAME

try:
    from foe.data.sql import experiments as _foe_experiments
    from foe.core.models import (
        BQConnectionConfig as _FoeBQConnectionConfig,
        DateRange as _FoeDateRange,
        ExperimentDefinition as _FoeExperimentDefinition,
        VariantPair as _FoeVariantPair,
        BaselineExtractionParams as _FoeBaselineExtractionParams,
        BinomialExtractionParams as _FoeBinomialExtractionParams,
        ContinuousExtractionParams as _FoeContinuousExtractionParams,
        SequentialExtractionParams as _FoeSequentialExtractionParams,
        InteractionExtractionParams as _FoeInteractionExtractionParams,
        KpiEvent as _FoeKpiEvent,
    )
    # Plain Literal strings from this module's own dataclasses (e.g.
    # p.output_type == "binomial") are passed straight through to foe's
    # Pydantic str-Enum fields below without importing/referencing the enum
    # classes themselves -- Pydantic coerces "binomial" -> BaselineOutputType
    # .BINOMIAL automatically since the values match verbatim.
    USING_FOE_BACKEND = True
except ImportError:
    USING_FOE_BACKEND = False
    _foe_experiments = None
    _FoeBQConnectionConfig = _FoeDateRange = None
    _FoeExperimentDefinition = _FoeVariantPair = None
    _FoeBaselineExtractionParams = _FoeBinomialExtractionParams = None
    _FoeContinuousExtractionParams = _FoeSequentialExtractionParams = None
    _FoeInteractionExtractionParams = _FoeKpiEvent = None


def _warn_foe_fallback(op: str, exc: Exception) -> None:
    warnings.warn(
        f"sql_builder.{op}: foe.data backend raised {exc!r} -- falling back "
        f"to the native implementation.",
        RuntimeWarning,
        stacklevel=3,
    )


def _foe_connection(project: str, dataset: str) -> "_FoeBQConnectionConfig":
    return _FoeBQConnectionConfig(project=project, dataset=dataset)


def _foe_date_range(start_date: str, end_date: str) -> "_FoeDateRange":
    return _FoeDateRange(
        start_date=_date.fromisoformat(start_date),
        end_date=_date.fromisoformat(end_date),
    )


def _foe_experiment_list(experiments: "list[ExperimentConfig]") -> list:
    return [
        _FoeExperimentDefinition(
            experiment_id=exp.experiment_id,
            prefix=exp.prefix,
            variants=[_FoeVariantPair(label=v.label, string=v.string) for v in exp.variants],
        )
        for exp in experiments
    ]


def _foe_binomial_params(p: BinomialParams) -> "_FoeBinomialExtractionParams":
    return _FoeBinomialExtractionParams(
        connection=_foe_connection(p.project, p.dataset),
        date_range=_foe_date_range(p.start_date, p.end_date),
        param_key=p.param_key,
        match_strategy=p.match_strategy,
        experiments=_foe_experiment_list(p.experiments),
        post_exposure_filter=p.post_exposure_filter,
        kpi_transactions=p.kpi_transactions,
        kpi_add_to_cart=p.kpi_add_to_cart,
        kpi_aov=p.kpi_aov,
        kpi_ideal=p.kpi_ideal,
        kpi_device_split=p.kpi_device_split,
        kpi_login=p.kpi_login,
        kpi_create_account=p.kpi_create_account,
        custom_kpis=(
            [_FoeKpiEvent(name=CUSTOM_KPI_NAME, event_name=p.custom_kpi_event)]
            if p.custom_kpi_event else []
        ),
        filter_type=p.filter_type,
        filter_value=p.filter_value,
    )


def _foe_continuous_params(p: ContinuousParams) -> "_FoeContinuousExtractionParams":
    return _FoeContinuousExtractionParams(
        connection=_foe_connection(p.project, p.dataset),
        date_range=_foe_date_range(p.start_date, p.end_date),
        param_key=p.param_key,
        match_strategy=p.match_strategy,
        experiments=_foe_experiment_list(p.experiments),
        device_filter=p.device_filter,
        query_mode=p.query_mode,
        post_exposure_filter=p.post_exposure_filter,
        filter_type=p.filter_type,
        filter_value=p.filter_value,
    )
