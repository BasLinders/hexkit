"""
utility.sql_builder
Generates BigQuery SQL for each export mode from structured user inputs.
No hardcoded limits on variants or experiments.

The SQL itself comes from foe.data.sql.experiments (a required dependency).
This package keeps Hexkit's own input dataclasses -- what pages/data_export.py
and utility/automation_ui/fetch.py build from the UI -- and translates them into FOE's
extraction params. Inputs FOE rejects raise SqlBuildError, whose message can
be shown to the user as-is.

Layout
------
params.py       -- the input dataclasses, one per export mode
_foe.py         -- translation to FOE's params, SqlBuildError
baseline.py     -- build_baseline (pre-test baseline export)
binomial.py     -- build_binomial
continuous.py   -- build_continuous
shared_scan.py  -- one-pass events_* scan + the build_*_from_shared_scan builders
sequential.py   -- build_sequential
interaction.py  -- build_interaction
autodetect.py   -- build_autodetect_* helper queries

Import from this package (utility.sql_builder), not from the submodules.

experiment_shared_scan_flags and the build_experiment_*_sql wrappers are
Hexkit's own: pure boolean/string-wrapping logic with no GA4-schema content.
"""
from ._foe import SqlBuildError
from .params import (
    CUSTOM_KPI_COLUMN,
    VariantPair,
    ExperimentConfig,
    BaselineParams,
    BinomialParams,
    ContinuousParams,
    SequentialParams,
    InteractionParams,
)
from .baseline import build_baseline
from .binomial import build_binomial
from .continuous import build_continuous
from .shared_scan import (
    experiment_shared_scan_flags,
    build_shared_scan_select,
    build_binomial_from_shared_scan,
    build_continuous_from_shared_scan,
    build_experiment_single_output_sql,
    build_experiment_shared_scan_temp_table_sql,
    build_experiment_session_output_sql,
)
from .sequential import build_sequential
from .interaction import build_interaction
from .autodetect import (
    build_autodetect_variants_query,
    build_autodetect_event_names_query,
    build_autodetect_kpi_query,
)

__all__ = [
    "SqlBuildError",
    "CUSTOM_KPI_COLUMN",
    "VariantPair",
    "ExperimentConfig",
    "BaselineParams",
    "BinomialParams",
    "ContinuousParams",
    "SequentialParams",
    "InteractionParams",
    "build_baseline",
    "build_binomial",
    "build_continuous",
    "experiment_shared_scan_flags",
    "build_shared_scan_select",
    "build_binomial_from_shared_scan",
    "build_continuous_from_shared_scan",
    "build_experiment_single_output_sql",
    "build_experiment_shared_scan_temp_table_sql",
    "build_experiment_session_output_sql",
    "build_sequential",
    "build_interaction",
    "build_autodetect_variants_query",
    "build_autodetect_event_names_query",
    "build_autodetect_kpi_query",
]
