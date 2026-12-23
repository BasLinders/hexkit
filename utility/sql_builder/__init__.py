"""
utility.sql_builder
Generates BigQuery SQL for each export mode from structured user inputs.
No hardcoded limits on variants or experiments.

foe.data backend
-----------------
foe.data.sql.experiments is a ported, hardened copy of this module's own
build_* logic (see foe/data/sql/experiments.py's docstring) -- same GA4
schema assumptions, same CTE shapes, plus SQL-literal escaping this module
never had. Every build_* function in this package tries that backend first and falls
back to this module's own (unchanged) implementation -- renamed with a
_native_ prefix -- if foe isn't installed or the translated call raises for
any reason. USING_FOE_BACKEND reports which path is live; callers (pages/
data_export.py) are unaffected either way -- same dataclasses in, same SQL
strings out.

Layout
------
params.py       -- the input dataclasses, one per export mode
_foe.py         -- optional foe.data import, USING_FOE_BACKEND, translation helpers
_common.py      -- small SQL fragments shared by several builders
baseline.py     -- build_baseline (pre-test baseline export)
binomial.py     -- build_binomial
continuous.py   -- build_continuous
shared_scan.py  -- one-pass events_* scan + the build_*_from_shared_scan builders
sequential.py   -- build_sequential
interaction.py  -- build_interaction
autodetect.py   -- build_autodetect_* helper queries

Import from this package (utility.sql_builder), not from the submodules.

experiment_shared_scan_flags and the build_experiment_*_sql wrappers stay
native-only: they're pure boolean/string-wrapping logic with no GA4-schema
content, so there's nothing for a second backend to get right or wrong.
"""
from ._foe import USING_FOE_BACKEND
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
    "USING_FOE_BACKEND",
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
