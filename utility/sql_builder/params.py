"""Input dataclasses for utility.sql_builder -- one per export mode."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional

# BinomialParams.custom_kpi_event becomes one FOE KpiEvent with this name, and
# FOE names its output column kpi_<name>. The native fallback emits the same
# column, so callers read CUSTOM_KPI_COLUMN whichever backend built the SQL.
CUSTOM_KPI_NAME = "custom"
CUSTOM_KPI_COLUMN = f"kpi_{CUSTOM_KPI_NAME}"


@dataclass
class VariantPair:
    label: str        # 'A', 'B', 'C', …
    string: str       # the actual variant ID string


@dataclass
class ExperimentConfig:
    experiment_id: str
    prefix: str           # for LIKE matching
    variants: list[VariantPair] = field(default_factory=list)


@dataclass
class BaselineParams:
    project: str
    dataset: str
    start_date: str
    end_date: str
    output_type: Literal["binomial", "revenue"] = "binomial"
    # "per_user" (one row per order, for pre-test model fitting) is only
    # meaningful for output_type == "revenue".
    output_shape: Literal["aggregate", "daily", "per_user"] = "aggregate"
    # Adds add-to-cart conversion counts alongside the purchase-based ones.
    # Binomial only — revenue mode has no "conversion" concept to extend.
    kpi_add_to_cart: bool = False
    # "contains"/"regex" scope to users who visited a matching page_view URL;
    # "event" scopes to users who fired a specific event at least once during
    # the date range — more robust than a URL match whenever the URL itself
    # can't differentiate page types. None = no filter.
    filter_type: Optional[Literal["contains", "regex", "event"]] = None
    filter_value: str = ""


@dataclass
class BinomialParams:
    project: str
    dataset: str
    start_date: str
    end_date: str
    param_key: str                          # e.g. 'exp_variant_string'
    match_strategy: Literal["exact", "like"]
    experiments: list[ExperimentConfig]    # ≥1; multi-experiment = len > 1
    post_exposure_filter: bool = True
    # KPI toggles — zero-cost group
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False
    kpi_device_split: bool = True
    # KPI toggles — cost-warning group (adds page_view scan)
    kpi_login: bool = False
    kpi_create_account: bool = False
    # Free-form conversion event for programs with no ecommerce KPIs at all
    # (e.g. lead-gen) — any user firing this exact GA4 event name counts as a
    # conversion, alongside whichever of the above are also enabled. None/""
    # disables it. Zero-cost, same as add_to_cart: event_name is already
    # selected in shared_scan, so this needs no extra column. Output column:
    # CUSTOM_KPI_COLUMN.
    custom_kpi_event: Optional[str] = None
    # Same semantics as BaselineParams.filter_type/filter_value — scopes the
    # experiment population to users who visited a matching page or fired a
    # specific event, at any point in the date range.
    filter_type: Optional[Literal["contains", "regex", "event"]] = None
    filter_value: str = ""


@dataclass
class ContinuousParams:
    project: str
    dataset: str
    start_date: str
    end_date: str
    param_key: str
    match_strategy: Literal["exact", "like"]
    experiments: list[ExperimentConfig]
    device_filter: Literal["all", "desktop", "mobile"] = "all"
    query_mode: Literal["all_users", "revenue_only"] = "all_users"
    post_exposure_filter: bool = True
    filter_type: Optional[Literal["contains", "regex", "event"]] = None
    filter_value: str = ""


@dataclass
class SequentialParams:
    project: str
    dataset: str
    start_date: str
    end_date: str
    param_key: str
    experiments: list[ExperimentConfig]
    use_persistence: bool = True
    reset_cumulative_data: bool = False
    cumulative_table: str = ""            # project.dataset.table_name
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False
    kpi_device_split: bool = True
    kpi_login: bool = False
    kpi_create_account: bool = False


@dataclass
class InteractionParams:
    project: str
    dataset: str
    start_date: str
    end_date: str
    param_key: str
    experiments: list[ExperimentConfig]   # each has exactly 2 variants (A, B)
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
