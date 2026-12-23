"""The page's input and result types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BaselineInputs:
    """Shared experiment-planning inputs.

    `baseline_visitors` is the TOTAL weekly number of units across *all*
    variants combined (visitors for a binomial KPI, transactions/sessions for
    a continuous KPI).  Every calculation divides by `num_variants` to obtain
    a per-variant figure, so the convention is consistent across all modes.

    For a binomial KPI the per-unit metric is the conversion rate, summarised
    by `baseline_conversions`.  For a continuous KPI the per-unit metric is a
    real-valued quantity (e.g. revenue), summarised by `kpi_mean` and
    `kpi_variance` (the variance of a single observation).
    """
    kpi_type: str        # 'Binomial' | 'Continuous'
    num_variants: int
    baseline_visitors: int   # TOTAL weekly units across all variants
    risk: float          # e.g. 95  (percentage)
    trust: float         # e.g. 80  (percentage)
    tails: str           # 'One-sided' | 'Two-sided'
    baseline_conversions: int = 0   # binomial only
    kpi_mean: float = 0.0           # continuous only
    kpi_variance: float = 0.0       # continuous only (variance of one observation)
    variance_scaling: str = "equal" # continuous only: 'equal' | 'cv_constant'
    kpi_cv: float = 0.0             # continuous + seasonal only: coefficient of variation
    analysis_unit: str = "per_transaction"  # continuous only: 'per_visitor' | 'per_transaction'


@dataclass
class MDERow:
    week: int
    visitors_per_variant: int
    relative_mde_pct: float
    period_mean: float | None = None   # forecasted per-unit mean (seasonal mode)


@dataclass
class PowerResult:
    power: float
    target_power: float
    rate_b: float        # expected treatment mean/rate (uncapped, for reporting)
    capped: bool         # True if a binomial rate exceeded 1 and was capped


@dataclass
class GammaFit:
    k: float             # shape
    theta: float         # scale
    mean: float          # k * theta
    variance: float      # k * theta**2
    cv: float            # 1 / sqrt(k)
    log_likelihood: float
    n: int


@dataclass
class NegBinFit:
    mean: float
    variance: float      # mean + alpha * mean**2 (NB2)
    alpha: float         # dispersion parameter
    log_likelihood: float
    n: int
