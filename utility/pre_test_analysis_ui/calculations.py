"""Power, sample-size and MDE calculations, and the distribution fits, all via FOE."""

from __future__ import annotations

import numpy as np

from foe.continuous import ContinuousMetricEngine
from foe.core.models import AlternativeHypothesis as FoeAlternative
from foe.core.models import AnalysisUnit, VarianceScaling
from foe.pretest import PretestEngine

from .models import BaselineInputs, GammaFit, MDERow, NegBinFit, PowerResult


def metric_moments(inputs: BaselineInputs) -> tuple[float, float]:
    """Return (mean, per-unit variance) of the chosen KPI.

    This is the single point where the binomial vs continuous distinction is
    resolved.  Every downstream formula is written in terms of a mean and a
    variance, so both KPI families share the same z-test machinery:

        * Binomial    -> mean = p,    variance = p * (1 - p)
        * Continuous  -> mean = mu,   variance = sigma**2
    """
    if inputs.kpi_type == "Continuous":
        return inputs.kpi_mean, inputs.kpi_variance
    p = inputs.baseline_conversions / inputs.baseline_visitors
    return p, p * (1 - p)


def _foe_alternative(tails: str) -> FoeAlternative:
    """Map this file's 'One-sided'/'Two-sided' tails choice onto foe's
    AlternativeHypothesis enum (GREATER is treated identically to LESS by
    PretestEngine.get_z_alpha, since both use the one-tailed critical value)."""
    return FoeAlternative.TWO_SIDED if tails == "Two-sided" else FoeAlternative.GREATER


def _foe_scaling(variance_scaling: str) -> VarianceScaling:
    """Map 'equal' / 'cv_constant' onto foe's VarianceScaling enum."""
    return (
        VarianceScaling.CV_CONSTANT if variance_scaling == "cv_constant"
        else VarianceScaling.EQUAL
    )


def _foe_unit(analysis_unit: str) -> AnalysisUnit:
    """Map 'per_visitor' / 'per_transaction' onto foe's AnalysisUnit enum."""
    return (
        AnalysisUnit.PER_VISITOR if analysis_unit == "per_visitor"
        else AnalysisUnit.PER_TRANSACTION
    )


def _mde_or_nan(value: float | None) -> float:
    """foe returns MDE None when no finite lift reaches the target power
    (CV-constant scaling with too little volume) or the week has no volume;
    the display code works with NaN ('N/A')."""
    return float("nan") if value is None else float(value)


def fit_gamma(data: np.ndarray) -> GammaFit:
    """
    Fit a Gamma distribution (shape k, scale theta) by maximum likelihood, via
    foe's ContinuousMetricEngine (the same Gamma MLE the post-test tool uses).

    The Gamma is a natural model for positive, right-skewed continuous KPIs
    such as revenue per visitor or items per transaction.  Its first two
    moments give exactly what the experiment-planning formulas need:
        mean     = k * theta
        variance = k * theta**2
        CV       = 1 / sqrt(k)

    Only strictly positive observations are used, since the Gamma is defined
    on x > 0.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    data = data[data > 0]
    if data.size < 2:
        raise ValueError("Need at least two positive observations to fit a Gamma model.")
    if float(np.var(data)) <= 0:
        raise ValueError("Data has zero variance; cannot fit a Gamma model.")

    k_mle, theta_mle, log_lik = ContinuousMetricEngine.fit_gamma(data)

    return GammaFit(
        k=k_mle,
        theta=theta_mle,
        mean=k_mle * theta_mle,
        variance=k_mle * theta_mle ** 2,
        cv=1.0 / np.sqrt(k_mle),
        log_likelihood=float(log_lik),
        n=int(data.size),
    )


def fit_negbin_count(data: np.ndarray) -> NegBinFit:
    """
    Fit a Negative Binomial (NB2) model to a discrete count KPI (e.g. items
    per order) via foe's ContinuousMetricEngine -- the same engine, and the
    same NB2 MLE, the post-test tool uses to report this kind of metric's
    dispersion (since FOE 3.2.0 its test of means is Welch's test on the
    counts, which uses each variant's sample variance; the NB2 variance
    mean + alpha * mean**2 is the planning assumption for that variance).

    fit_negbin's default (no exog) is an intercept-only NB2 regression, which
    is exactly a single-group NB2 MLE: mean = exp(intercept), and the NB2
    mean-variance relationship gives variance = mean + alpha * mean**2.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    data = data[data >= 0]
    if data.size < 2:
        raise ValueError("Need at least two non-negative observations to fit a Negative Binomial model.")

    log_lik, alpha, res = ContinuousMetricEngine.fit_negbin(data)
    mean = float(np.exp(res.params[0]))
    variance = mean + alpha * mean ** 2

    return NegBinFit(
        mean=mean,
        variance=variance,
        alpha=float(alpha),
        log_likelihood=float(log_lik),
        n=int(data.size),
    )


# All power, sample-size and MDE maths below runs in foe's PretestEngine. Its
# formulas target the unpooled z-test that the post-test analysis runs
# (FrequentistEngine.run_synthesis), and each MDE table is the exact inverse
# of the matching sample-size function (and power its inverse in turn), so the
# three modes on this page agree with each other and with the eventual test.


def perform_mde_calculation(
    inputs: BaselineInputs,
    traffic_multiplier: float = 1.0,
) -> list[MDERow]:
    """
    Calculate relative MDE for weeks 1-6 via foe's PretestEngine.

    `traffic_multiplier` scales the weekly volume to model traffic scenarios
    (e.g. 0.7 = -30%, 1.3 = +30%). For a binomial KPI both visitors and
    conversions are scaled, so the baseline rate is unchanged. A continuous KPI
    honours `variance_scaling`; under CV-constant a week with too little volume
    for any lift to reach the target power gets an MDE of NaN.
    """
    alternative = _foe_alternative(inputs.tails)
    weekly_volume = inputs.baseline_visitors * traffic_multiplier

    if inputs.kpi_type == "Binomial":
        result = PretestEngine.calculate_mde_table(
            num_variants=inputs.num_variants,
            baseline_visitors=weekly_volume,
            baseline_conversions=inputs.baseline_conversions * traffic_multiplier,
            risk_pct=inputs.risk,
            trust_pct=inputs.trust,
            alternative=alternative,
        )
        size_key = "Visitors_Per_Variant"
    else:
        result = PretestEngine.calculate_mde_table_continuous(
            num_variants=inputs.num_variants,
            weekly_units=weekly_volume,
            mean=inputs.kpi_mean,
            variance=inputs.kpi_variance,
            risk_pct=inputs.risk,
            trust_pct=inputs.trust,
            alternative=alternative,
            unit=_foe_unit(inputs.analysis_unit),
            variance_scaling=_foe_scaling(inputs.variance_scaling),
        )
        size_key = "Units_Per_Variant"

    return [
        MDERow(row["Week"], row[size_key], _mde_or_nan(row["MDE"]))
        for row in result["table"]
    ]


def perform_mde_calculation_forecast(
    forecast_records: list[dict],
    inputs: BaselineInputs,
) -> list[MDERow]:
    """
    Seasonal MDE from TrafficForecastingEngine records, via foe's
    PretestEngine.calculate_mde_from_forecast.

    For each cumulative week the per-unit mean is sum(pred_value) /
    sum(pred_count). A binomial KPI uses the unpooled binomial variance; a
    continuous KPI uses variance = (kpi_cv * mean)**2 with the chosen
    `variance_scaling`. The user-supplied CV is assumed stationary even as
    seasonal volume (and hence the weekly mean) shifts: aggregated daily data
    cannot reveal the per-observation spread on its own.
    """
    is_binomial = inputs.kpi_type == "Binomial"
    result = PretestEngine.calculate_mde_from_forecast(
        forecast_records,
        num_variants=inputs.num_variants,
        risk_pct=inputs.risk,
        trust_pct=inputs.trust,
        alternative=_foe_alternative(inputs.tails),
        kpi_cv=None if is_binomial else inputs.kpi_cv,
        unit=AnalysisUnit.PER_VISITOR if is_binomial else _foe_unit(inputs.analysis_unit),
        variance_scaling=_foe_scaling(inputs.variance_scaling),
    )
    return [
        MDERow(
            row["Week"],
            row["Units_Per_Variant"],
            _mde_or_nan(row["MDE"]),
            period_mean=row["Mean"],
        )
        for row in result["table"]
    ]


def calculate_sample_size_required(
    inputs: BaselineInputs,
    mde_pct: float,
) -> tuple[int, int | str]:
    """
    Return (sample_size_per_group, estimated_days).

    The per-variant n comes from foe's PretestEngine. A binomial KPI uses the
    unpooled variance p1*q1 + p2*q2 for both the alpha and the power term. A
    continuous KPI uses the summed variance under the chosen `variance_scaling`:
        * 'equal'       -> sigma_treat**2 = sigma**2 (homoscedastic)
        * 'cv_constant' -> the lift scales the mean and the coefficient of
                           variation is held constant, so the std scales with
                           the mean: sigma_treat**2 = sigma**2 * (1 + r)**2.

    The caller must reject a binomial lift that pushes the treatment rate
    above 100% (see render_sample_size_mode). estimated_days is an int on
    success, or a descriptive string on failure.
    """
    alpha = 1 - (inputs.risk / 100)
    power = inputs.trust / 100
    alternative = _foe_alternative(inputs.tails)

    if inputs.kpi_type == "Binomial":
        mean, _ = metric_moments(inputs)
        result = PretestEngine.calculate_fixed_sample_size(
            baseline_cr=mean,
            mde_relative=mde_pct / 100,
            num_variants=inputs.num_variants,
            alpha=alpha,
            power=power,
            alternative=alternative,
        )
    else:
        result = PretestEngine.calculate_fixed_sample_size_continuous(
            mean=inputs.kpi_mean,
            variance=inputs.kpi_variance,
            mde_relative=mde_pct / 100,
            num_variants=inputs.num_variants,
            alpha=alpha,
            power=power,
            alternative=alternative,
            variance_scaling=_foe_scaling(inputs.variance_scaling),
            unit=_foe_unit(inputs.analysis_unit),
        )
    sample_size = int(result["n_per_variant"])

    # Estimate runtime (per-variant daily volume from the weekly total)
    daily_per_group = (inputs.baseline_visitors / 7) / inputs.num_variants
    if daily_per_group <= 0:
        estimated_days: int | str = "infinite (zero daily volume per group)"
    else:
        estimated_days = int(np.ceil(sample_size / daily_per_group))

    return sample_size, estimated_days


def calculate_power(
    inputs: BaselineInputs,
    expected_lift_pct: float,
    weeks_to_run: int,
) -> PowerResult:
    """
    Statistical power via foe's PretestEngine, with Holm-Bonferroni's most
    conservative step (alpha / comparisons) when num_variants > 2.

    Power is the exact inverse of calculate_sample_size_required: running for
    the n it returns gives the target power. A binomial lift that pushes the
    treatment rate above 100% is capped at 100% (by foe) and flagged in
    `capped` for the UI.

    The per-variant sample size is derived from the TOTAL weekly volume,
    divided by the number of variants, matching the MDE and sample-size modes.
    """
    alpha = 1 - (inputs.risk / 100)
    target_power = inputs.trust / 100
    alternative = _foe_alternative(inputs.tails)
    lift = expected_lift_pct / 100
    mean, _ = metric_moments(inputs)

    n_per_variant = (inputs.baseline_visitors / inputs.num_variants) * weeks_to_run

    capped = False
    if inputs.kpi_type == "Binomial":
        rate_b_raw = mean * (1 + lift)
        capped = rate_b_raw > 1.0
        result = PretestEngine.calculate_power_binomial(
            baseline_cr=mean,
            expected_lift=lift,
            n_per_variant=n_per_variant,
            num_variants=inputs.num_variants,
            alpha=alpha,
            target_power=target_power,
            alternative=alternative,
        )
        reported_rate = float(rate_b_raw)
    else:
        result = PretestEngine.calculate_power_continuous(
            mean=inputs.kpi_mean,
            variance=inputs.kpi_variance,
            expected_lift=lift,
            n_per_variant=n_per_variant,
            num_variants=inputs.num_variants,
            alpha=alpha,
            target_power=target_power,
            alternative=alternative,
            variance_scaling=_foe_scaling(inputs.variance_scaling),
            unit=_foe_unit(inputs.analysis_unit),
        )
        reported_rate = float(mean * (1 + lift))

    return PowerResult(
        power=float(result["power"]),
        target_power=float(target_power),
        rate_b=reported_rate,
        capped=bool(capped),
    )


def compound_per_visitor_moments(
    txn_mean: float, txn_variance: float, conversion_rate: float
) -> tuple[float, float]:
    """Per-visitor mean and variance of a revenue-style metric, built from the
    per-transaction (buyer) distribution and the conversion rate, via foe's
    PretestEngine (shared with the post-test/business engines elsewhere in
    the app):
        E[R]   = p * m
        Var[R] = p * v + m**2 * p * (1 - p)
    """
    return PretestEngine.compound_per_visitor_moments(txn_mean, txn_variance, conversion_rate)


def validate_baseline(inputs: BaselineInputs) -> str | None:
    """Return an error message string if inputs are invalid, else None."""
    if inputs.baseline_visitors <= 0:
        return "Total weekly volume must be greater than 0."
    if not (0 < inputs.risk < 100):
        return "Confidence level must be strictly between 0 and 100."
    if not (0 < inputs.trust < 100):
        return "Power must be strictly between 0 and 100."
    if inputs.tails not in ("One-sided", "Two-sided"):
        return "Hypothesis type must be 'One-sided' or 'Two-sided'."

    if inputs.kpi_type == "Binomial":
        if inputs.baseline_conversions < 0:
            return "Baseline conversions cannot be negative."
        if inputs.baseline_conversions > inputs.baseline_visitors:
            return "Baseline conversions cannot exceed baseline visitors."
        if inputs.baseline_conversions == 0:
            return "Baseline conversions must be greater than 0 to define a rate."
    else:
        if inputs.kpi_mean <= 0:
            return "KPI mean must be greater than 0 (provide data or summary statistics)."
        if inputs.kpi_variance <= 0:
            return "KPI variance must be greater than 0 (provide data or summary statistics)."
    return None
