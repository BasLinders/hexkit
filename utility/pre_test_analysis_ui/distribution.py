"""Continuous-KPI distribution inputs: summary statistics, or a sample with a fitted model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gamma as scipy_gamma
from scipy.stats import nbinom

from foe.continuous import ContinuousMetricEngine
from utility.numeric_parsing import coerce_numeric_columns, parse_pasted_values

from .calculations import compound_per_visitor_moments, fit_gamma, fit_negbin_count
from .models import GammaFit, NegBinFit


def _render_gamma_fit(fit: GammaFit, values: np.ndarray) -> None:
    """Show fitted Gamma parameters and an overlay of the empirical histogram
    against the fitted density."""
    pos = values[values > 0]
    obs_mean = float(pos.mean())
    obs_sd = float(pos.std(ddof=1))
    obs_cv = obs_sd / obs_mean
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean", f"{obs_mean:,.2f}")
    m2.metric("Std dev", f"{obs_sd:,.2f}")
    m3.metric("CV", f"{obs_cv:.2f}")
    m4.metric("Fitted Gamma CV", f"{fit.cv:.2f}", help=f"1/√k with shape k = {fit.k:.3f}.")
    if obs_cv > 1.15 * fit.cv:
        st.caption(
            f"The fitted Gamma curve has a CV of {fit.cv:.2f}, below the observed "
            f"{obs_cv:.2f}: it misses part of the long tail of large values. "
            "Planning uses the observed mean and variance, not the curve's."
        )
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=pos,
        histnorm="probability density",
        name="Observed",
        opacity=0.55,
        marker_color="#0072B2",
    ))
    xs = np.linspace(max(float(pos.min()), 1e-6), float(pos.max()), 250)
    pdf = scipy_gamma.pdf(xs, a=fit.k, scale=fit.theta)
    fig.add_trace(go.Scatter(
        x=xs, y=pdf, mode="lines", name="Fitted Gamma",
        line=dict(color="#E69F00", width=2.5),
    ))
    fig.update_layout(
        title=f"KPI distribution & fitted Gamma (n = {fit.n:,})",
        xaxis_title="KPI value",
        yaxis_title="Density",
        bargap=0.02,
        height=320,
        margin=dict(l=60, r=30, t=50, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


def _render_negbin_fit(fit: NegBinFit, values: np.ndarray) -> None:
    """Show fitted Negative Binomial parameters and an overlay of the
    empirical histogram against the fitted probability mass function."""
    pos = values[values >= 0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean", f"{pos.mean():,.2f}")
    m2.metric("Std dev", f"{pos.std(ddof=1):,.2f}")
    m3.metric("Dispersion (α)", f"{fit.alpha:.3f}")
    # NB2 -> scipy's (n, p) parameterization: n = 1/alpha, p = n / (n + mean).
    n_param = 1.0 / fit.alpha
    p_param = n_param / (n_param + fit.mean)
    xs = np.arange(0, int(pos.max()) + 1)
    pmf = nbinom.pmf(xs, n_param, p_param)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=pos,
        histnorm="probability density",
        name="Observed",
        opacity=0.55,
        marker_color="#0072B2",
        xbins=dict(start=-0.5, end=float(pos.max()) + 0.5, size=1),
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=pmf, mode="markers+lines", name="Fitted Negative Binomial",
        line=dict(color="#E69F00", width=2.5),
    ))
    fig.update_layout(
        title=f"KPI distribution & fitted Negative Binomial (n = {fit.n:,})",
        xaxis_title="KPI value (count)",
        yaxis_title="Probability",
        bargap=0.02,
        height=320,
        margin=dict(l=60, r=30, t=50, b=50),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


def _read_continuous_values(key_prefix: str) -> np.ndarray | None:
    """Shared paste/upload widget returning a numeric array (or None)."""
    src = st.radio(
        "Data source:",
        ["Paste values", "Upload CSV"],
        horizontal=True,
        key=f"{key_prefix}_src",
    )
    values: np.ndarray | None = None
    if src == "Paste values":
        raw = st.text_area(
            "Paste values (one per line, or separated by spaces, semicolons or \", \"):",
            key=f"{key_prefix}_raw",
            height=120,
            placeholder="12.50, 41.20, 8.75, 102.00, ...",
        )
        if raw and raw.strip():
            parsed = parse_pasted_values(raw)
            if parsed.error:
                st.error(f"Could not read the pasted values: the data {parsed.error}.")
                return None
            if parsed.n_invalid:
                examples = ", ".join(f"'{e}'" for e in parsed.invalid_examples)
                hint = ""
                if any(str(e).count(".") > 1 or str(e).count(",") > 1
                       for e in parsed.invalid_examples):
                    hint = (
                        " Values with more than one separator usually mean a "
                        "thousands separator was copied along (e.g. '1.234.56' "
                        "after replacing commas with periods). Paste the numbers "
                        "as shown, with or without decimal commas: both are read."
                    )
                st.error(
                    f"{parsed.n_invalid:,} pasted value(s) could not be read, "
                    f"e.g. {examples}. Fix or remove them before fitting: "
                    f"leaving them out would distort the distribution.{hint}"
                )
                return None
            values = parsed.values
            note = f"Read {values.size:,} values"
            if parsed.decimal == ",":
                note += " (decimal comma detected)"
            if parsed.n_labels:
                note += f"; ignored {parsed.n_labels:,} text entr{'y' if parsed.n_labels == 1 else 'ies'} such as a header"
            st.caption(note + ".")
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key=f"{key_prefix}_csv")
        if uploaded is not None:
            try:
                dfc = coerce_numeric_columns(pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig"))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read CSV: {exc}")
                return None
            numeric_cols = dfc.select_dtypes(include="number").columns.tolist()
            if not numeric_cols:
                st.error("No numeric columns found in the uploaded CSV.")
                return None
            col = st.selectbox(
                "Which column holds the values?",
                numeric_cols,
                key=f"{key_prefix}_col",
            )
            values = dfc[col].dropna().to_numpy()
    return values


def continuous_metric_inputs(
    analysis_unit: str,
    show_variance_toggle: bool = False,
) -> tuple[float, float, str]:
    """Render continuous-KPI distribution inputs for the chosen analysis unit.

    Returns (mean, variance, variance_scaling) of the *per-unit* metric, where
    the unit is a visitor (`per_visitor`, zeros included) or a transaction
    (`per_transaction`, positive values only). Returns (0.0, 0.0, scaling) when
    the distribution is not yet specified.
    """
    per_visitor = analysis_unit == "per_visitor"

    scaling = _render_variance_scaling() if show_variance_toggle else "equal"

    method = st.radio(
        "How do you want to specify the KPI distribution?",
        ["Fit a model from data", "Enter summary statistics"],
        horizontal=True,
        key="cont_method",
        help=(
            "Use a sample of individual values, or enter summary numbers "
            "directly. With a sample, planning uses its observed mean and "
            "variance; a model is fitted alongside as a check on the shape "
            "(Gamma, or Negative Binomial for discrete count metrics such as "
            "items per order, matching the post-test tool). For a per-visitor "
            "metric, include non-buyers as zeros to take the conversion rate "
            "from the data, or paste buyers only and enter it."
        ),
    )

    if method == "Enter summary statistics":
        return (*_summary_statistics_inputs(per_visitor), scaling)

    # ---- Fit-from-data path -----------------------------------------------
    # Planning uses the observed mean and variance of the sample. The fitted
    # model is shown as a check on the shape only: a Gamma fit to order values
    # typically understates the variance (MLE is driven by the bulk, not the
    # long tail), which undersizes the test.
    if per_visitor:
        st.caption(
            "Paste or upload one value per **visitor**, with **0 for visitors who "
            "didn't buy**: the conversion rate is then taken from the data. A "
            "sample of order values only (no zeros) also works; you then enter "
            "the conversion rate."
        )
    else:
        st.caption(
            "Paste or upload a sample of **individual transaction values** "
            "(positive amounts, or counts, one per order)."
        )
    values = _read_continuous_values("cont")
    if values is None or values.size == 0:
        st.info("Provide values to fit a model.")
        return 0.0, 0.0, scaling

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    positive = values[values > 0]
    n_zeros = int((values == 0).sum())
    n_negative = int((values < 0).sum())
    if positive.size < 2:
        st.warning("Need at least two positive values to fit a model.")
        return 0.0, 0.0, scaling
    if n_negative:
        st.caption(
            f"{n_negative:,} negative value(s) (e.g. refunds) were left out."
        )
    _warn_extreme_values(positive)

    nonneg = values[values >= 0]
    if not _render_model_fit(positive, nonneg, n_zeros, per_visitor):
        return 0.0, 0.0, scaling

    if not per_visitor:
        # Per transaction: zeros are only meaningful for a count metric.
        sample = nonneg if ContinuousMetricEngine.is_count_kpi(nonneg) else positive
        return float(sample.mean()), float(sample.var(ddof=1)), scaling

    moments = _per_visitor_moments(positive, nonneg, n_zeros)
    if moments is None:
        return 0.0, 0.0, scaling
    return (*moments, scaling)


def _render_variance_scaling() -> str:
    """'equal' or 'cv_constant': how the treatment group's variance follows a lift."""
    choice = st.radio(
        "Treatment variance assumption:",
        ["Equal variance (homoscedastic)", "Scale with mean (constant CV)"],
        horizontal=True,
        key="cont_var_scaling",
        help=(
            "**Equal variance** keeps the treatment group's spread the same "
            "as the control's (the standard two-sample default). "
            "**Scale with mean** assumes the lift multiplies the mean while "
            "holding the coefficient of variation constant. For a positive "
            "lift this is the more conservative choice (larger treatment "
            "variance → more sample needed / lower power)."
        ),
    )
    return "cv_constant" if choice.startswith("Scale") else "equal"


def _summary_statistics_inputs(per_visitor: bool) -> tuple[float, float]:
    """Mean and CV entered directly. Returns (mean, variance), or (0, 0) until both are positive."""
    if per_visitor:
        label = "Mean revenue per visitor (averaged over all visitors, incl. non-buyers):"
        cv_help = (
            "Per-visitor revenue is very dispersed because most visitors "
            "contribute 0; a CV of 3-6+ is common. CV = std ÷ mean."
        )
    else:
        label = "Mean per transaction (e.g. average order value):"
        cv_help = (
            "Order values are right-skewed; a CV of roughly 1-3 is common. "
            "CV = std ÷ mean."
        )
    c1, c2 = st.columns(2)
    with c1:
        mean = st.number_input(
            label, min_value=0.0, step=1.0,
            value=st.session_state.get("cont_mean", 50.0), key="cont_mean",
        )
    with c2:
        cv = st.number_input(
            "Coefficient of variation (std ÷ mean):",
            min_value=0.0, step=0.1,
            value=st.session_state.get("cont_cv", 1.0),
            key="cont_cv", help=cv_help,
        )
    if mean <= 0 or cv <= 0:
        st.info("Enter a positive mean and coefficient of variation.")
        return 0.0, 0.0
    variance = (cv * mean) ** 2
    return float(mean), float(variance)


def _render_model_fit(positive: np.ndarray, nonneg: np.ndarray, n_zeros: int, per_visitor: bool) -> bool:
    """Fits and shows the Negative Binomial (count metric) or Gamma model.
    Returns False when the fit fails (the reason is shown)."""
    # Count-data gate: a discrete, non-negative count metric (e.g. items or
    # tickets per order) is structurally unsuited to the Gamma's continuous,
    # right-skewed density -- and typically overdispersed (variance > mean),
    # which Gamma doesn't capture either. Route it to Negative Binomial
    # instead, mirroring the post-test tool's count-data gate so pre-test
    # planning and post-test hypothesis testing agree on how the metric is
    # modelled.
    if ContinuousMetricEngine.is_count_kpi(nonneg):
        st.info(
            "**Detected: discrete count metric** (e.g. items per order). Fitting "
            "a Negative Binomial model instead of Gamma -- count data is "
            "discrete and typically overdispersed (variance > mean), which the "
            "Gamma's continuous density doesn't capture. This matches how the "
            "post-test tool models the same kind of metric."
        )
        try:
            nb_fit = fit_negbin_count(nonneg)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Negative Binomial fit failed: {exc}")
            return False
        _render_negbin_fit(nb_fit, nonneg)
    else:
        try:
            fit = fit_gamma(positive)
        except ValueError as exc:
            st.warning(str(exc))
            return False
        if n_zeros > 0:
            st.caption(
                f"{n_zeros:,} zero value(s) were left out of the Gamma fit (the "
                "Gamma is defined for x > 0)"
                + ("; they count as non-buying visitors below." if per_visitor else ".")
            )
        _render_gamma_fit(fit, positive)
    return True


def _per_visitor_moments(positive: np.ndarray, nonneg: np.ndarray, n_zeros: int) -> tuple[float, float] | None:
    """Per-visitor mean and variance: from the zeros in the sample, or by folding
    in an entered conversion rate. None until a conversion rate above 0% is entered."""
    if n_zeros > 0:
        # The sample already holds the non-buyers: use it as it is.
        p = positive.size / nonneg.size
        mean_r = float(nonneg.mean())
        var_r = float(nonneg.var(ddof=1))
        source = (
            f"Observed over {nonneg.size:,} visitors, of whom {positive.size:,} "
            f"bought: a {p:.1%} conversion rate, taken from the zeros in the data."
        )
    else:
        # Buyers only: fold in the non-buyers with an entered conversion rate.
        cr_pct = st.number_input(
            "Conversion rate (% of visitors who transact):",
            min_value=0.0, max_value=100.0, step=0.1,
            value=st.session_state.get("cont_conv_rate", 5.0),
            key="cont_conv_rate",
            help=(
                "The sample has no zeros, so it holds buyers only. The "
                "conversion rate folds the non-buying visitors into the "
                "per-visitor mean and variance: mean = p·m, "
                "variance = p·v + m²·p(1−p)."
            ),
        )
        p = cr_pct / 100.0
        if p <= 0:
            st.info("Enter a conversion rate above 0% for a per-visitor metric.")
            return None
        m = float(positive.mean())
        v = float(positive.var(ddof=1))
        mean_r, var_r = compound_per_visitor_moments(m, v, p)
        source = (
            f"Derived from the observed average order value {m:,.2f}, "
            f"order-value variance {v:,.1f}, and a {cr_pct:.1f}% conversion rate."
        )

    d1, d2, d3 = st.columns(3)
    d1.metric("Per-visitor mean", f"{mean_r:,.2f}")
    d2.metric("Per-visitor std dev", f"{np.sqrt(var_r):,.2f}")
    d3.metric("Per-visitor CV", f"{np.sqrt(var_r) / mean_r:.2f}" if mean_r > 0 else "-")
    st.caption(source)
    return float(mean_r), float(var_r)


def _warn_extreme_values(positive: np.ndarray) -> None:
    """Flag values far above the rest, such as a pasted total row or a test
    order: a single one can dominate the variance and so the sample size."""
    if positive.size < 100:
        return
    q99 = float(np.quantile(positive, 0.99))
    extreme = np.sort(positive[positive > 20 * q99])[::-1]
    if extreme.size == 0:
        return
    share = float(extreme.sum() / positive.sum())
    shown = ", ".join(f"{x:,.2f}" for x in extreme[:3])
    st.warning(
        f"{extreme.size:,} value(s) are more than 20× the 99th percentile "
        f"({q99:,.2f}): {shown}{' …' if extreme.size > 3 else ''}, together "
        f"{share:.0%} of the total. Check that these are single orders or "
        "visitors and not a total row (e.g. a row for untracked users) or test "
        "orders: they weigh heavily on the variance and so on the sample size."
    )
