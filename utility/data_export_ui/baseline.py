"""Baseline export: site metrics for sample size planning, no experiment needed."""

from __future__ import annotations

from typing import Literal, Optional, cast

import streamlit as st

from utility.bq_ui_components import render_user_filter
from utility.sql_builder import BaselineParams


def render_baseline_inputs(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> Optional[BaselineParams]:

    st.subheader("Output data")
    output_type = cast(
        Literal["binomial", "revenue"],
        st.radio(
            "Output type",
            options=["binomial", "revenue"],
            format_func=lambda x: (
                "Binomial (visitors / conversions)" if x == "binomial"
                else "Revenue (RPV / RPT)"
            ),
            horizontal=True,
            key="bl_output_type",
            help=(
                "Binomial: visitor and conversion counts, for conversion-rate sample "
                "size planning. Revenue: purchase revenue alongside visitors/transactions, "
                "for RPV (revenue per visitor) or RPT/AOV (revenue per transaction) "
                "sample size planning."
            ),
        ),
    )

    shape_options = ["aggregate", "daily"]
    if output_type == "revenue":
        shape_options.append("per_user")
    shape_labels = {
        "aggregate": "Aggregate (single row for the date range)",
        "daily": "Daily rows (one row per day)",
        "per_user": "Per-order raw values (for model fitting)",
    }
    if st.session_state.get("bl_output_shape") not in shape_options:
        st.session_state["bl_output_shape"] = "aggregate"
    output_shape = cast(
        Literal["aggregate", "daily", "per_user"],
        st.radio(
            "Output shape",
            options=shape_options,
            format_func=lambda x: shape_labels[x],
            horizontal=True,
            key="bl_output_shape",
            help=(
                "Aggregate: one summary row, for the pre-test tool's manual baseline "
                "inputs. Daily rows: one row per day, for the pre-test tool's seasonal "
                "forecasting CSV upload. Per-order raw values: one row per completed "
                "order, for fitting a Negative Binomial or Gamma model from raw data "
                "in the pre-test tool's continuous KPI mode."
            ),
        ),
    )

    kpi_add_to_cart = False
    if output_type == "binomial":
        kpi_add_to_cart = st.checkbox(
            "Also include add-to-cart conversions",
            value=False,
            key="bl_kpi_add_to_cart",
            help=(
                "Adds add-to-cart conversion counts alongside the purchase-based "
                "ones — useful when planning a test for an add-to-cart-rate KPI "
                "rather than purchase rate. No extra scan cost."
            ),
        )

    st.divider()
    filter_type, filter_value = render_user_filter(
        project, dataset, start_date, end_date, key_prefix="bl",
    )

    return BaselineParams(
        project=project,
        dataset=dataset,
        start_date=start_date,
        end_date=end_date,
        output_type=output_type,
        output_shape=output_shape,
        kpi_add_to_cart=kpi_add_to_cart,
        filter_type=filter_type,
        filter_value=filter_value,
    )
