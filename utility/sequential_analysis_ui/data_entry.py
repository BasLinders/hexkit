"""The form for adding a date's cumulative totals."""

import streamlit as st

from .constants import TEST_TYPE_MULTI_SAMPLE, TEST_TYPE_ONE_SAMPLE
from .storage import save_data_points


def render_data_entry_form(exp_id, df, params):
    st.subheader("Update Data")
    st.info(
        "💡 **Reminder:** Enter the **cumulative** totals up to this date, not just the daily increment."
    )

    current_test_type = params.get("test_type", TEST_TYPE_ONE_SAMPLE)
    num_variants = params.get("num_variants", 1)

    with st.form("entry_form"):
        d_date = st.date_input("Date")
        variant_data_list = []

        if current_test_type == TEST_TYPE_MULTI_SAMPLE:
            st.divider()
            st.markdown("### Control Group")
            variant_data_list.append(_cumulative_inputs(df, "Control", "Cumulative", "ctrl_v", "ctrl_c"))

            st.markdown("### Variant Groups")
            for i in range(1, num_variants + 1):
                v_name = f"Variant {i}"
                variant_data_list.append(_cumulative_inputs(df, v_name, v_name, f"v{i}_v", f"v{i}_c"))

        else:  # One-sample
            st.divider()
            st.markdown("### Variant Data")
            variant_data_list.append(_cumulative_inputs(df, "Variant 1", "Cumulative", "1s_v", "1s_c"))

        st.divider()
        if st.form_submit_button("Add Data Point"):
            if any(
                item["visitors"] < item["conversions"] for item in variant_data_list
            ):
                st.error("Visitors cannot be less than conversions for any group.")
            else:
                save_data_points(exp_id, d_date, variant_data_list)
                st.rerun()


def _previous_totals(df, v_name):
    """The variant's latest cumulative (visitors, conversions), or (0, 0)."""
    if not df.empty:
        v_df = df[df["variant_name"] == v_name]
        if not v_df.empty:
            return int(v_df.iloc[-1]["visitors"]), int(
                v_df.iloc[-1]["conversions"]
            )
    return 0, 0


def _cumulative_inputs(df, v_name, label_prefix, visitors_key, conversions_key):
    """Side-by-side cumulative visitors and conversions for one group, starting at its last totals."""
    p_vis, p_conv = _previous_totals(df, v_name)
    c1, c2 = st.columns(2)
    d_vis = c1.number_input(
        f"{label_prefix} Visitors (Prev: {p_vis})",
        min_value=p_vis,
        value=p_vis,
        key=visitors_key,
    )
    d_conv = c2.number_input(
        f"{label_prefix} Conversions (Prev: {p_conv})",
        min_value=p_conv,
        value=p_conv,
        key=conversions_key,
    )
    return {"variant_name": v_name, "visitors": d_vis, "conversions": d_conv}
