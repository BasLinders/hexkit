"""User Level Analysis: compare a continuous KPI (revenue, items, profit) across variants.

The page's code lives in utility/user_level_analysis_ui/.
"""

import pandas as pd
import streamlit as st

from utility.column_mapping import apply_mapping, render_column_mapper
from utility.csv_upload import read_uploaded_csv
from utility.user_level_analysis_ui.analysis import run_analysis, scan_outliers
from utility.user_level_analysis_ui.charts import render_raw_charts
from utility.user_level_analysis_ui.data import COLUMN_SPECS, preprocess_data, read_csv_cached
from utility.user_level_analysis_ui.documentation import render_documentation
from utility.user_level_analysis_ui.settings import render_settings

st.set_page_config(
    page_title="User level analysis",
    page_icon="🔢",
    layout="wide",
)

# Main Streamlit app
def run():
    st.title("User Level Analysis")
    """
    This calculator lets you analyze revenue data or the amount of items of ecommerce transactions (or leads) for your online experiments. See the example CSV file for what you need to upload. 
    You're not limited to just A and B, but can add more labels when applicable (C, D, etc.).

    The app will identify outliers, fit models, and perform statistical tests. Based on the test results and the output of the highest average and highest standard deviation, you can determine which variant won.
    """
    # Load documentation
    render_documentation()

    st.download_button(
        label="Download CSV Template",
        data=pd.DataFrame({
            "experience_variant_label": ["A", "B", "B", "A"],
            "visitor_id": ["u1", "u2", "u2", "u3"],
            "total_item_quantity": [5, 2, 4, 1],
            "purchase_revenue": [114.35, 45.74, 91.48, 22.87],
            "profit": [34.10, 12.50, 27.30, 5.60]
        }).to_csv(index=False),
        file_name="template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        # --- Preprocessing progress bar ---
        prep_bar = st.progress(0, text="Reading the uploaded file…")
        raw_df, read_error = read_uploaded_csv(uploaded_file, read_csv_cached)
        prep_bar.empty()
        if read_error:
            st.error(read_error)
            return

        mapping = render_column_mapper(raw_df, COLUMN_SPECS, key_prefix="ula")
        if mapping is None:
            return

        prep_bar = st.progress(55, text="Cleaning and validating columns…")
        df, errors, notes = preprocess_data(apply_mapping(raw_df, mapping))
        prep_bar.progress(100, text="Preprocessing complete.")
        prep_bar.empty()

        if errors:
            for error in errors:
                st.error(error)
            return
        for note in notes:
            st.info(note)

        st.write("### A random sample of your data:")
        st.write(df.sample(min(10, len(df))))

        possible_kpis = ['purchase_revenue', 'total_item_quantity', 'profit']
        available_kpis = [col for col in possible_kpis if col in df.columns]

        if 'profit' in df.columns:
            # Check for negative values
            if df['profit'].min() < 0:
                st.warning("Warning: Your 'profit' column contains negative values. This is common (losses), but be aware of how this impacts log transformations or specific tests.")

        # If no valid KPIs are found, stop
        if not available_kpis:
            st.error("Choose at least one KPI column (revenue, item quantity or profit) in the column mapping above.")
            return

        kpi = st.selectbox("Select the KPI to analyze:", available_kpis)

        settings = render_settings(df, kpi)
        outliers_mask = scan_outliers(df, kpi, settings.detect_k)
        render_raw_charts(df, kpi, settings.unit)

        if st.button("Calculate my test results", type="primary"):
            run_analysis(df, settings, outliers_mask)


if __name__ == "__main__":
    run()
