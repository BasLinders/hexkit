"""
Reusable Streamlit UI blocks for the pages that query BigQuery (Data Export
and the Automation wizard), one module per part:

- auth: GCP OAuth client credentials and Google sign-in
- connection: project and dataset pickers, and the date range
- variant_inputs: experiment configuration and variant strings
- kpis: KPI checkboxes
- user_filter: the optional page-URL / event user filter
- execution: the pre-execution check, run and export of a query
- sql: the generated SQL viewer and the build-error message
"""

from .auth import render_auth_panel, render_gcp_credentials_gate
from .connection import render_connection_selectors, render_date_range
from .execution import render_combined_execution_gate, render_execution_gate, render_export_options
from .kpis import render_kpi_checkboxes
from .sql import render_sql_build_error, render_sql_viewer
from .user_filter import render_user_filter
from .variant_inputs import render_variant_inputs

__all__ = [
    "render_auth_panel",
    "render_combined_execution_gate",
    "render_connection_selectors",
    "render_date_range",
    "render_execution_gate",
    "render_export_options",
    "render_gcp_credentials_gate",
    "render_kpi_checkboxes",
    "render_sql_build_error",
    "render_sql_viewer",
    "render_user_filter",
    "render_variant_inputs",
]
