"""The experiment's parameters and data points in Supabase."""

import pandas as pd
import streamlit as st
from st_supabase_connection import SupabaseConnection

# Initialize Supabase Connection
conn = st.connection("supabase", type=SupabaseConnection)


def get_experiment_params(experiment_id):
    """Fetch setup parameters for an ID."""
    try:
        response = (
            conn.table("experiment_params")
            .select("*")
            .eq("experiment_id", experiment_id)
            .execute()
        )
        if len(response.data) > 0:
            return response.data[0]
        return None
    except Exception as e:
        st.error(f"Error fetching params: {e}")
        return None


def save_experiment_params(experiment_id, p0, tau, alpha, beta, max_visitors, test_type, num_variants):
    """Save the immutable rules of the experiment."""
    try:
        data = {
            "experiment_id": experiment_id,
            "p0": float(p0),
            "tau": float(tau),
            "alpha": float(alpha),
            "beta": float(beta),
            "max_visitors": int(max_visitors),
            "test_type": str(test_type),
            "num_variants": int(num_variants),
        }
        conn.table("experiment_params").insert(data).execute()
        return True
    except Exception as e:
        st.error(f"Error creating experiment: {e}")
        return False


@st.cache_data(ttl=60)
def get_experiment_data(experiment_id):
    """Fetches data in the LONG format (variant_name, visitors, conversions)."""
    try:
        response = (
            conn.table("msprt_data")
            .select("*")
            .eq("experiment_id", experiment_id)
            .order("measurement_date")
            .execute()
        )
        if len(response.data) > 0:
            df = pd.DataFrame(response.data)
            df["measurement_date"] = pd.to_datetime(df["measurement_date"]).dt.date
            df["visitors"] = df["visitors"].fillna(0).astype(int)
            df["conversions"] = df["conversions"].fillna(0).astype(int)
            return df
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()


def save_data_points(experiment_id, date, variant_data_list):
    """Insert a batch of data points for a single date."""
    try:
        insert_payload = []
        for data in variant_data_list:
            insert_payload.append(
                {
                    "experiment_id": experiment_id,
                    "measurement_date": str(date),
                    "variant_name": data["variant_name"],
                    "visitors": int(data["visitors"]),
                    "conversions": int(data["conversions"]),
                }
            )
        conn.table("msprt_data").insert(insert_payload).execute()
        st.toast("Data points saved successfully!", icon="✅")
        get_experiment_data.clear()
        return True
    except Exception as e:
        st.error(f"Error saving data: {e}")
        return False


def delete_data_points_by_date(experiment_id, date):
    """Deletes all rows for a specific date."""
    try:
        (
            conn.table("msprt_data")
            .delete()
            .eq("experiment_id", experiment_id)
            .eq("measurement_date", str(date))
            .execute()
        )
        st.toast(f"Entries for {date} deleted", icon="🗑️")
        get_experiment_data.clear()
        return True
    except Exception as e:
        st.error(f"Error deleting data: {e}")
        return False
