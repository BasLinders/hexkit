"""
bq_client.py
Thin wrapper around foe.data's DataEngine (BigQuery) and google-auth-oauthlib.

Streamlit Cloud notes
---------------------
- Secrets are read from st.secrets, not os.getenv.
- When Google redirects back after OAuth, the browser navigates away and
  returns, breaking the WebSocket and starting a fresh Streamlit session.
  Session state written before the redirect is therefore NOT available after.
  Fix: always reconstruct the Flow from st.secrets on the callback side;
  skip OAuth state verification (acceptable for server-side apps where the
  redirect URI is already locked down).
- Credentials ARE stored in session state — they survive for the duration of
  the browser session (until the tab is closed or the page is hard-refreshed).
"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse
from typing import Optional

import streamlit as st

import pandas as pd
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

# ---------------------------------------------------------------------------
# foe.data backend
# ---------------------------------------------------------------------------
# Project/dataset discovery, dry runs, usage tracking and query execution go
# through foe.data.DataEngine (a required dependency), built per call from
# the current session's credentials. The functions below keep Hexkit's own
# signatures and return dict shapes, plus the warnings and error dicts the UI
# relies on -- callers (pages/data_export.py, pages/automation.py) see no
# difference.
#
# Deliberately NOT routed through DataEngine: the OAuth flow
# (get_auth_url/exchange_code_for_credentials) and the export helpers
# (df_to_csv_bytes/export_to_sheets, which foe.data has no equivalent for).
# DataEngine.build_auth_url/exchange_code encode OAuth state differently
# (notably: never embedding client_secret in the browser-round-tripped
# `state` param, unlike this module's current get_auth_url) and drop this
# module's per-page redirect-URI multiplexing -- swapping the login flow
# itself needs its own dedicated review.
from foe.data import DataEngine


def _data_engine(project: Optional[str] = None) -> DataEngine:
    """DataEngine for the signed-in user. Raises RuntimeError when no one is
    signed in."""
    creds = get_credentials()
    if not creds:
        raise RuntimeError("Not authenticated. Please sign in first.")
    return DataEngine.from_credentials(creds, project=project)


# ---------------------------------------------------------------------------
# OAuth config
# ---------------------------------------------------------------------------

SCOPES = [
    "https://www.googleapis.com/auth/bigquery",
    "https://www.googleapis.com/auth/cloud-platform.read-only",
    "https://www.googleapis.com/auth/drive.file",   # for Sheets export
]


def _get_redirect_base_url() -> str:
    """
    Read the app's base URL from secrets so it can be changed per deployment
    without touching code. Must be a single string with no page path —
    get_redirect_uri() appends the page path. Register each page's full URL
    (e.g. https://hexkit.streamlit.app/automation) as its own authorised
    redirect URI in the Google Cloud OAuth client, not here.
    Expected: BQ_REDIRECT_URI = "https://hexkit.streamlit.app"
    """
    try:
        base = st.secrets["BQ_REDIRECT_URI"]
    except Exception:
        # Covers both a missing key and no secrets.toml existing at all
        # (StreamlitSecretNotFoundError, a FileNotFoundError subclass).
        return "https://hexkit.streamlit.app/"
    if not isinstance(base, str):
        raise TypeError(
            "BQ_REDIRECT_URI in secrets must be a single string with no page "
            'path, e.g. BQ_REDIRECT_URI = "https://hexkit.streamlit.app" — '
            f"got {base!r}. Page paths are appended automatically; register "
            "each page's full URL as its own authorised redirect URI in the "
            "Google Cloud OAuth client instead."
        )
    return base


def get_redirect_uri(page_path: str = "") -> str:
    """
    Build the OAuth redirect URI for a given page.
    Each Streamlit page needs its own redirect URI (e.g. .../data_export,
    .../automation) registered as an authorised redirect URI in the Google
    Cloud OAuth client, so the callback lands back on the page that started
    the flow rather than a fixed shared page.
    Omitting page_path returns the bare base URL (legacy single-redirect setups).
    """
    base = _get_redirect_base_url()
    if not page_path:
        return base
    return f"{base.rstrip('/')}/{page_path.strip('/')}"


def _build_client_config(client_id: str, client_secret: str, redirect_uri: str) -> dict:
    """Build a Flow-compatible client config dict from individual credentials."""
    return {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }


def get_auth_url(
    client_id: str,
    client_secret: str,
    page_path: str = "",
    extra_state: Optional[dict] = None,
) -> str:
    redirect_uri = get_redirect_uri(page_path)
    config = _build_client_config(client_id, client_secret, redirect_uri)
    flow = Flow.from_client_config(config, scopes=SCOPES, redirect_uri=redirect_uri)

    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )

    # Encode verifier, credentials, the originating page, AND any caller-supplied
    # extra_state into state — all need to survive the redirect, since it starts
    # a fresh Streamlit session with none of this in session state. extra_state
    # lets a caller (e.g. an admin-gated page) carry its own session flags
    # (e.g. admin_authenticated) across that same discontinuity — see
    # exchange_code_for_credentials, which restores them into session state.
    verifier: str = getattr(flow, "code_verifier", None) or ""
    state_data = json.dumps({
        "verifier":      verifier,
        "client_id":     client_id,
        "client_secret": client_secret,
        "page_path":     page_path,
        "extra":         extra_state or {},
    })
    encoded = base64.urlsafe_b64encode(state_data.encode()).decode().rstrip("=")

    parsed = urllib.parse.urlparse(auth_url)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    qs["state"] = [encoded]
    new_query = urllib.parse.urlencode({k: v[0] for k, v in qs.items()})
    auth_url = urllib.parse.urlunparse(parsed._replace(query=new_query))

    return auth_url


def exchange_code_for_credentials(
    code: str,
    state: str = "",
    client_id: str = "",
    client_secret: str = "",
) -> Credentials:
    # Decode state — verifier, credentials, the originating page, and any
    # caller-supplied extra_state (e.g. admin_authenticated) are all embedded here
    verifier: Optional[str] = None
    page_path = ""
    extra_state: dict = {}
    if state:
        try:
            padding = 4 - len(state) % 4
            padded = state + ("=" * (padding % 4))
            state_data = json.loads(base64.urlsafe_b64decode(padded).decode())
            verifier      = state_data.get("verifier", "") or None
            client_id     = state_data.get("client_id", client_id)
            client_secret = state_data.get("client_secret", client_secret)
            page_path     = state_data.get("page_path", "")
            extra_state   = state_data.get("extra", {}) or {}
        except Exception:
            verifier = None

    redirect_uri = get_redirect_uri(page_path)
    config = _build_client_config(client_id, client_secret, redirect_uri)

    flow = Flow.from_client_config(config, scopes=SCOPES, redirect_uri=redirect_uri)
    fetch_kwargs: dict = {"code": code}
    if verifier:
        fetch_kwargs["code_verifier"] = verifier
    flow.fetch_token(**fetch_kwargs)

    # Restore caller-supplied session flags now that this fresh session has a
    # session_state to restore them into — see get_auth_url's extra_state param.
    for key, value in extra_state.items():
        st.session_state[key] = value

    creds = flow.credentials
    st.session_state["credentials"] = _creds_to_dict(creds)
    return creds


def get_credentials() -> Optional[Credentials]:
    """Return valid credentials from session state, refreshing if expired."""
    creds_dict = st.session_state.get("credentials")
    if not creds_dict:
        return None
    creds = Credentials(
        token=creds_dict["token"],
        refresh_token=creds_dict.get("refresh_token"),
        token_uri=creds_dict.get("token_uri"),
        client_id=creds_dict.get("client_id"),
        client_secret=creds_dict.get("client_secret"),
        scopes=creds_dict.get("scopes"),
    )
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        st.session_state["credentials"] = _creds_to_dict(creds)
    return creds if creds.valid else None


def _creds_to_dict(creds: Credentials) -> dict:
    return {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": list(creds.scopes) if creds.scopes else [],
    }


def is_authenticated() -> bool:
    return get_credentials() is not None


def sign_out():
    for key in ("credentials",):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Project / dataset discovery
# ---------------------------------------------------------------------------

def list_projects() -> dict[str, str]:
    """
    List GCP projects accessible to the authenticated user.
    Returns {project_id: display_name}. display_name may be empty string
    if the project has no friendly name set.
    """
    if not get_credentials():
        return {}
    try:
        return _data_engine().list_projects()
    except Exception as e:
        st.warning(f"Could not list projects: {e}")
        return {}


def list_datasets(project: str) -> dict[str, str]:
    """
    List BigQuery datasets in a project.
    Returns {dataset_id: friendly_name}. friendly_name may be empty string
    if the dataset has no friendly name set — this is common for GA4 exports.
    """
    try:
        return _data_engine(project).list_datasets(project)
    except Exception as e:
        st.warning(f"Could not list datasets in {project}: {e}")
        return {}


# ---------------------------------------------------------------------------
# Dry run — bytes scanned estimation
# ---------------------------------------------------------------------------

def dry_run(project: str, sql: str) -> dict:
    """
    Returns estimated bytes scanned via BQ dry run.
    Note: dry run does NOT work for scripts containing DDL/DML statements
    (CREATE TABLE, INSERT, IF blocks). The sequential export page handles
    this by skipping the dry-run step and showing a warning instead.
    """
    try:
        engine = _data_engine(project)
    except Exception as e:
        # DataEngine.dry_run reports query errors itself; this only covers
        # not being signed in or the client failing to build.
        return {
            "bytes": 0, "gb": 0, "display": "N/A",
            "free_tier_pct": 0,
            "error": str(e),
            "is_dml": False,
        }
    est = engine.dry_run(sql)
    return {
        "bytes": est.bytes_processed,
        "gb": est.gb_processed,
        "display": est.display,
        "free_tier_pct": est.free_tier_pct,
        "error": est.error,
        "is_dml": est.is_dml,
    }


# ---------------------------------------------------------------------------
# Monthly free-tier budget tracking
# ---------------------------------------------------------------------------

_FREE_TIER_BYTES: int = 1_000_000_000_000   # 1 TB
_USAGE_CACHE_TTL: int = 300                  # seconds — re-query at most once per 5 min


def _format_bytes(n: int) -> str:
    if n < 1_000:
        return f"{n} B"
    if n < 1_000_000:
        return f"{n / 1_000:.1f} KB"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f} MB"
    return f"{n / 1_000_000_000:.2f} GB"


def get_monthly_usage(project: str, dataset_id: str) -> dict:
    """
    Queries INFORMATION_SCHEMA.JOBS_BY_PROJECT for bytes processed this calendar
    month, then derives remaining free-tier budget.

    Result is cached in st.session_state for _USAGE_CACHE_TTL seconds to avoid
    spending extra scan budget on repeated calls within the same session.

    INFORMATION_SCHEMA queries are free (don't count against the 1 TB quota).

    Returns:
        {
          "used_bytes":        int,
          "used_gb":           float,
          "used_display":      str,
          "remaining_bytes":   int,
          "remaining_gb":      float,
          "remaining_display": str,
          "used_pct":          float,   # 0–100, capped at 100
          "query_pct_of_remaining": float | None,   # filled in by caller
          "free_tier_bytes":   int,
          "error":             str | None,
          "permission_denied": bool,
        }
    """
    cache_key = f"monthly_usage_{project}"
    cached = st.session_state.get(cache_key)
    if cached and (time.time() - cached.get("_ts", 0)) < _USAGE_CACHE_TTL:
        return cached

    result = _fetch_monthly_usage(project, dataset_id)
    result["_ts"] = time.time()
    st.session_state[cache_key] = result
    return result


def _fetch_monthly_usage(project: str, dataset_id: str) -> dict:
    try:
        engine = _data_engine(project)
    except Exception as e:
        # DataEngine.monthly_usage reports query and permission errors in the
        # report itself; this only covers not being signed in or the client
        # failing to build. Same shape, nothing used, full budget left.
        return {
            "used_bytes": 0,
            "used_gb": 0.0,
            "used_display": "0 B",
            "remaining_bytes": _FREE_TIER_BYTES,
            "remaining_gb": round(_FREE_TIER_BYTES / 1e9, 2),
            "remaining_display": _format_bytes(_FREE_TIER_BYTES),
            "used_pct": 0.0,
            "query_pct_of_remaining": None,
            "free_tier_bytes": _FREE_TIER_BYTES,
            "error": str(e),
            "permission_denied": False,
        }
    report = engine.monthly_usage(dataset_id, project=project)
    return {
        "used_bytes": report.used_bytes,
        "used_gb": report.used_gb,
        "used_display": report.used_display,
        "remaining_bytes": report.remaining_bytes,
        "remaining_gb": report.remaining_gb,
        "remaining_display": report.remaining_display,
        "used_pct": report.used_pct,
        "query_pct_of_remaining": None,
        "free_tier_bytes": report.free_tier_bytes,
        "error": report.error,
        "permission_denied": report.permission_denied,
    }


# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------

def run_query(project: str, sql: str) -> "pd.DataFrame":
    """Execute SQL and return a DataFrame."""
    return _data_engine(project).run(sql)


def create_scan_session(project: str, create_temp_table_sql: str) -> str:
    """
    Runs a `CREATE TEMP TABLE ... AS SELECT ...` statement with a BigQuery
    session enabled, waits for it to finish, and returns the session_id so
    later queries can read that temp table via run_query_in_session.
    """
    return _data_engine(project).create_scan_session(create_temp_table_sql)


def run_query_in_session(project: str, sql: str, session_id: str) -> "pd.DataFrame":
    """Runs a query against an existing BigQuery session (e.g. to read a
    TEMP TABLE created by create_scan_session) and returns a DataFrame."""
    return _data_engine(project).run_in_session(sql, session_id)


def run_combined_export(
    project: str,
    create_temp_sql: str,
    select_sqls: dict[str, str],
) -> dict[str, "pd.DataFrame"]:
    """
    Materializes the shared scan once (via a BigQuery session), then runs
    each labeled SELECT against it in that same session — e.g.
    {"binomial": df, "continuous": df} — billing the big scan only once.
    """
    session_id = create_scan_session(project, create_temp_sql)
    return {
        label: run_query_in_session(project, sql, session_id)
        for label, sql in select_sqls.items()
    }


def run_preview(project: str, sql: str, limit: int = 25) -> "pd.DataFrame":
    """
    Strips trailing semicolons, appends LIMIT, runs the query.
    Only valid for pure SELECT queries (not DDL/DML scripts).
    """
    clean = sql.rstrip().rstrip(";")
    last_line = clean.upper().rsplit("\n", 1)[-1]
    if "LIMIT" not in last_line:
        clean = clean + f"\nLIMIT {limit}"
    return run_query(project, clean)


# ---------------------------------------------------------------------------
# Auto-detect helpers
# ---------------------------------------------------------------------------
# All three sample only a short recent window rather than the full (possibly
# months-long) date range — what they're looking for (a variant string, a
# known KPI event, a custom event name) is stable over the course of an
# experiment, so scanning the whole range buys no extra accuracy, only extra
# cost. Each shows the bytes it actually scanned via dry_run, since these are
# real billable queries a user can click repeatedly without ever seeing a
# "Run full query"-style cost prompt otherwise.

def _sample_recent_window(start_date: str, end_date: str, days: int) -> tuple[str, str]:
    """Clamps to the last `days` day(s) ending at end_date, staying within
    [start_date, end_date]. The full range is left untouched for the actual
    export query — only auto-detect probes use this narrower window."""
    from datetime import datetime, timedelta
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_dt = max(
        end_dt - timedelta(days=days),
        datetime.strptime(start_date, "%Y-%m-%d"),
    )
    return start_dt.strftime("%Y-%m-%d"), end_date


def autodetect_variants(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    prefix: str,
) -> list[str]:
    from datetime import datetime
    from utility.sql_builder import build_autodetect_variants_query

    sample_start, sample_end = _sample_recent_window(start_date, end_date, days=1)

    sql = build_autodetect_variants_query(
        project, dataset, sample_start, sample_end, param_key, prefix
    )
    cost = dry_run(project, sql)
    st.caption(
        f"Auto-detect scanned the last day of your date range "
        f"({sample_start} → {sample_end}): "
        f"**{cost['display']}** — separate from your export query cost."
    )
    df = run_query(project, sql)
    if df.empty:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        if end_dt.date() >= datetime.now().date():
            st.warning(
                f"No variant strings found on {sample_start} → {sample_end}. "
                f"Your end date is today (or later) — BigQuery's GA4 export table "
                f"for today is usually not finalised until several hours after the "
                f"day ends, so it may not contain data yet. Try setting the end date "
                f"to yesterday or earlier and auto-detect again."
            )
        else:
            st.warning(
                f"No variant strings found on {sample_start} → {sample_end} "
                f"for param key '{param_key}' and experiment ID '{prefix}'. "
                f"Double-check the ID and param key, or widen the date range."
            )
        return []
    return df["variant_string"].tolist()


def autodetect_kpis(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> list[str]:
    from utility.sql_builder import build_autodetect_kpi_query

    sample_start, sample_end = _sample_recent_window(start_date, end_date, days=2)

    sql = build_autodetect_kpi_query(project, dataset, sample_start, sample_end)
    cost = dry_run(project, sql)
    st.caption(
        f"Auto-detect scanned the last 2 days of your date range "
        f"({sample_start} → {sample_end}): "
        f"**{cost['display']}** — separate from your export query cost."
    )
    df = run_query(project, sql)
    return df["event_name"].tolist() if not df.empty else []


def autodetect_event_names(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    limit: int = 100,
) -> list[str]:
    """
    Distinct event names, most frequent first — lets the event-filter UI
    offer a real pick-list instead of a blind free-text guess. Sampled over
    the last 2 days rather than the full date range: which event names exist
    at all doesn't meaningfully change day to day, and event_name is scanned
    across every row in range regardless of how narrow the actual condition
    ends up being, so this is the one auto-detect query size scales with
    range length the most.
    """
    from utility.sql_builder import build_autodetect_event_names_query

    sample_start, sample_end = _sample_recent_window(start_date, end_date, days=2)

    sql = build_autodetect_event_names_query(project, dataset, sample_start, sample_end, limit)
    cost = dry_run(project, sql)
    st.caption(
        f"Auto-detect scanned the last 2 days of your date range "
        f"({sample_start} → {sample_end}): "
        f"**{cost['display']}** — separate from your export query cost."
    )
    df = run_query(project, sql)
    return df["event_name"].tolist() if not df.empty else []


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def df_to_csv_bytes(df: "pd.DataFrame") -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def export_to_sheets(df: "pd.DataFrame", title: str = "BQ Export") -> str:
    """
    Creates a new Google Sheet and writes the DataFrame to it.
    Returns the spreadsheet URL.
    Requires drive.file scope — already requested in OAuth flow.
    Requires: pip install gspread gspread-dataframe
    """
    try:
        import gspread
        from gspread_dataframe import set_with_dataframe
        creds = get_credentials()
        gc = gspread.authorize(creds)
        sh = gc.create(title)
        ws = sh.get_worksheet(0)
        set_with_dataframe(ws, df)
        return sh.url
    except ImportError:
        st.error(
            "Sheets export requires `gspread` and `gspread-dataframe`. "
            "Add them to `requirements.txt`."
        )
        return ""
    except Exception as e:
        st.error(f"Sheets export failed: {e}")
        return ""
