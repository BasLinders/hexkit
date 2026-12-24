"""GCP OAuth client credentials and Google sign-in."""

from __future__ import annotations

import base64
import json
from typing import Optional

import streamlit as st

from utility.bq_client import (
    exchange_code_for_credentials,
    get_auth_url,
    get_redirect_uri,
    is_authenticated,
    sign_out,
)


def render_gcp_credentials_gate(page_path: str = "", extra_state: Optional[dict] = None) -> bool:
    """
    Renders the GCP OAuth client id/secret entry (skipped once already set)
    and the Google sign-in panel. Handles the OAuth callback itself, restoring
    the client id/secret from the encoded `state` param since session state
    does not survive the redirect on Streamlit Cloud.

    `page_path` identifies the calling page (e.g. "data_export", "automation")
    so the sign-in flow round-trips through that page's own redirect URI
    instead of a single shared one.

    `extra_state` is an optional dict of additional session_state keys/values
    to carry across that same redirect discontinuity — e.g. an admin-gated
    page passing {"admin_authenticated": True} so the fresh post-redirect
    session doesn't look logged out of the admin gate. Restored by
    exchange_code_for_credentials before this returns.

    Returns True once the session is fully authenticated and ready to proceed.
    Callers should `st.stop()` when this returns False.
    """
    _handle_oauth_callback()

    _render_credentials_entry(page_path)

    if not st.session_state.get("gcp_client_id"):
        return False

    st.divider()
    return render_auth_panel(page_path, extra_state)


def _handle_oauth_callback() -> None:
    """On Google's redirect back, restore the client id/secret from `state` and
    exchange the code for credentials."""
    params = st.query_params
    if "code" in params and not is_authenticated():
        try:
            state = params.get("state", "")
            if state:
                padding = 4 - len(state) % 4
                padded = state + ("=" * (padding % 4))
                state_data = json.loads(base64.urlsafe_b64decode(padded).decode())
                st.session_state.gcp_client_id     = state_data.get("client_id", "")
                st.session_state.gcp_client_secret = state_data.get("client_secret", "")
            exchange_code_for_credentials(params["code"], state)
            st.query_params.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Authentication failed: {e}")


def _render_credentials_entry(page_path: str) -> None:
    """The connected status, or the form to enter the OAuth client id and secret."""
    st.subheader("GCP credentials")

    if is_authenticated():
        st.success("✓ GCP credentials connected", icon="🔑")
    else:
        st.caption(
            "Enter your own GCP OAuth client credentials. "
            "Create one at [console.cloud.google.com](https://console.cloud.google.com) under "
            "APIs & Services → Credentials → OAuth 2.0 Client IDs. "
            f"Add `{get_redirect_uri(page_path)}` as an authorised redirect URI."
        )
        creds_set = bool(
            st.session_state.get("gcp_client_id") and st.session_state.get("gcp_client_secret")
        )
        with st.expander("🔑 Enter credentials", expanded=not creds_set):
            client_id = st.text_input(
                "Client ID",
                value=st.session_state.get("gcp_client_id", ""),
                placeholder="123456789-abc...apps.googleusercontent.com",
                key="gcp_client_id_input",
            )
            client_secret = st.text_input(
                "Client secret",
                value=st.session_state.get("gcp_client_secret", ""),
                type="password",
                key="gcp_client_secret_input",
            )
            if st.button("Save credentials", key="gcp_creds_save_btn"):
                if client_id and client_secret:
                    st.session_state.gcp_client_id     = client_id
                    st.session_state.gcp_client_secret = client_secret
                    st.session_state.pop("bq_token", None)
                    st.rerun()
                else:
                    st.warning("Both Client ID and Client secret are required.")


def render_auth_panel(page_path: str = "", extra_state: Optional[dict] = None) -> bool:
    """
    Renders sign-in/sign-out. Returns True if authenticated.
    The OAuth callback itself is handled by render_gcp_credentials_gate()
    before this is called — this only renders the button/status.
    """
    client_id     = st.session_state.get("gcp_client_id", "")
    client_secret = st.session_state.get("gcp_client_secret", "")

    if is_authenticated():
        col1, col2 = st.columns([4, 1])
        with col1:
            st.success("✓ Connected to Google")
        with col2:
            if st.button("Sign out", use_container_width=True):
                sign_out()
                st.rerun()
        return True
    else:
        st.info(
            "Sign in with your Google account to access BigQuery. "
            "You'll be taken to Google in a new tab — after signing in, "
            "continue in that tab."
        )
        auth_url = get_auth_url(client_id, client_secret, page_path, extra_state)
        st.link_button(
            "🔐 Sign in with Google",
            auth_url,
            use_container_width=True,
            type="primary",
        )
        return False
