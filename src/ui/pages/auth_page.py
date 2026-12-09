"""Authentication pages: Sign In, Create Account, Password Reset, and Demo Access."""

from __future__ import annotations

import streamlit as st

from src.auth.service import AuthService
from src.db.seed_demo import provision_user_workspace


def render(auth_service: AuthService, on_authenticated, on_enter_demo) -> None:
    """Render Sign In / Sign Up / Forgot Password views."""
    top1, top2 = st.columns([3, 1])
    top1.markdown("## AgentLens AI — Workspace Access")
    if top2.button("← Back to Landing", key="auth_back_btn", width="stretch"):
        st.session_state["public_view"] = "landing"
        st.rerun()

    st.caption("Sign in to your isolated workspace, create a free account, or explore Demo Mode immediately.")

    default_tab = st.session_state.get("auth_tab", "signin")
    tab_labels = ["Sign In", "Get Started Free (Sign Up)", "Forgot / Reset Password"]
    default_idx = 1 if default_tab == "signup" else (2 if default_tab == "reset" else 0)

    mode = st.radio("Account Action", tab_labels, index=default_idx, horizontal=True, key="auth_mode_radio")

    col_form, col_side = st.columns([1.35, 1], gap="large")

    with col_form:
        if mode == "Sign In":
            with st.form("signin_form"):
                st.subheader("Sign In")
                email = st.text_input("Email Address", placeholder="you@company.com")
                password = st.text_input("Password", type="password")
                remember = st.checkbox("Remember me (30-day session)", value=False)
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
                if submitted:
                    ok, msg, ctx = auth_service.login_user(email, password, remember_me=remember)
                    if ok and ctx is not None:
                        provision_user_workspace(auth_service.db_path, ctx.workspace_id)
                        on_authenticated(ctx)
                    else:
                        st.error(msg)

        elif mode == "Get Started Free (Sign Up)":
            with st.form("signup_form"):
                st.subheader("Create Your Free Workspace")
                full_name = st.text_input("Full Name", placeholder="Alex Rivera")
                email = st.text_input("Work or Personal Email", placeholder="alex@company.com")
                ws_name = st.text_input("Workspace Name (Optional)", placeholder="My AI Agents")
                p1, p2 = st.columns(2)
                password = p1.text_input("Password (min 8 chars, letters + numbers)", type="password")
                confirm = p2.text_input("Confirm Password", type="password")
                terms = st.checkbox("I accept the Terms of Service and Privacy Policy")
                submitted = st.form_submit_button("Create Free Account", type="primary", width="stretch")
                if submitted:
                    ok, msg, ctx = auth_service.register_user(
                        full_name=full_name,
                        email=email,
                        password=password,
                        confirm_password=confirm,
                        terms_accepted=terms,
                        workspace_name=ws_name or None,
                    )
                    if ok and ctx is not None:
                        provision_user_workspace(auth_service.db_path, ctx.workspace_id)
                        st.success(msg)
                        on_authenticated(ctx)
                    else:
                        st.error(msg)

        else:
            st.subheader("Reset Your Password")
            with st.form("reset_req_form"):
                req_email = st.text_input("Registered Email Address", placeholder="you@company.com")
                req_sub = st.form_submit_button("Generate Reset Code")
                if req_sub:
                    ok, msg, code = auth_service.request_password_reset(req_email)
                    if ok and code:
                        st.success(msg)
                        st.info("Single-use reset code (local workspace mode):")
                        st.code(code, language="text")
                    else:
                        st.error(msg)

            with st.form("reset_complete_form"):
                c_email = st.text_input("Email Address")
                c_code = st.text_input("Reset Code")
                c_pw1 = st.text_input("New Password", type="password")
                c_pw2 = st.text_input("Confirm New Password", type="password")
                c_sub = st.form_submit_button("Update Password", type="primary")
                if c_sub:
                    ok, msg = auth_service.complete_password_reset(c_email, c_code, c_pw1, c_pw2)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    with col_side:
        st.markdown(
            """
            <div class="saas-card-accent">
              <h4>Try Demo Without Signing Up</h4>
              <p class="muted-text">
                Explore AgentLens AI immediately in a pre-populated Demo Workspace with
                sample traces, 26 benchmark cases, and local deterministic evaluations.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Try Demo Without Signing Up", type="secondary", key="auth_demo_btn", width="stretch"):
            on_enter_demo()

        st.markdown(
            """
            <div class="saas-card" style="margin-top:0.8rem;">
              <h5>Security Architecture</h5>
              <ul class="muted-text" style="font-size:0.86rem;">
                <li>Salted <code>scrypt</code> password hashing (never plaintext).</li>
                <li>Server-side expiring sessions with workspace isolation.</li>
                <li>API keys stay in <code>.env</code> or server memory only.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
