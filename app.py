"""AgentLens AI — Complete SaaS Platform Entrypoint (Landing, Auth, Onboarding, and 7-Module Workspace)."""

from __future__ import annotations

import streamlit as st

from src.auth.service import AuthContext, AuthService
from src.config import AppSettings
from src.db.database import DatabaseConfigurationError, init_db, resolve_db_target, run_database_diagnostics
from src.db.repository import AgentLensRepository
from src.db.seed_demo import seed_demo_database
from src.external.ingest_server import ensure_ingest_server_running
from src.ui.assets import brand_logo_svg
from src.ui.pages import (
    auth_page,
    compare,
    dashboard,
    evaluations,
    landing,
    my_agents,
    onboarding,
    reports_page,
    settings as settings_page,
    traces,
)
from src.ui.styles import inject_styles


st.set_page_config(
    page_title="AgentLens AI — Build Better AI Agents. Trust Every Response.",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_auth_context(auth_service: AuthService) -> AuthContext | None:
    if st.session_state.get("demo_guest_active"):
        return AuthService.demo_context()
    raw_tok = st.session_state.get("session_token")
    if not raw_tok:
        return None
    ctx = auth_service.validate_session(raw_tok)
    if ctx is None:
        st.session_state.pop("session_token", None)
        st.session_state["auth_expired_notice"] = "Your session has expired. Please sign in again."
    return ctx


def _load_workspace_settings(repo: AgentLensRepository) -> AppSettings:
    ws_key = f"app_settings_{repo.workspace_id}"
    if ws_key not in st.session_state:
        s = AppSettings()
        prefs = repo.load_app_settings(repo.workspace_id)
        if prefs:
            s.apply_non_secret_dict(prefs)
        elif s.has_live_llm():
            s.demo_mode = False
        st.session_state[ws_key] = s
    return st.session_state[ws_key]


def _enter_demo_mode(auth_service: AuthService) -> None:
    seed_demo_database(auth_service.db_path, force_reset=False)
    st.session_state.pop("session_token", None)
    st.session_state["demo_guest_active"] = True
    st.session_state["nav_page"] = "Dashboard"
    st.rerun()


def _on_authenticated(ctx: AuthContext) -> None:
    st.session_state.pop("demo_guest_active", None)
    st.session_state["session_token"] = ctx.session_token
    st.session_state["nav_page"] = "Dashboard"
    st.rerun()


def _toggle_theme(app_settings: AppSettings | None = None, repo: AgentLensRepository | None = None) -> None:
    cur = st.session_state.get("theme_mode", "dark")
    nxt = "light" if cur == "dark" else "dark"
    st.session_state["theme_mode"] = nxt
    if app_settings is not None:
        app_settings.theme_mode = nxt
    if repo is not None and app_settings is not None:
        repo.save_app_settings(app_settings.to_non_secret_dict())


def _on_sidebar_theme_change(app_settings: AppSettings, repo: AgentLensRepository) -> None:
    chosen = st.session_state.get("sb_theme_radio", "Dark")
    mode = "light" if chosen == "Light" else "dark"
    st.session_state["theme_mode"] = mode
    app_settings.theme_mode = mode
    repo.save_app_settings(app_settings.to_non_secret_dict())


def main() -> None:
    base_settings = AppSettings()
    try:
        db_target = resolve_db_target(base_settings.resolve_db_target())
        init_db(db_target)
        auth_service = AuthService(db_target)
    except DatabaseConfigurationError as exc:
        inject_styles(st.session_state.get("theme_mode", "dark"))
        st.title("AgentLens AI — Database Configuration Required")
        st.error(str(exc))
        if getattr(exc, "diagnostics", None):
            st.caption("Parsed Connection Diagnostics (Credentials Hidden):")
            st.json(exc.diagnostics)
        diag_res = run_database_diagnostics()
        if diag_res.get("summary"):
            st.caption("Automated Connection Checks:")
            st.code("\n".join(diag_res["summary"]), language="text")
        st.markdown(
            """
            Configure `DATABASE_URL` in **Streamlit Community Cloud → Manage app → Settings → Secrets**
            or your local `.env` file using your Supabase PostgreSQL URI (replace `[YOUR-DATABASE-PASSWORD]`
            with your actual password and do **not** keep `[` `]` brackets around it):
            ```toml
            DATABASE_URL = "postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require"
            ```
            After saving, reboot the app.
            """
        )
        return

    try:
        ensure_ingest_server_running(db_target)
    except Exception:
        pass

    if "demo_seeded_once" not in st.session_state:
        seed_demo_database(db_target, force_reset=False)
        st.session_state["demo_seeded_once"] = True

    auth_ctx = _get_auth_context(auth_service)

    # Resolve workspace settings early so theme CSS injects accurately before rendering
    if auth_ctx is not None:
        repo = AgentLensRepository(db_target, workspace_id=auth_ctx.workspace_id)
        app_settings = _load_workspace_settings(repo)
        if "theme_mode" not in st.session_state:
            st.session_state["theme_mode"] = app_settings.theme_mode
    else:
        repo = None
        app_settings = None
        if "theme_mode" not in st.session_state:
            st.session_state["theme_mode"] = "dark"

    inject_styles(st.session_state.get("theme_mode", "dark"))

    # --- Unauthenticated Public Routes (Landing & Auth) ---
    if auth_ctx is None:
        if st.session_state.get("auth_expired_notice"):
            st.warning(st.session_state.pop("auth_expired_notice"))
        public_view = st.session_state.get("public_view", "landing")
        if public_view == "auth":
            auth_page.render(
                auth_service=auth_service,
                on_authenticated=_on_authenticated,
                on_enter_demo=lambda: _enter_demo_mode(auth_service),
            )
        else:
            landing.render(on_enter_demo=lambda: _enter_demo_mode(auth_service))
        return

    # --- Workspace-Scoped Repository & Settings ---
    assert repo is not None and app_settings is not None

    # --- First-Time Onboarding Wizard ---
    if not auth_ctx.is_demo and not auth_ctx.onboarding_completed:
        onboarding.render(auth_service, auth_ctx, repo, app_settings)
        return

    # --- Protected 7-Module SaaS Workspace ---
    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:0.4rem;">'
            f'{brand_logo_svg(30)}'
            f'<span style="font-size:1.15rem;font-weight:800;">AgentLens <span style="color:#3B82F6;">AI</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # User Profile & Workspace Selector
        st.caption(f"**{auth_ctx.full_name}** ({'Demo Guest' if auth_ctx.is_demo else auth_ctx.email})")
        if not auth_ctx.is_demo:
            workspaces = auth_service.list_user_workspaces(auth_ctx.user_id)
            if len(workspaces) > 1:
                ws_map = {w["name"]: w["id"] for w in workspaces}
                cur_idx = list(ws_map.values()).index(auth_ctx.workspace_id) if auth_ctx.workspace_id in ws_map.values() else 0
                chosen_ws = st.selectbox("Workspace", list(ws_map.keys()), index=cur_idx, key="sb_ws_sel")
                if ws_map[chosen_ws] != auth_ctx.workspace_id:
                    auth_service.switch_workspace(st.session_state.get("session_token"), ws_map[chosen_ws])
                    st.rerun()
            else:
                st.caption(f"Workspace: **{auth_ctx.workspace_name}**")
        else:
            st.caption(f"Workspace: **{auth_ctx.workspace_name}**")

        # Connection Status Pill
        if app_settings.demo_mode:
            st.markdown('<span class="mode-pill mode-demo">DEMO MODE</span>', unsafe_allow_html=True)
        else:
            provider, _, _, model = app_settings.get_active_llm_config()
            st.markdown(f'<span class="mode-pill mode-live">LIVE • {provider.upper()}</span>', unsafe_allow_html=True)
            st.caption(f"Model: `{model}`")

        st.divider()
        if "pending_nav_page" in st.session_state:
            st.session_state["nav_page"] = st.session_state.pop("pending_nav_page")
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "My Agents",
                "Evaluations",
                "Activity & Traces",
                "Experiments",
                "Reports",
                "Settings",
            ],
            key="nav_page",
        )

        st.divider()
        kpis = repo.get_kpis()
        st.caption(
            f"Executions: **{kpis['total_traces']}** | Agents: **{kpis['connected_agents']}**  \n"
            f"Langfuse v5: **{'Configured' if app_settings.has_langfuse() else 'Not Set'}**"
        )

        cur_theme = st.session_state.get("theme_mode", "dark")
        st.radio(
            "Appearance",
            ["Dark", "Light"],
            index=0 if cur_theme == "dark" else 1,
            horizontal=True,
            key="sb_theme_radio",
            on_change=_on_sidebar_theme_change,
            args=(app_settings, repo),
        )

        with st.expander("Help & Documentation", expanded=False):
            st.caption(
                "- **My Agents:** Test NVIDIA agents in Playground or connect External SDK/HTTP agents.\n"
                "- **Evaluations:** Score responses with 10 deterministic & DeepEval metrics.\n"
                "- **Activity & Traces:** Inspect span waterfalls and Langfuse delivery.\n"
                "- **Reports:** Export CSV, Markdown, and JSON reports."
            )

        if auth_ctx.is_demo:
            if st.button("Sign In / Create Account", key="sb_auth_cta", width="stretch"):
                st.session_state.pop("demo_guest_active", None)
                st.session_state["public_view"] = "auth"
                st.rerun()
        else:
            if st.button("Logout", key="sb_logout", width="stretch"):
                auth_service.logout_session(st.session_state.get("session_token"))
                st.session_state.pop("session_token", None)
                st.session_state["public_view"] = "landing"
                st.rerun()

    if page == "Dashboard":
        dashboard.render(repo, app_settings, auth_ctx)
    elif page == "My Agents":
        my_agents.render(repo, app_settings, auth_ctx)
    elif page == "Evaluations":
        evaluations.render(repo, app_settings)
    elif page == "Activity & Traces":
        traces.render(repo, app_settings)
    elif page == "Experiments":
        compare.render(repo, app_settings)
    elif page == "Reports":
        reports_page.render(repo, app_settings, auth_ctx)
    elif page == "Settings":
        settings_page.render(repo, app_settings, auth_service=auth_service, auth_ctx=auth_ctx)


if __name__ == "__main__":
    main()
