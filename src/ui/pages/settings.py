"""Settings & Integrations page: NVIDIA AI, Langfuse, DeepEval, General, Account, and Workspace controls."""

from __future__ import annotations

import streamlit as st

from src.auth.service import AuthContext, AuthService
from src.config import NVIDIA_CURATED_MODELS, AppSettings, mask_secret, sanitize_secret
from src.db.database import (
    check_database_connection,
    describe_database_target,
    mask_database_url,
    run_database_diagnostics,
)
from src.db.repository import AgentLensRepository
from src.db.seed_demo import provision_user_workspace, seed_demo_database
from src.evaluation.metrics import evaluate_single_trace
from src.observability.langfuse_client import LangfuseAdapter
from src.observability.nvidia_client import test_llm_connection


def render(
    repo: AgentLensRepository,
    settings: AppSettings,
    auth_service: AuthService | None = None,
    auth_ctx: AuthContext | None = None,
) -> None:
    st.title("Settings & Integrations")
    st.caption(
        "Configure NVIDIA Build AI, Langfuse v5 trace synchronization, DeepEval judge settings, and workspace preferences."
    )

    tab_nv, tab_lf, tab_de, tab_gen = st.tabs(
        ["NVIDIA AI", "Langfuse", "DeepEval", "General & Account"]
    )

    # --- TAB 1: NVIDIA AI ---
    with tab_nv:
        st.subheader("NVIDIA Build & Live LLM Provider")
        c1, c2 = st.columns(2)
        c1.metric("Active Provider", settings.llm_provider.upper())
        c2.metric("Credential Status", "Configured" if settings.has_live_llm() else "Missing API Key")

        providers = ["nvidia", "openai", "ollama", "custom_openai"]
        p_idx = providers.index(settings.llm_provider) if settings.llm_provider in providers else 0
        settings.llm_provider = st.selectbox(
            "LLM Provider",
            providers,
            index=p_idx,
            format_func=lambda p: {
                "nvidia": "NVIDIA Build API (OpenAI-compatible)",
                "openai": "OpenAI API",
                "ollama": "Ollama (Local OpenAI-compatible)",
                "custom_openai": "Custom OpenAI-compatible Endpoint",
            }[p],
            key="set_llm_provider",
        )

        if settings.llm_provider == "nvidia":
            n1, n2 = st.columns(2)
            settings.nvidia_base_url = n1.text_input(
                "NVIDIA Base URL", value=settings.nvidia_base_url, key="set_nv_url"
            )
            curated_ids = [m["model_id"] for m in NVIDIA_CURATED_MODELS]
            curated_labels = {m["model_id"]: f"{m['label']} ({m['model_id']})" for m in NVIDIA_CURATED_MODELS}
            model_opts = curated_ids + ["Custom..."]
            m_idx = curated_ids.index(settings.nvidia_model) if settings.nvidia_model in curated_ids else len(curated_ids)
            chosen_opt = n2.selectbox(
                "NVIDIA Model ID",
                model_opts,
                index=m_idx,
                format_func=lambda x: curated_labels.get(x, x),
                key="set_nv_model_sel",
            )
            if chosen_opt == "Custom...":
                settings.nvidia_model = st.text_input(
                    "Custom NVIDIA Model ID", value=settings.nvidia_model, key="set_nv_model_custom"
                )
            else:
                settings.nvidia_model = chosen_opt

            new_nv_key = st.text_input(
                f"NVIDIA API Key (Status: {mask_secret(settings.nvidia_api_key)})",
                value="",
                placeholder="Configured securely on server — leave blank to keep current key, or enter new key",
                type="password",
                key="set_nv_key",
            )
            if new_nv_key.strip():
                settings.nvidia_api_key = sanitize_secret(new_nv_key)
        elif settings.llm_provider == "openai":
            o1, o2 = st.columns(2)
            settings.openai_base_url = o1.text_input("OpenAI Base URL", value=settings.openai_base_url, key="set_oa_url")
            settings.openai_model = o2.text_input("OpenAI Model", value=settings.openai_model, key="set_oa_model")
            new_oa_key = st.text_input(
                f"OpenAI API Key (Status: {mask_secret(settings.openai_api_key)})",
                value="",
                placeholder="Enter new OpenAI API key to update",
                type="password",
                key="set_oa_key",
            )
            if new_oa_key.strip():
                settings.openai_api_key = sanitize_secret(new_oa_key)
        elif settings.llm_provider == "ollama":
            l1, l2 = st.columns(2)
            settings.ollama_base_url = l1.text_input("Ollama Base URL", value=settings.ollama_base_url, key="set_ol_url")
            settings.ollama_model = l2.text_input("Ollama Model", value=settings.ollama_model, key="set_ol_model")
        else:
            u1, u2 = st.columns(2)
            settings.custom_base_url = u1.text_input("Custom Base URL", value=settings.custom_base_url, key="set_cu_url")
            settings.custom_model = u2.text_input("Custom Model", value=settings.custom_model, key="set_cu_model")
            new_cu_key = st.text_input(
                f"Custom API Key (Status: {mask_secret(settings.custom_api_key)})",
                value="",
                placeholder="Enter new custom API key to update",
                type="password",
                key="set_cu_key",
            )
            if new_cu_key.strip():
                settings.custom_api_key = sanitize_secret(new_cu_key)

        with st.expander("Advanced Generation Defaults", expanded=False):
            g1, g2, g3, g4, g5 = st.columns(5)
            settings.gen.temperature = g1.number_input("Temp", 0.0, 2.0, float(settings.gen.temperature), 0.1, key="set_gen_temp")
            settings.gen.top_p = g2.number_input("Top-P", 0.1, 1.0, float(settings.gen.top_p), 0.05, key="set_gen_top_p")
            settings.gen.max_tokens = int(g3.number_input("Max Tokens", 128, 8192, int(settings.gen.max_tokens), 128, key="set_gen_max"))
            settings.gen.reasoning_effort = g4.selectbox(
                "Reasoning Effort",
                ["low", "medium", "high", "none"],
                index=["low", "medium", "high", "none"].index(
                    settings.gen.reasoning_effort if settings.gen.reasoning_effort in {"low", "medium", "high", "none"} else "low"
                ),
                key="set_gen_reason",
            )
            settings.gen.stream = g5.checkbox("Stream Default", value=bool(settings.gen.stream), key="set_gen_stream")

        t_col1, t_col2 = st.columns([2, 1])
        if t_col1.button("Test NVIDIA / LLM Connection & Live Inference", type="primary", key="set_test_llm"):
            if not settings.has_live_llm():
                st.warning("Provide the required API key / base URL / model first.")
            else:
                provider, base_url, api_key, model_name = settings.get_active_llm_config()
                with st.spinner(f"Testing {provider.upper()} ({model_name})..."):
                    ok, msg, details = test_llm_connection(
                        provider=provider,
                        base_url=base_url,
                        api_key=api_key,
                        model=model_name,
                        reasoning_effort=settings.gen.reasoning_effort,
                    )
                if ok:
                    st.success(msg)
                    st.json(details)
                else:
                    st.error(msg)
        if t_col2.button("Reload Secrets from Server", key="set_reload_secrets"):
            fresh = AppSettings()
            settings.nvidia_api_key = fresh.nvidia_api_key or settings.nvidia_api_key
            settings.openai_api_key = fresh.openai_api_key or settings.openai_api_key
            settings.langfuse_public_key = fresh.langfuse_public_key or settings.langfuse_public_key
            settings.langfuse_secret_key = fresh.langfuse_secret_key or settings.langfuse_secret_key
            if fresh.langfuse_base_url:
                settings.langfuse_base_url = fresh.langfuse_base_url
            st.success("Reloaded configured secrets from server environment / Streamlit Secrets.")
            st.rerun()

    # --- TAB 2: Langfuse ---
    with tab_lf:
        st.subheader("Langfuse v5 Observability & Trace Delivery")
        lc1, lc2, lc3 = st.columns(3)
        settings.langfuse_base_url = lc1.text_input("Langfuse Region / Base URL", value=settings.langfuse_base_url, key="set_lf_url")
        new_lf_pk = lc2.text_input(
            f"Public Key (Status: {mask_secret(settings.langfuse_public_key)})",
            value="",
            placeholder="Hidden — enter new Public Key to update",
            type="password",
            key="set_lf_pk",
        )
        if new_lf_pk.strip():
            settings.langfuse_public_key = sanitize_secret(new_lf_pk)
        new_lf_sk = lc3.text_input(
            f"Secret Key (Status: {mask_secret(settings.langfuse_secret_key)})",
            value="",
            placeholder="Hidden — enter new Secret Key to update",
            type="password",
            key="set_lf_sk",
        )
        if new_lf_sk.strip():
            settings.langfuse_secret_key = sanitize_secret(new_lf_sk)

        b1, b2 = st.columns(2)
        if b1.button("Test Langfuse Connection", type="primary", key="set_test_lf"):
            adapter = LangfuseAdapter(settings)
            ok, msg = adapter.test_connection()
            if ok:
                st.success(msg)
            else:
                st.error(msg)
        if b2.button("Synchronize Recent Langfuse Traces", key="set_pull_lf"):
            adapter = LangfuseAdapter(settings)
            pulled, msg = adapter.pull_recent_traces(limit=15)
            agents = repo.list_agents()
            if pulled and agents:
                for tr in pulled:
                    spans = tr.pop("spans", [])
                    tr["agent_id"] = agents[0]["id"]
                    repo.insert_trace(tr, spans)
                st.success(msg)
            else:
                st.warning(msg)

    # --- TAB 3: DeepEval ---
    with tab_de:
        st.subheader("DeepEval Thresholds & Judge Configuration")
        s1, s2, s3 = st.columns(3)
        settings.sla.min_faithfulness = s1.slider("Min Faithfulness", 0.1, 1.0, float(settings.sla.min_faithfulness), 0.05, key="sla_faith")
        settings.sla.min_answer_relevancy = s2.slider("Min Answer Relevancy", 0.1, 1.0, float(settings.sla.min_answer_relevancy), 0.05, key="sla_rel")
        settings.sla.max_latency_ms = float(
            s3.number_input("Max Latency SLA (ms)", 200, 30000, int(settings.sla.max_latency_ms), 100, key="sla_lat")
        )
        if st.button("Run Quick Evaluation Self-Test", key="set_de_test"):
            scores, judge_lbl = evaluate_single_trace(
                input_text="What is the Enterprise SLA?",
                actual_output="AgentLens Enterprise guarantees 99.95% monthly uptime.",
                expected_output="AgentLens Enterprise guarantees 99.95% monthly API uptime.",
                retrieval_context=["AgentLens Enterprise guarantees 99.95% monthly API uptime."],
                latency_ms=180.0,
                metric_names=["Faithfulness", "Answer Relevancy", "Citation Validation", "Latency SLA"],
                settings=settings,
                eval_mode="demo_local",
            )
            st.success(f"Self-test passed using `{judge_lbl}`.")
            st.json(scores)

    # --- TAB 4: General & Account ---
    with tab_gen:
        st.subheader("Runtime Mode & Workspace Preferences")
        mode_choice = st.radio(
            "Operating Mode",
            [
                "Demo Mode (PostgreSQL Workspace & Deterministic Evaluation)",
                "Live Mode (External NVIDIA / OpenAI / Ollama + Langfuse Cloud)",
            ],
            index=0 if settings.demo_mode else 1,
            key="set_mode_radio",
        )
        settings.demo_mode = mode_choice.startswith("Demo")

        theme_choice = st.radio(
            "Dashboard Appearance",
            ["Dark Mode (Matte Black & Deep Navy)", "Light Mode (Crisp Slate & White)"],
            index=0 if st.session_state.get("theme_mode", settings.theme_mode) == "dark" else 1,
            horizontal=True,
            key="set_theme_radio",
        )
        new_theme = "dark" if theme_choice.startswith("Dark") else "light"
        if new_theme != st.session_state.get("theme_mode", "dark"):
            settings.theme_mode = new_theme
            st.session_state["theme_mode"] = new_theme
            repo.save_app_settings(settings.to_non_secret_dict())
            st.rerun()

        if st.button("Save Workspace Preferences to Database", type="primary", key="set_save_prefs"):
            repo.save_app_settings(settings.to_non_secret_dict())
            st.success("Saved runtime mode, model preferences, and SLA thresholds (API secrets excluded).")

        if auth_service is not None and auth_ctx is not None:
            st.divider()
            st.subheader("Account & Workspace Settings")
            if auth_ctx.is_demo:
                st.info("You are in the shared Demo Workspace. Create a free account to manage personal workspaces.")
            else:
                with st.form("acct_profile_form"):
                    new_full = st.text_input("Full Name", value=auth_ctx.full_name)
                    ws_info = auth_service.get_workspace(auth_ctx.workspace_id) or {}
                    ret_days = int(st.number_input("Trace Retention (Days)", 7, 365, int(ws_info.get("retention_days", 90))))
                    if st.form_submit_button("Update Profile & Retention"):
                        if auth_service.update_profile(auth_ctx.user_id, new_full):
                            auth_ctx.full_name = new_full.strip()
                        auth_service.update_workspace_retention(auth_ctx.workspace_id, ret_days)
                        st.success("Updated profile and workspace data retention policy.")

                with st.expander("Create Additional Workspace", expanded=False):
                    with st.form("new_ws_form"):
                        new_ws_name = st.text_input("New Workspace Name", placeholder="Staging Evaluation Lab")
                        if st.form_submit_button("Create Workspace"):
                            ok, msg, ws_id = auth_service.create_workspace(auth_ctx.user_id, new_ws_name)
                            if ok and ws_id:
                                provision_user_workspace(auth_service.db_path, ws_id)
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

        with st.expander("Advanced: Database Connection & Demo Reset", expanded=False):
            target_val = str(settings.resolve_db_target())
            st.code(f"Database Target: {mask_database_url(target_val)}", language="text")
            safe_diag = describe_database_target(target_val)
            if safe_diag:
                st.caption(
                    f"Parsed Endpoint — scheme: `{safe_diag.get('scheme')}` | "
                    f"user: `{safe_diag.get('username')}` | "
                    f"host: `{safe_diag.get('hostname')}` | port: `{safe_diag.get('port')}` | "
                    f"sslmode: `{safe_diag.get('sslmode')}` | mode: `{safe_diag.get('pooler_mode')}`"
                )
            b_db1, b_db2 = st.columns(2)
            if b_db1.button("Test PostgreSQL Database Connection (SSL)", key="set_test_db"):
                ok_db, msg_db, det_db = check_database_connection(settings.resolve_db_target())
                if ok_db:
                    st.success(msg_db)
                    st.json(det_db)
                else:
                    st.error(msg_db)
            if b_db2.button("Run 9-Step Connection Diagnostics", key="set_diag_db"):
                diag_res = run_database_diagnostics(settings.resolve_db_target())
                if diag_res["ok"]:
                    st.success("All PostgreSQL diagnostic checks passed.")
                else:
                    st.error(f"{diag_res.get('exception_type', 'Error')}: {diag_res.get('error', '')}")
                st.code("\n".join(diag_res.get("summary", [])), language="text")
                st.json(diag_res.get("details", {}))
            st.caption(
                "Cloud Deployment Notes: Configure `DATABASE_URL`, `NVIDIA_API_KEY`, "
                "`LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_HOST` under Streamlit App Settings -> Secrets. "
                "User accounts, sessions, workspaces, and executions persist permanently in Supabase PostgreSQL."
            )
            if st.button("Reset & Reseed Demo Workspace Data", key="set_reset_db"):
                seed_demo_database(settings.resolve_db_target(), force_reset=True)
                st.success("Demo Workspace reset and reseeded cleanly.")
                st.rerun()
