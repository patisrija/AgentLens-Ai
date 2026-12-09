"""First-time user guided onboarding wizard (3 steps)."""

from __future__ import annotations

import streamlit as st

from src.auth.service import AuthContext, AuthService
from src.config import NVIDIA_DEFAULT_MODEL, AppSettings, mask_secret, sanitize_secret
from src.db.repository import AgentLensRepository
from src.evaluation.metrics import evaluate_single_trace
from src.observability.demo_agents import run_demo_agent, run_live_agent
from src.observability.nvidia_client import test_llm_connection
from src.observability.tracer import AgentTracer
from src.ui.assets import onboarding_svg


def render(
    auth_service: AuthService,
    auth_ctx: AuthContext,
    repo: AgentLensRepository,
    settings: AppSettings,
) -> None:
    """Render the 3-step onboarding experience for newly registered users."""
    st.title("Welcome to AgentLens AI. Let's evaluate your first AI agent.")
    st.caption(f"Signed in as **{auth_ctx.full_name}** • Workspace: **{auth_ctx.workspace_name}**")
    st.markdown(onboarding_svg(), unsafe_allow_html=True)

    step = int(auth_ctx.onboarding_step or 1)
    st.progress(min(1.0, step / 3.0), text=f"Onboarding Progress: Step {step} of 3")

    # Skip shortcut
    _, skip_col = st.columns([4, 1])
    if skip_col.button("Skip to Dashboard →", key="ob_skip"):
        auth_service.update_onboarding_progress(auth_ctx.user_id, 3, completed=True)
        auth_ctx.onboarding_completed = True
        st.rerun()

    # --- STEP 1: Connect an AI Provider ---
    with st.container():
        st.markdown("### Step 1 — Connect an AI Provider")
        prov_choice = st.radio(
            "Choose how you want to run your first agent",
            ["Demo Mode (No API Key Required)", "NVIDIA Build API", "OpenAI", "Ollama (Local)"],
            index=1 if settings.has_live_llm() and settings.llm_provider == "nvidia" else 0,
            horizontal=True,
            key="ob_provider_choice",
        )

        if prov_choice.startswith("Demo"):
            settings.demo_mode = True
            st.success("Demo Mode selected — ready to run locally with zero API keys.")
        elif prov_choice == "NVIDIA Build API":
            settings.demo_mode = False
            settings.llm_provider = "nvidia"
            c1, c2 = st.columns(2)
            settings.nvidia_model = c1.text_input("NVIDIA Model ID", value=settings.nvidia_model or NVIDIA_DEFAULT_MODEL, key="ob_nv_model")
            new_nv_key = c2.text_input(
                f"NVIDIA API Key ({mask_secret(settings.nvidia_api_key)})",
                value="",
                placeholder="Hidden — enter new key only to override",
                type="password",
                key="ob_nv_key",
            )
            if new_nv_key.strip():
                settings.nvidia_api_key = sanitize_secret(new_nv_key)
            if st.button("Test NVIDIA Connection", key="ob_test_nv"):
                ok, msg, det = test_llm_connection(
                    provider="nvidia",
                    base_url=settings.nvidia_base_url,
                    api_key=settings.nvidia_api_key,
                    model=settings.nvidia_model,
                    reasoning_effort=settings.gen.reasoning_effort,
                )
                if ok:
                    st.success(f"{msg} Reply: `{det.get('response')}`")
                    auth_service.update_onboarding_progress(auth_ctx.user_id, max(step, 2), False)
                    auth_ctx.onboarding_step = max(step, 2)
                else:
                    st.error(msg)
        elif prov_choice == "OpenAI":
            settings.demo_mode = False
            settings.llm_provider = "openai"
            c1, c2 = st.columns(2)
            settings.openai_model = c1.text_input("OpenAI Model", value=settings.openai_model, key="ob_oa_model")
            new_oa_key = c2.text_input(
                f"OpenAI API Key ({mask_secret(settings.openai_api_key)})",
                value="",
                placeholder="Hidden — enter new key only to override",
                type="password",
                key="ob_oa_key",
            )
            if new_oa_key.strip():
                settings.openai_api_key = sanitize_secret(new_oa_key)
            if st.button("Test OpenAI Connection", key="ob_test_oa"):
                ok, msg, _ = test_llm_connection(
                    provider="openai",
                    base_url=settings.openai_base_url,
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                    reasoning_effort="none",
                )
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        else:
            settings.demo_mode = False
            settings.llm_provider = "ollama"
            c1, c2 = st.columns(2)
            settings.ollama_base_url = c1.text_input("Ollama Base URL", value=settings.ollama_base_url, key="ob_ol_url")
            settings.ollama_model = c2.text_input("Ollama Model", value=settings.ollama_model, key="ob_ol_model")
            if st.button("Test Ollama Connection", key="ob_test_ol"):
                ok, msg, _ = test_llm_connection(
                    provider="ollama",
                    base_url=settings.ollama_base_url,
                    api_key="ollama",
                    model=settings.ollama_model,
                    reasoning_effort="none",
                )
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    st.divider()

    # --- STEP 2: Connect or Create an Agent ---
    st.markdown("### Step 2 — Connect or Create an Agent")
    agents = repo.list_agents(include_external=False)
    ag_option = st.radio(
        "Choose your agent setup",
        ["Use Built-in Starter Agent Profile", "Register a New Custom Agent Profile"],
        horizontal=True,
        key="ob_ag_mode",
    )
    selected_agent = agents[0] if agents else None
    if ag_option == "Use Built-in Starter Agent Profile" and agents:
        ag_map = {f"{a['name']} — {a['description']}": a for a in agents}
        chosen_lbl = st.selectbox("Select Starter Agent", list(ag_map.keys()), key="ob_starter_ag")
        selected_agent = ag_map[chosen_lbl]
    else:
        with st.form("ob_new_agent_form"):
            na1, na2 = st.columns(2)
            new_name = na1.text_input("Agent Name", placeholder="My First Support Agent")
            new_type = na2.selectbox("Agent Type", ["rag", "support", "research", "coding", "custom"])
            new_desc = st.text_input("Description", value="Custom workspace AI agent")
            if st.form_submit_button("Create Agent Profile"):
                if new_name.strip():
                    import re
                    slug = f"{auth_ctx.workspace_id}_{re.sub(r'[^a-zA-Z0-9]+', '_', new_name.strip().lower())}"
                    repo.upsert_agent(
                        agent_id=slug,
                        name=new_name.strip(),
                        description=new_desc.strip(),
                        model=settings.nvidia_model if not settings.demo_mode else "demo-rag-reasoner",
                        prompt_version="v1.0",
                        agent_type=new_type,
                        provider=settings.llm_provider if not settings.demo_mode else "demo",
                    )
                    auth_service.update_onboarding_progress(auth_ctx.user_id, 3, False)
                    auth_ctx.onboarding_step = 3
                    st.success(f"Created agent `{new_name.strip()}`.")
                    st.rerun()

    st.divider()

    # --- STEP 3: Run Your First Evaluation ---
    st.markdown("### Step 3 — Run Your First Evaluation")
    ob_prompt = st.text_input(
        "Enter a test prompt",
        value="What is the refund policy for Annual Pro subscriptions?",
        key="ob_test_prompt",
    )
    if st.button("Execute Agent & Run First Evaluation", type="primary", key="ob_run_first_eval"):
        if not selected_agent:
            st.error("Please select or create an agent first.")
        else:
            tracer = AgentTracer(repo, settings)
            with st.spinner("Running agent and scoring response..."):
                if not settings.demo_mode and settings.has_live_llm():
                    res = run_live_agent(
                        tracer=tracer,
                        settings=settings,
                        agent=selected_agent,
                        query=ob_prompt.strip(),
                        stream=False,
                        session_id="onboarding",
                    )
                else:
                    res = run_demo_agent(
                        tracer=tracer,
                        agent=selected_agent,
                        query=ob_prompt.strip(),
                        source="playground",
                        session_id="onboarding",
                    )
                scores, judge_lbl = evaluate_single_trace(
                    input_text=ob_prompt.strip(),
                    actual_output=res.output_text,
                    expected_output="",
                    retrieval_context=res.retrieval_context,
                    latency_ms=res.latency_ms,
                    metric_names=["Faithfulness", "Answer Relevancy", "Safety", "Latency SLA"],
                    settings=settings,
                    eval_mode="demo_local",
                )
            st.session_state["ob_first_res"] = (res, scores, judge_lbl)
            auth_service.update_onboarding_progress(auth_ctx.user_id, 3, False)
            auth_ctx.onboarding_step = 3

    if "ob_first_res" in st.session_state:
        res, scores, judge_lbl = st.session_state["ob_first_res"]
        if res.status == "ok":
            st.success(f"First trace captured (`{res.trace_id}`, {res.latency_ms:.0f} ms)")
            st.info(res.output_text)
        else:
            st.error(res.output_text)
        import pandas as pd
        st.dataframe(pd.DataFrame(scores), width="stretch", hide_index=True)

        if st.button("Finish Onboarding & Open Dashboard →", type="primary", key="ob_finish_btn"):
            repo.save_app_settings(settings.to_non_secret_dict())
            auth_service.update_onboarding_progress(auth_ctx.user_id, 3, completed=True)
            auth_ctx.onboarding_completed = True
            st.rerun()
