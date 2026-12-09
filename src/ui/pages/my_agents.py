"""My Agents page: Built-in & External Agent Management, Details Drill-Down, Playground, and External SDK/HTTP."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.auth.service import AuthContext
from src.config import NVIDIA_DEFAULT_MODEL, AppSettings
from src.db.repository import AgentLensRepository
from src.ui.assets import empty_state_svg
from src.ui.pages import external_agents, playground


def render(repo: AgentLensRepository, settings: AppSettings, auth_ctx: AuthContext) -> None:
    st.title("My Agents")
    st.caption(
        "Manage built-in NVIDIA-powered agent profiles and external SDK/HTTP agents, inspect per-agent "
        "execution & evaluation histories, or test responses live in the Playground."
    )

    sub_options = [
        "All Agents & Details",
        "Agent Playground",
        "External Integrations",
        "Create Built-in Agent",
    ]
    if "pending_my_agents_subpage" in st.session_state:
        target_sub = st.session_state.pop("pending_my_agents_subpage")
        if target_sub in sub_options:
            st.session_state["my_agents_subpage"] = target_sub

    active_sub = st.radio(
        "Section",
        sub_options,
        horizontal=True,
        label_visibility="collapsed",
        key="my_agents_subpage",
    )
    st.divider()

    if active_sub == "All Agents & Details":
        summary = repo.get_agent_summary()
        if not summary:
            st.markdown(empty_state_svg("no_agents"), unsafe_allow_html=True)
        else:
            builtin = [a for a in summary if not a.get("is_external")]
            external = [a for a in summary if a.get("is_external")]

            c1, c2, c3 = st.columns(3)
            c1.metric("Built-in Agent Profiles", len(builtin))
            c2.metric("External Connected Agents", sum(1 for a in external if a.get("connection_status") == "connected"), delta=f"{len(external)} registered")
            c3.metric("Total Agent Executions", sum(int(a.get("trace_count", 0)) for a in summary))

            st.subheader("Built-in Agent Profiles")
            if builtin:
                df_b = pd.DataFrame(builtin)[
                    ["id", "name", "agent_type", "provider", "model", "prompt_version", "trace_count", "avg_latency_ms", "last_execution_at"]
                ].copy()
                df_b.columns = ["Agent ID", "Name", "Type", "Provider", "Model", "Prompt", "Executions", "Avg ms", "Last Execution"]
                st.dataframe(df_b, width="stretch", hide_index=True)
            else:
                st.info("No built-in agent profiles yet. Create one in the 'Create Built-in Agent' tab.")

            st.subheader("External Agents (Separate from Built-in Profiles)")
            if external:
                df_e = pd.DataFrame(external)[
                    ["id", "name", "agent_type", "model", "connection_status", "trace_count", "avg_latency_ms", "last_seen_at"]
                ].copy()
                df_e.columns = ["Agent ID", "Name", "Type", "Model Label", "Status", "Executions", "Avg ms", "Last Execution"]
                st.dataframe(df_e, width="stretch", hide_index=True)
            else:
                st.info("No external agents registered yet. Open the 'External Integrations' tab to connect one.")

            st.divider()
            st.subheader("Agent Details & History")
            sel_map = {
                f"{a['name']} ({'External' if a.get('is_external') else 'Built-in'} | {a['id']})": a
                for a in summary
            }
            sel_lbl = st.selectbox("Select Agent to Inspect or Edit", list(sel_map.keys()), key="ma_detail_sel")
            ag = sel_map[sel_lbl]

            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Agent Type", ag["agent_type"])
            d2.metric("Origin", "External" if ag.get("is_external") else "Built-in")
            d3.metric("Provider", ag.get("provider", "demo").upper())
            d4.metric("Model", ag["model"])
            d5.metric("Created", str(ag["created_at"])[:10])

            # Edit / Delete Agent
            with st.expander("Edit or Delete Agent", expanded=False):
                with st.form(f"edit_ag_{ag['id']}"):
                    ec1, ec2 = st.columns(2)
                    ed_name = ec1.text_input("Name", value=ag["name"])
                    ed_type = ec2.selectbox(
                        "Agent Type",
                        ["rag", "analyst", "triage", "support", "research", "coding", "tool_use", "multi_agent", "workflow", "custom"],
                        index=0 if ag["agent_type"] not in ["rag", "analyst", "triage", "support", "research", "coding", "tool_use", "multi_agent", "workflow", "custom"] else ["rag", "analyst", "triage", "support", "research", "coding", "tool_use", "multi_agent", "workflow", "custom"].index(ag["agent_type"]),
                    )
                    ec3, ec4 = st.columns(2)
                    ed_model = ec3.text_input("Model", value=ag["model"])
                    ed_prompt = ec4.text_input("Prompt Version", value=ag.get("prompt_version", "v1.0"))
                    ed_desc = st.text_area("Description", value=ag.get("description", ""), height=70)
                    b_save, b_del = st.columns([2, 1])
                    if b_save.form_submit_button("Save Agent Changes", type="primary"):
                        repo.update_agent(
                            agent_id=ag["id"],
                            name=ed_name.strip() or ag["name"],
                            description=ed_desc.strip(),
                            agent_type=ed_type,
                            model=ed_model.strip() or ag["model"],
                            provider=ag.get("provider", "demo"),
                            prompt_version=ed_prompt.strip() or "v1.0",
                            endpoint_url=ag.get("endpoint_url", ""),
                        )
                        st.success("Agent updated.")
                        st.rerun()
                if st.button("Delete This Agent", key=f"del_ag_{ag['id']}"):
                    repo.delete_agent(ag["id"])
                    st.success(f"Deleted agent `{ag['name']}`.")
                    st.rerun()

            h1, h2 = st.columns(2)
            with h1:
                st.markdown("**Execution History**")
                ag_traces = repo.list_traces(agent_id=ag["id"], limit=50)
                if ag_traces:
                    df_at = pd.DataFrame(ag_traces)[["id", "status", "latency_ms", "total_tokens", "started_at", "input_text"]]
                    st.dataframe(df_at, width="stretch", hide_index=True, height=230)
                else:
                    st.info("No executions recorded for this agent yet.")
            with h2:
                st.markdown("**Evaluation History**")
                ag_runs = repo.list_eval_runs(agent_id=ag["id"])
                if ag_runs:
                    df_ar = pd.DataFrame(ag_runs)[["id", "name", "pass_rate", "avg_score", "created_at"]]
                    st.dataframe(df_ar, width="stretch", hide_index=True, height=230)
                else:
                    st.info("No batch evaluations recorded for this agent yet.")

    elif active_sub == "Agent Playground":
        playground.render(repo, settings)

    elif active_sub == "External Integrations":
        external_agents.render(repo, settings)

    elif active_sub == "Create Built-in Agent":
        st.subheader("Create Built-in Agent Profile")
        st.caption("Register a new built-in agent profile (NVIDIA Build, OpenAI, Ollama, LangChain/RAG, or Demo).")
        with st.form("create_builtin_ag_form"):
            c1, c2 = st.columns(2)
            name = c1.text_input("Agent Name", placeholder="Research Synthesis Agent")
            ag_type = c2.selectbox(
                "Agent Type",
                ["rag", "support", "research", "coding", "analyst", "langchain", "custom"],
            )
            c3, c4, c5 = st.columns(3)
            provider = c3.selectbox("Provider", ["nvidia", "openai", "ollama", "demo"])
            default_mod = (
                NVIDIA_DEFAULT_MODEL
                if provider == "nvidia"
                else ("gpt-4o-mini" if provider == "openai" else ("llama3.1" if provider == "ollama" else "demo-rag-reasoner"))
            )
            model_id = c4.text_input("Model ID", value=default_mod)
            p_ver = c5.text_input("Prompt Version", value="v1.0")
            desc = st.text_area("Description", placeholder="What does this agent do?")
            if st.form_submit_button("Create Agent Profile", type="primary"):
                if not name.strip():
                    st.error("Agent Name is required.")
                else:
                    slug = f"{auth_ctx.workspace_id}_{re.sub(r'[^a-zA-Z0-9]+', '_', name.strip().lower()).strip('_')}"
                    if repo.get_agent(slug) is not None:
                        st.error("An agent with this identifier already exists in your workspace.")
                    else:
                        repo.upsert_agent(
                            agent_id=slug,
                            name=name.strip(),
                            description=desc.strip(),
                            model=model_id.strip() or default_mod,
                            prompt_version=p_ver.strip() or "v1.0",
                            agent_type=ag_type,
                            provider=provider,
                        )
                        st.success(f"Created built-in agent `{name.strip()}` (`{slug}`).")
                        st.rerun()
