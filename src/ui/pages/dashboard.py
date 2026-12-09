"""Dashboard page: Executive SaaS overview with 6 KPIs, quick actions, filtered analytics, and status."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.auth.service import AuthContext
from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.external.ingest_server import DEFAULT_INGEST_HOST, DEFAULT_INGEST_PORT, is_ingest_server_listening
from src.ui.assets import empty_state_svg
from src.ui.charts import (
    PLOTLY_CONFIG,
    plot_agent_performance,
    plot_eval_score_trends,
    plot_failure_distribution,
    plot_latency_by_agent,
    plot_model_usage,
    plot_trace_trends,
)


def _queue_nav(page_name: str, subpage: str | None = None) -> None:
    """Callback safe to update navigation before widgets instantiate on rerun."""
    st.session_state["pending_nav_page"] = page_name
    if subpage:
        st.session_state["pending_my_agents_subpage"] = subpage


def render(repo: AgentLensRepository, settings: AppSettings, auth_ctx: AuthContext) -> None:
    st.title("Dashboard")
    st.caption(
        f"Workspace: **{auth_ctx.workspace_name}** • "
        + (
            "Demo Mode active (labeled local & simulated benchmark records)"
            if settings.demo_mode
            else f"Live Mode ({settings.llm_provider.upper()})"
        )
    )

    if settings.demo_mode:
        st.info(
            "**Demo Mode Active:** Sample traces and local evaluations are clearly labeled as `demo`. "
            "Switch to Live Mode in **Settings** to run real NVIDIA inference and Langfuse Cloud sync."
        )

    # Quick Actions (using on_click callbacks so nav_page updates before sidebar widget creation)
    qa1, qa2, qa3, qa4 = st.columns(4)
    qa1.button(
        "+ Connect Agent",
        type="primary",
        key="dash_qa_connect",
        width="stretch",
        on_click=_queue_nav,
        args=("My Agents", "External Integrations"),
    )
    qa2.button(
        "Run Evaluation",
        key="dash_qa_eval",
        width="stretch",
        on_click=_queue_nav,
        args=("Evaluations", None),
    )
    qa3.button(
        "Open Playground",
        key="dash_qa_play",
        width="stretch",
        on_click=_queue_nav,
        args=("My Agents", "Agent Playground"),
    )
    qa4.button(
        "View Traces",
        key="dash_qa_traces",
        width="stretch",
        on_click=_queue_nav,
        args=("Activity & Traces", None),
    )

    # Filters (Date, Agent, Status)
    agents = repo.list_agents()
    agent_opts = {"All Agents": "All"} | {a["name"]: a["id"] for a in agents}
    f1, f2, f3, f4 = st.columns([1.8, 1.2, 1.2, 1.2])
    sel_agent = f1.selectbox("Filter by Agent", list(agent_opts.keys()), key="dash_f_agent")
    sel_status = f2.selectbox("Execution Status", ["All", "ok", "error"], key="dash_f_status")
    default_start = date.today() - timedelta(days=30)
    d_from = f3.date_input("From Date", value=default_start, key="dash_f_from")
    d_to = f4.date_input("To Date", value=date.today(), key="dash_f_to")

    d_from_s = d_from.isoformat() if d_from else None
    d_to_s = d_to.isoformat() if d_to else None
    ag_id = agent_opts[sel_agent]

    kpis = repo.get_kpis(agent_id=ag_id, date_from=d_from_s, date_to=d_to_s)
    traces = repo.list_traces(
        agent_id=ag_id,
        status=sel_status,
        date_from=d_from_s,
        date_to=d_to_s,
        limit=400,
    )
    runs = repo.list_eval_runs(agent_id=ag_id)
    agent_summary = repo.get_agent_summary()

    # 6 Required Top-Level Metric Cards
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Executions", f"{kpis['total_traces']:,}")
    m2.metric("Successful Executions", f"{kpis['success_traces']:,}", delta=f"{kpis['error_traces']} failed", delta_color="inverse")
    m3.metric("Success Rate", f"{kpis['success_rate']:.1%}")
    m4.metric("Avg Quality Score", f"{kpis['avg_eval_score']:.2f}", delta=f"{kpis['total_runs']} eval runs")
    m5.metric("Avg Latency", f"{kpis['avg_latency_ms']:.0f} ms", delta=f"P95: {kpis['p95_latency_ms']:.0f} ms")
    m6.metric("Connected Agents", f"{kpis['connected_agents']}", delta=f"{kpis['total_agents']} total")

    if not traces and not runs:
        st.markdown(empty_state_svg("no_traces"), unsafe_allow_html=True)
    else:
        tab_exec, tab_qual = st.tabs(["Execution & Latency Analytics", "Quality & Reliability Analytics"])
        with tab_exec:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_trace_trends(traces), width="stretch", config=PLOTLY_CONFIG)
            with c2:
                st.plotly_chart(plot_latency_by_agent(traces), width="stretch", config=PLOTLY_CONFIG)
            st.plotly_chart(plot_model_usage(traces), width="stretch", config=PLOTLY_CONFIG)

        with tab_qual:
            q1, q2 = st.columns(2)
            with q1:
                st.plotly_chart(plot_eval_score_trends(runs), width="stretch", config=PLOTLY_CONFIG)
            with q2:
                st.plotly_chart(plot_agent_performance(agent_summary), width="stretch", config=PLOTLY_CONFIG)
            st.plotly_chart(plot_failure_distribution(traces), width="stretch", config=PLOTLY_CONFIG)

    # Lower Operational Panels
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Recently Executed Agents")
        executed = [a for a in agent_summary if int(a.get("trace_count", 0)) > 0]
        if executed:
            df_ex = pd.DataFrame(executed[:6])[
                ["name", "agent_type", "model", "trace_count", "avg_latency_ms", "last_execution_at"]
            ].copy()
            df_ex.columns = ["Agent", "Type", "Model", "Runs", "Avg ms", "Last Execution"]
            st.dataframe(df_ex, width="stretch", hide_index=True)
        else:
            st.info("No agents executed in this workspace yet.")

        st.subheader("Recent Errors")
        err_traces = [t for t in traces if t.get("status") == "error"]
        if err_traces:
            df_err = pd.DataFrame(err_traces[:5])[
                ["id", "agent_name", "started_at", "output_text"]
            ].copy()
            df_err.columns = ["Trace ID", "Agent", "Timestamp", "Error Details"]
            st.dataframe(df_err, width="stretch", hide_index=True)
        else:
            st.success("No failed executions recorded in the selected window.")

    with col_b:
        st.subheader("Recent Evaluations")
        if runs:
            df_r = pd.DataFrame(runs[:5])[
                ["name", "agent_name", "pass_rate", "avg_score", "eval_mode", "created_at"]
            ].copy()
            df_r.columns = ["Run", "Agent", "Pass Rate", "Avg Score", "Engine", "Date"]
            st.dataframe(
                df_r,
                width="stretch",
                hide_index=True,
                column_config={
                    "Pass Rate": st.column_config.NumberColumn(format="%.0%"),
                    "Avg Score": st.column_config.NumberColumn(format="%.2f"),
                },
            )
        else:
            st.info("No evaluation runs yet. Click 'Run Evaluation' above to start.")

        st.subheader("Latest Traces & Integration Status")
        if traces:
            df_lt = pd.DataFrame(traces[:5])[
                ["id", "environment", "agent_name", "status", "latency_ms", "langfuse_synced"]
            ].copy()
            df_lt.columns = ["Trace ID", "Origin", "Agent", "Status", "ms", "Langfuse"]
            st.dataframe(df_lt, width="stretch", hide_index=True)

        ingest_ok = is_ingest_server_listening(DEFAULT_INGEST_HOST, DEFAULT_INGEST_PORT)
        i1, i2, i3 = st.columns(3)
        i1.metric("NVIDIA Live", "Ready" if (not settings.demo_mode and settings.has_live_llm()) else "Demo Mode")
        i2.metric("Langfuse v5", "Configured" if settings.has_langfuse() else "Not Set")
        i3.metric("External API", "Online" if ingest_ok else "Standby")
