"""Overview page: Executive observability KPIs, Demo vs Live telemetry, trends, and alerts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.ui.charts import (
    PLOTLY_CONFIG,
    plot_category_breakdown,
    plot_eval_metric_bars,
    plot_latency_by_agent,
    plot_token_cost_by_agent,
    plot_trace_trends,
)
from src.ui.reports import traces_to_csv


def render(repo: AgentLensRepository, settings: AppSettings) -> None:
    st.title("AgentLens AI — Observability Overview")
    st.caption(
        "Real-time execution telemetry, DeepEval benchmark quality, latency SLAs, and Langfuse sync visibility."
    )

    agents = repo.list_agents()
    agent_options = {"All Agents": "All"} | {a["name"]: a["id"] for a in agents}
    f1, f2 = st.columns([2, 1.5])
    selected_label = f1.selectbox("Scope by Agent", list(agent_options.keys()), key="ov_agent_scope")
    env_filter = f2.selectbox("Environment Scope", ["All", "live", "external", "demo"], key="ov_env_scope")
    selected_agent_id = agent_options[selected_label]

    kpis = repo.get_kpis(selected_agent_id, environment=env_filter)
    traces = repo.list_traces(agent_id=selected_agent_id, environment=env_filter, limit=500)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Total Executions",
        f"{kpis['total_traces']:,}",
        delta=f"Live: {kpis['live_traces']} | Ext: {kpis['external_traces']} | Demo: {kpis['demo_traces']}",
    )
    c2.metric(
        "Success Rate",
        f"{kpis['success_rate']:.1%}",
        delta=f"{kpis['success_traces']} ok / {kpis['error_traces']} failed",
    )
    c3.metric(
        "Avg Latency",
        f"{kpis['avg_latency_ms']:.0f} ms",
        delta=f"P95: {kpis['p95_latency_ms']:.0f} ms",
    )
    cost_label = (
        f"${kpis['total_cost_usd']:.4f} (verified)"
        if kpis["cost_verified_count"] > 0
        else "N/A (unpriced)"
    )
    c4.metric("Total Tokens", f"{kpis['total_tokens']:,}", delta=cost_label)
    c5.metric(
        "Eval Score / Pass",
        f"{kpis['avg_eval_score']:.2f} ({kpis['avg_pass_rate']:.0%})",
        delta=f"Langfuse Synced: {kpis['langfuse_synced_traces']}",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_trace_trends(traces), width="stretch", config=PLOTLY_CONFIG)
    with col_right:
        st.plotly_chart(plot_latency_by_agent(traces), width="stretch", config=PLOTLY_CONFIG)

    st.subheader("Recent Execution Activity")
    if traces:
        recent_df = pd.DataFrame(traces[:12])[
            [
                "id",
                "environment",
                "agent_name",
                "agent_model",
                "status",
                "latency_ms",
                "total_tokens",
                "langfuse_synced",
                "started_at",
                "input_text",
            ]
        ].copy()
        recent_df.columns = [
            "Trace ID",
            "Env",
            "Agent",
            "Model",
            "Status",
            "Latency (ms)",
            "Tokens",
            "Langfuse Synced",
            "Timestamp",
            "Input",
        ]
        st.dataframe(
            recent_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Latency (ms)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
    else:
        st.info("No executions recorded for the selected scope yet.")

    st.subheader("Agent Fleet Health")
    agent_summary = repo.get_agent_summary()
    if agent_summary:
        df_agents = pd.DataFrame(agent_summary)
        df_agents["origin"] = df_agents["is_external"].apply(
            lambda x: "External Agent" if x else "Built-in Profile"
        )
        display_df = df_agents[
            [
                "name",
                "origin",
                "model",
                "prompt_version",
                "agent_type",
                "trace_count",
                "error_count",
                "avg_latency_ms",
                "total_tokens",
                "total_cost_usd",
            ]
        ].copy()
        display_df.columns = [
            "Agent",
            "Origin",
            "Default Model",
            "Prompt",
            "Type",
            "Traces",
            "Errors",
            "Avg Latency (ms)",
            "Tokens",
            "Verified Cost (USD)",
        ]
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Avg Latency (ms)": st.column_config.NumberColumn(format="%.1f"),
                "Verified Cost (USD)": st.column_config.NumberColumn(format="$%.5f"),
            },
        )

    col_tok, col_eval = st.columns(2)
    with col_tok:
        st.plotly_chart(plot_token_cost_by_agent(agent_summary), width="stretch", config=PLOTLY_CONFIG)

    runs = repo.list_eval_runs()
    with col_eval:
        if runs:
            latest_run = runs[0]
            metric_summary = repo.get_run_metric_summary(latest_run["id"])
            st.plotly_chart(plot_eval_metric_bars(metric_summary), width="stretch", config=PLOTLY_CONFIG)
        else:
            st.info("No evaluation runs recorded yet. Visit Evaluation Studio to run a benchmark.")

    if runs:
        latest_results = repo.get_eval_results(runs[0]["id"])
        st.plotly_chart(plot_category_breakdown(latest_results), width="stretch", config=PLOTLY_CONFIG)

    st.subheader("Active SLA & Regression Alerts")
    alerts = repo.list_alerts(include_acknowledged=False)
    if not alerts:
        st.success("All monitored agents and evaluation runs are within SLA thresholds.")
    else:
        for al in alerts:
            ac1, ac2 = st.columns([5, 1])
            badge = (
                "CRITICAL"
                if al["severity"] == "critical"
                else ("WARNING" if al["severity"] == "warning" else "INFO")
            )
            ac1.markdown(
                f"**[{badge}]** `{al['category']}` — {al['message']} *(UTC {al['created_at']})*"
            )
            if ac2.button("Acknowledge", key=f"ack_{al['id']}"):
                repo.acknowledge_alert(al["id"])
                st.rerun()

    if traces:
        st.download_button(
            "Download Scoped Traces (CSV)",
            data=traces_to_csv(traces),
            file_name="agentlens_traces.csv",
            mime="text/csv",
        )
