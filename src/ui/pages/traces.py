"""Activity & Trace Explorer page: Workspace PostgreSQL traces, Langfuse delivery status, waterfall, and Cloud Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.observability.langfuse_client import (
    LangfuseAdapter,
    export_trace_to_langfuse_json,
    parse_langfuse_json_import,
)
from src.ui.assets import empty_state_svg
from src.ui.charts import PLOTLY_CONFIG, plot_span_waterfall
from src.ui.reports import traces_to_csv


def _langfuse_delivery_label(row: dict) -> str:
    if row.get("langfuse_synced"):
        return "Delivered"
    if row.get("langfuse_sync_error"):
        return "Failed"
    return "Pending / Local Only"


def render(repo: AgentLensRepository, settings: AppSettings) -> None:
    st.title("Activity & Trace Explorer")
    st.caption(
        "Inspect execution history, nested tool calls, latency waterfalls, and verify Langfuse Cloud trace delivery."
    )

    tab_local, tab_langfuse = st.tabs(["Local Execution History & Waterfall", "Verified Langfuse Cloud Traces"])

    with tab_local:
        agents = repo.list_agents()
        agent_map = {"All": "All"} | {a["name"]: a["id"] for a in agents}

        f1, f2, f3, f4, f5 = st.columns([1.8, 1.1, 1.1, 1.2, 2.2])
        sel_agent = f1.selectbox("Agent", list(agent_map.keys()), key="tr_filter_agent")
        sel_env = f2.selectbox("Origin", ["All", "live", "external", "demo"], key="tr_filter_env")
        sel_status = f3.selectbox("Status", ["All", "ok", "error"], key="tr_filter_status")
        sel_source = f4.selectbox(
            "Source",
            [
                "All",
                "demo",
                "playground",
                "live_playground",
                "external_sdk",
                "external_http",
                "eval_run",
                "langfuse",
                "imported",
            ],
            key="tr_filter_source",
        )
        search_q = f5.text_input("Search prompt, output, or trace ID", key="tr_filter_search")

        traces = repo.list_traces(
            agent_id=agent_map[sel_agent],
            environment=sel_env,
            status=sel_status,
            source=sel_source,
            search=search_q,
            limit=250,
        )

        with st.expander("Import Trace (Langfuse-compatible JSON)", expanded=False):
            uploaded = st.file_uploader("Upload trace JSON", type=["json"], key="tr_json_upload")
            if uploaded is not None and agents:
                if st.button("Import Uploaded Trace into Workspace DB", key="tr_import_btn"):
                    try:
                        raw = uploaded.read().decode("utf-8")
                        parsed = parse_langfuse_json_import(raw, fallback_agent_id=agents[0]["id"])
                        new_tid = repo.insert_trace(parsed["trace"], parsed["spans"])
                        st.success(f"Imported trace `{new_tid}` with {len(parsed['spans'])} spans.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to import JSON trace: {exc}")

        if not traces:
            st.markdown(empty_state_svg("no_traces"), unsafe_allow_html=True)
        else:
            df = pd.DataFrame(traces)
            df["origin"] = df.apply(
                lambda r: "External Agent"
                if (r.get("is_external") or r.get("environment") == "external")
                else ("Internal Live" if r.get("environment") == "live" else "Internal Demo"),
                axis=1,
            )
            df["langfuse_delivery"] = df.apply(lambda r: _langfuse_delivery_label(r.to_dict()), axis=1)
            summary_cols = [
                "id",
                "origin",
                "agent_name",
                "agent_model",
                "source",
                "status",
                "langfuse_delivery",
                "latency_ms",
                "total_tokens",
                "started_at",
                "input_text",
            ]
            st.dataframe(
                df[summary_cols],
                width="stretch",
                hide_index=True,
                height=260,
                column_config={
                    "id": "Trace ID",
                    "origin": "Origin",
                    "agent_name": "Agent",
                    "agent_model": "Model",
                    "source": "Source",
                    "status": "Status",
                    "langfuse_delivery": "Langfuse Delivery",
                    "latency_ms": st.column_config.NumberColumn("Duration (ms)", format="%.1f"),
                    "total_tokens": "Tokens",
                    "started_at": "Start Time",
                    "input_text": "Input Prompt",
                },
            )

            st.download_button(
                "Export Filtered Traces (CSV)",
                data=traces_to_csv(traces),
                file_name="agentlens_filtered_traces.csv",
                mime="text/csv",
            )

            st.divider()
            trace_labels = {
                f"{t['id']} | [{t['environment'].upper()}] {t['agent_name']} ({t['agent_model']}) | {t['status'].upper()} | {t['latency_ms']:.0f}ms | {t['input_text'][:45]}": t["id"]
                for t in traces
            }
            selected_label = st.selectbox(
                "Select Trace to Inspect", list(trace_labels.keys()), key="tr_selected_trace"
            )
            detail = repo.get_trace_with_spans(trace_labels[selected_label])
            if detail:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Status", detail["status"].upper(), delta=detail["environment"].upper())
                m2.metric("Model", detail.get("agent_model") or "N/A")
                m3.metric("Duration", f"{detail['latency_ms']:.1f} ms")
                usage_rep = detail.get("metadata", {}).get("usage_reported", detail["total_tokens"] > 0)
                m4.metric("Tokens", f"{detail['total_tokens']:,}" if usage_rep else "Not Reported")
                cost_str = (
                    f"${detail['total_cost_usd']:.6f}"
                    if detail.get("cost_verified", False) and detail.get("total_cost_usd", 0.0) > 0
                    else "N/A (unpriced)"
                )
                m5.metric("Cost", cost_str)

                # Langfuse delivery pill
                delivery = _langfuse_delivery_label(detail)
                if delivery == "Delivered":
                    st.markdown(
                        f'<span class="sync-pill-ok">LANGFUSE DELIVERED</span> '
                        f'Langfuse Trace ID: <code>{detail.get("external_id")}</code> '
                        + (
                            f'— <a href="{detail.get("langfuse_trace_url")}" target="_blank">Open in Langfuse</a>'
                            if detail.get("langfuse_trace_url")
                            else ""
                        ),
                        unsafe_allow_html=True,
                    )
                elif delivery == "Failed":
                    st.markdown(
                        f'<span class="sync-pill-err">LANGFUSE FAILED</span> {detail["langfuse_sync_error"]}',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<span class="sync-pill-local">PENDING / WORKSPACE DB ONLY</span> (Not sent to Langfuse Cloud)',
                        unsafe_allow_html=True,
                    )

                col_io1, col_io2 = st.columns(2)
                with col_io1:
                    st.markdown("**Input**")
                    st.info(detail["input_text"])
                with col_io2:
                    st.markdown("**Output**")
                    if detail["status"] == "error":
                        st.error(detail["output_text"])
                    else:
                        st.success(detail["output_text"])

                if detail.get("retrieval_context"):
                    with st.expander(
                        f"Retrieved Context Chunks ({len(detail['retrieval_context'])})",
                        expanded=False,
                    ):
                        for idx, chunk in enumerate(detail["retrieval_context"], start=1):
                            st.markdown(f"**Chunk {idx}:** {chunk}")

                spans = detail.get("spans", [])
                st.plotly_chart(plot_span_waterfall(spans), width="stretch", config=PLOTLY_CONFIG)

                if detail.get("is_external") or detail.get("environment") == "external":
                    ext_evals = repo.get_external_trace_evals(detail["id"])
                    if ext_evals:
                        st.subheader("External Trace Evaluation Scores")
                        st.dataframe(
                            pd.DataFrame(ext_evals)[
                                ["metric_name", "score", "threshold", "passed", "reason", "judge_model"]
                            ],
                            width="stretch",
                            hide_index=True,
                        )

                st.subheader("Nested Spans & Tool Execution Details")
                for idx, sp in enumerate(spans, start=1):
                    status_icon = "ERROR" if sp["status"] == "error" else "OK"
                    header = (
                        f"[{status_icon}] {idx}. {sp['name']} ({sp['span_type']}) — "
                        f"{sp['duration_ms']:.1f} ms | {sp['prompt_tokens'] + sp['completion_tokens']} tok"
                    )
                    with st.expander(header, expanded=(sp["status"] == "error")):
                        if sp.get("status_message"):
                            st.error(f"Error: {sp['status_message']}")
                        sc1, sc2 = st.columns(2)
                        with sc1:
                            st.markdown("**Span Input**")
                            st.json(sp.get("input", {}))
                        with sc2:
                            st.markdown("**Span Output**")
                            st.json(sp.get("output", {}))

                st.download_button(
                    "Export Trace as Langfuse JSON",
                    data=export_trace_to_langfuse_json(detail),
                    file_name=f"{detail['id']}_langfuse.json",
                    mime="application/json",
                )

    with tab_langfuse:
        st.subheader("Verified Langfuse Cloud Traces")
        st.caption(
            "Queries Langfuse Cloud directly via `api.observations.get_many()` — strictly separated from workspace database records."
        )
        if not settings.has_langfuse():
            st.warning("Configure Langfuse Public Key, Secret Key, and Base URL in Settings.")
        else:
            limit_n = st.slider("Traces to fetch", 5, 30, 15, key="tr_lf_limit")
            if st.button("Fetch Live Traces from Langfuse Cloud", type="primary", key="tr_lf_fetch_btn"):
                adapter = LangfuseAdapter(settings)
                with st.spinner("Querying Langfuse Cloud API..."):
                    pulled, msg = adapter.pull_recent_traces(limit=limit_n)
                st.session_state["lf_cloud_pulled"] = pulled
                st.session_state["lf_cloud_msg"] = msg

            if st.session_state.get("lf_cloud_msg"):
                pulled = st.session_state.get("lf_cloud_pulled", [])
                if pulled:
                    st.success(st.session_state["lf_cloud_msg"])
                    lf_df = pd.DataFrame(
                        [
                            {
                                "Langfuse Trace ID": p["external_id"],
                                "Model": p.get("model_used") or "N/A",
                                "Status": p["status"],
                                "Latency (ms)": p["latency_ms"],
                                "Tokens": p["total_tokens"],
                                "Spans": len(p.get("spans", [])),
                                "Timestamp": p.get("started_at"),
                                "Input": str(p.get("input_text", ""))[:80],
                                "URL": p.get("langfuse_trace_url", ""),
                            }
                            for p in pulled
                        ]
                    )
                    st.dataframe(lf_df, width="stretch", hide_index=True)

                    agents = repo.list_agents()
                    if agents and st.button("Sync Fetched Langfuse Traces to Workspace DB", key="tr_lf_save_btn"):
                        fallback_ag = agents[0]["id"]
                        for tr in pulled:
                            tr_copy = dict(tr)
                            spans = tr_copy.pop("spans", [])
                            tr_copy["agent_id"] = fallback_ag
                            repo.insert_trace(tr_copy, spans)
                        st.success(f"Saved {len(pulled)} Langfuse trace(s) to workspace database.")
                else:
                    st.info(st.session_state["lf_cloud_msg"])
