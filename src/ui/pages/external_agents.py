"""External Agent Integrations page: Registration, auth, HTTP/SDK testing, Langfuse sync, and DeepEval."""

from __future__ import annotations

import re
import time

import httpx
import pandas as pd
import streamlit as st

from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.evaluation.metrics import AVAILABLE_METRIC_NAMES, evaluate_single_trace
from src.external.auth import generate_agent_token
from src.external.ingest_server import (
    DEFAULT_INGEST_HOST,
    DEFAULT_INGEST_PORT,
    ensure_ingest_server_running,
    is_ingest_server_listening,
)
from src.external.sdk import AgentLensExternalClient
from src.observability.langfuse_client import LangfuseAdapter
from src.ui.charts import PLOTLY_CONFIG, plot_span_waterfall


def _get_session_tokens() -> dict[str, str]:
    if "ext_session_tokens" not in st.session_state:
        st.session_state["ext_session_tokens"] = {}
    return st.session_state["ext_session_tokens"]


def render(repo: AgentLensRepository, settings: AppSettings) -> None:
    st.title("External Agent Integrations")
    st.caption(
        "Register independent external AI agents, instrument them via Python SDK or HTTP API, "
        "forward nested spans to Langfuse v5, and run DeepEval checks on captured outputs."
    )
    st.info(
        "Deployment Note: The local FastAPI ingestion listener (`127.0.0.1:8502`) accepts external HTTP requests "
        "in local/self-hosted environments. On Streamlit Community Cloud, loopback `127.0.0.1:8502` is not publicly "
        "reachable from external hosts unless paired with a publicly hosted ingestion endpoint."
    )

    ingest_url = ensure_ingest_server_running(settings.db_path)
    server_up = is_ingest_server_listening(DEFAULT_INGEST_HOST, DEFAULT_INGEST_PORT)

    ext_agents = repo.list_external_agents()
    ext_traces = repo.list_traces(environment="external", limit=300)
    connected_count = sum(1 for a in ext_agents if a.get("connection_status") == "connected")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ingestion API", "ONLINE" if server_up else "STARTING", delta=ingest_url)
    k2.metric("Registered External Agents", len(ext_agents))
    k3.metric(
        "Connected (Verified Execution)",
        connected_count,
        delta="Requires genuine trace" if connected_count == 0 else "Active telemetry",
    )
    k4.metric("External Traces Captured", len(ext_traces))

    tab_manage, tab_traces, tab_docs = st.tabs(
        [
            "Register & Test External Agents",
            "External Traces & DeepEval",
            "Python SDK, HTTP API & Langfuse Docs",
        ]
    )

    session_tokens = _get_session_tokens()

    # --- TAB 1: Register & Test ---
    with tab_manage:
        with st.expander("Register New External Agent", expanded=(len(ext_agents) == 0)):
            with st.form("ext_register_form"):
                c1, c2 = st.columns(2)
                raw_id = c1.text_input(
                    "Unique Agent ID (slug)",
                    placeholder="ext_support_orchestrator",
                    help="Lowercase letters, numbers, hyphens, or underscores.",
                )
                ag_name = c2.text_input(
                    "Agent Name",
                    placeholder="External Support Orchestrator",
                )
                c3, c4, c5 = st.columns(3)
                ag_type = c3.selectbox(
                    "Agent Type",
                    ["rag", "tool_use", "multi_agent", "coding", "workflow", "custom"],
                )
                ag_model = c4.text_input(
                    "Model / Framework Label",
                    value="external-custom-agent",
                )
                ag_endpoint = c5.text_input(
                    "External Endpoint URL (Optional)",
                    placeholder="https://my-agent.example.com/invoke",
                )
                ag_desc = st.text_area(
                    "Description",
                    placeholder="External multi-step customer order & policy assistant running outside AgentLens.",
                    height=70,
                )
                submitted = st.form_submit_button("Register External Agent & Generate Token", type="primary")
                if submitted:
                    clean_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id.strip()).strip("_")
                    if not clean_id or not ag_name.strip():
                        st.error("Both Unique Agent ID and Agent Name are required.")
                    elif repo.get_agent(clean_id) is not None:
                        st.error(f"Agent ID `{clean_id}` already exists. Choose a unique ID.")
                    elif any(a["name"].lower() == ag_name.strip().lower() for a in repo.list_agents()):
                        st.error(f"Agent Name `{ag_name.strip()}` already exists.")
                    else:
                        raw_tok, tok_hash, tok_prefix = generate_agent_token()
                        repo.register_external_agent(
                            agent_id=clean_id,
                            name=ag_name.strip(),
                            description=ag_desc.strip(),
                            agent_type=ag_type,
                            api_token_hash=tok_hash,
                            token_prefix=tok_prefix,
                            endpoint_url=ag_endpoint.strip(),
                            model=ag_model.strip() or "external-agent",
                        )
                        session_tokens[clean_id] = raw_tok
                        st.session_state["ext_newly_created"] = (clean_id, raw_tok)
                        st.rerun()

        if "ext_newly_created" in st.session_state:
            new_id_created, new_tok_created = st.session_state.pop("ext_newly_created")
            st.success(f"Registered external agent `{new_id_created}`.")
            st.warning(
                "Copy your Bearer API token now — only its SHA-256 hash is stored in the database."
            )
            st.code(new_tok_created, language="text")

        st.subheader("Registered External Agents (Separate from Built-in Profiles)")
        if not ext_agents:
            st.info(
                "No external agents registered yet. Use the registration form above to add your first external agent."
            )
        else:
            df_ext = pd.DataFrame(ext_agents)[
                [
                    "id",
                    "name",
                    "agent_type",
                    "model",
                    "connection_status",
                    "token_prefix",
                    "trace_count",
                    "avg_latency_ms",
                    "last_seen_at",
                    "last_trace_id",
                ]
            ].copy()
            df_ext.columns = [
                "Agent ID",
                "Name",
                "Type",
                "Model Label",
                "Status",
                "Token Prefix",
                "Traces",
                "Avg Latency (ms)",
                "Last Execution (UTC)",
                "Last Trace ID",
            ]
            st.dataframe(
                df_ext,
                width="stretch",
                hide_index=True,
                column_config={
                    "Avg Latency (ms)": st.column_config.NumberColumn(format="%.1f"),
                },
            )

            st.divider()
            st.subheader("Connection Test & Live Ingestion Verification")
            sel_map = {f"{a['name']} (`{a['id']}`) — [{a.get('connection_status', 'registered')}]": a for a in ext_agents}
            sel_label = st.selectbox("Select External Agent to Test", list(sel_map.keys()), key="ext_sel_ag")
            sel_ag = sel_map[sel_label]
            ag_id = sel_ag["id"]

            t1, t2 = st.columns([2.4, 1.2])
            entered_token = t1.text_input(
                "External Agent Bearer Token (for authenticated API calls)",
                value=session_tokens.get(ag_id, ""),
                type="password",
                key=f"ext_tok_input_{ag_id}",
                help="Stored only in session memory; never persisted raw in SQLite.",
            )
            if entered_token.strip():
                session_tokens[ag_id] = entered_token.strip()

            if t2.button("Rotate API Token", key=f"ext_rot_{ag_id}"):
                new_raw, new_hash, new_pref = generate_agent_token()
                repo.rotate_external_agent_token(ag_id, new_hash, new_pref)
                session_tokens[ag_id] = new_raw
                st.session_state["ext_rotated_tok"] = (ag_id, new_raw)
                st.rerun()

        if "ext_rotated_tok" in st.session_state:
            r_id, r_tok = st.session_state.pop("ext_rotated_tok")
            st.info(f"Rotated Bearer token for `{r_id}`. Copy and update your external agent:")
            st.code(r_tok, language="text")

        if ext_agents:
            sc1, sc2, sc3 = st.columns([1.4, 1.8, 1.0])

            # Test Connection (Authenticated Ping)
            if sc1.button("Test Connection (Auth Ping)", key="ext_ping_btn"):
                tok = session_tokens.get(ag_id, "").strip()
                if not tok:
                    st.error("Enter or rotate a Bearer token above to test authentication.")
                else:
                    try:
                        client = AgentLensExternalClient(ingest_url, ag_id, tok)
                        ping_res = client.test_connection()
                        st.success(
                            f"HTTP 200 OK — `{ping_res['message']}` "
                            f"(Status: `{ping_res['connection_status']}`)"
                        )
                    except httpx.HTTPStatusError as exc:
                        st.error(f"HTTP {exc.response.status_code}: {exc.response.text}")
                    except Exception as exc:
                        st.error(f"Connection test failed: {exc}")

            # Send Real Test Execution via SDK -> HTTP -> SQLite + Langfuse + DeepEval
            test_metrics = st.multiselect(
                "DeepEval Metrics for Test Execution",
                AVAILABLE_METRIC_NAMES,
                default=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
                key="ext_test_metrics",
            )
            if sc2.button("Send Test Execution (SDK -> HTTP -> Langfuse & DeepEval)", type="primary", key="ext_send_test_btn"):
                tok = session_tokens.get(ag_id, "").strip()
                if not tok:
                    st.error("Enter or rotate a Bearer token above to submit an authenticated test execution.")
                else:
                    try:
                        client = AgentLensExternalClient(ingest_url, ag_id, tok)
                        test_query = "Check order #ORD-9021 shipping status and confirm return eligibility."
                        test_docs = [
                            "Order #ORD-9021 shipped via Express Courier and is scheduled for delivery tomorrow.",
                            "Unopened items qualify for a full refund within 14 calendar days.",
                        ]
                        with client.trace_execution(
                            input_text=test_query,
                            model=sel_ag.get("model") or "external-custom-agent",
                            retrieval_context=test_docs,
                            expected_output=(
                                "Order #ORD-9021 shipped via Express Courier for delivery tomorrow, "
                                "and unopened items qualify for a full refund within 14 calendar days."
                            ),
                            tags=["ui-test-execution"],
                            metadata={"origin": "external_agent_integration_test"},
                            run_evaluation=bool(test_metrics),
                            eval_metrics=test_metrics,
                        ) as run:
                            with run.step("external_agent_orchestrator", span_type="agent", input_data={"query": test_query}) as root:
                                with run.tool_call("order_lookup_tool", input_data={"order_id": "ORD-9021"}) as t_sp:
                                    time.sleep(0.03)
                                    t_sp.output = {"status": "Shipped", "carrier": "Express Courier"}
                                with run.step("policy_retriever", span_type="retriever", input_data={"query": "return policy"}) as r_sp:
                                    time.sleep(0.02)
                                    r_sp.output = {"chunks": len(test_docs)}
                                answer = (
                                    "Order #ORD-9021 shipped via Express Courier and is scheduled for delivery tomorrow. "
                                    "Unopened items qualify for a full refund within 14 calendar days."
                                )
                                root.output = {"status": "completed"}
                                run.set_output(answer)

                        st.session_state["ext_last_test_result"] = run.result
                        st.rerun()
                    except httpx.HTTPStatusError as exc:
                        st.error(f"HTTP {exc.response.status_code}: {exc.response.text}")
                    except Exception as exc:
                        st.error(f"Failed to send test execution: {exc}")

            if sc3.button("Delete Agent", key="ext_del_btn"):
                repo.delete_external_agent(ag_id)
                session_tokens.pop(ag_id, None)
                st.success(f"Removed external agent `{ag_id}`.")
                st.rerun()

            if st.session_state.get("ext_last_test_result"):
                r = st.session_state["ext_last_test_result"]
                st.success(
                    f"External execution ingested! Trace ID: `{r['trace_id']}` | "
                    f"Spans: **{r['span_count']}** | Source: `{r['source']}`"
                )
                if r.get("langfuse_synced"):
                    st.markdown(
                        f'<span class="sync-pill-ok">LANGFUSE SYNCED</span> '
                        f'Langfuse Trace ID: <code>{r.get("langfuse_trace_id")}</code> '
                        + (
                            f'— <a href="{r.get("langfuse_trace_url")}" target="_blank">Open in Langfuse</a>'
                            if r.get("langfuse_trace_url")
                            else ""
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning(f"Langfuse Sync Status: {r.get('langfuse_sync_error') or 'Not synced'}")
                if r.get("eval_results"):
                    st.dataframe(pd.DataFrame(r["eval_results"]), width="stretch", hide_index=True)

    # --- TAB 2: Captured External Traces & DeepEval ---
    with tab_traces:
        st.subheader("Captured External Agent Traces")
        if not ext_traces:
            st.info(
                "No external agent traces have been received yet. Send a test execution or run the Python SDK."
            )
        else:
            df_tr = pd.DataFrame(ext_traces)[
                [
                    "id",
                    "agent_name",
                    "agent_model",
                    "source",
                    "status",
                    "latency_ms",
                    "total_tokens",
                    "langfuse_synced",
                    "started_at",
                    "input_text",
                ]
            ].copy()
            df_tr.columns = [
                "Trace ID",
                "External Agent",
                "Model",
                "Source",
                "Status",
                "Latency (ms)",
                "Tokens",
                "Langfuse Synced",
                "Timestamp",
                "Input",
            ]
            st.dataframe(df_tr, width="stretch", hide_index=True)

            tr_map = {
                f"{t['id']} | {t['agent_name']} ({t['source']}) | {t['status'].upper()} | {t['input_text'][:50]}": t["id"]
                for t in ext_traces
            }
            sel_tr_label = st.selectbox("Inspect External Trace", list(tr_map.keys()), key="ext_tr_sel")
            detail = repo.get_trace_with_spans(tr_map[sel_tr_label])
            if detail:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Origin", f"EXTERNAL ({detail['source']})")
                m2.metric("Status", detail["status"].upper())
                m3.metric("Latency", f"{detail['latency_ms']:.1f} ms")
                usage_rep = detail.get("metadata", {}).get("usage_reported", False)
                m4.metric(
                    "Tokens",
                    f"{detail['total_tokens']:,}" if usage_rep else "Not Reported",
                )

                c_in, c_out = st.columns(2)
                c_in.info(detail["input_text"])
                if detail["status"] == "error":
                    c_out.error(detail["output_text"])
                else:
                    c_out.success(detail["output_text"])

                st.plotly_chart(plot_span_waterfall(detail.get("spans", [])), width="stretch", config=PLOTLY_CONFIG)

                st.markdown("#### DeepEval Assessment for This External Execution")
                existing_evals = repo.get_external_trace_evals(detail["id"])
                if existing_evals:
                    st.dataframe(
                        pd.DataFrame(existing_evals)[
                            ["metric_name", "score", "threshold", "passed", "reason", "judge_model"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )

                run_m = st.multiselect(
                    "Select Metrics to Evaluate / Re-Evaluate",
                    AVAILABLE_METRIC_NAMES,
                    default=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
                    key="ext_re_eval_m",
                )
                judge_opt = st.radio(
                    "Evaluator Engine",
                    ["Deterministic Python Checks", "DeepEval LLM-as-a-Judge (uses active Live LLM)"],
                    horizontal=True,
                    key="ext_re_eval_judge",
                )
                if st.button("Run DeepEval on External Trace", key="ext_re_eval_btn"):
                    if not run_m:
                        st.error("Select at least one metric.")
                    else:
                        use_llm = judge_opt.startswith("DeepEval") and not settings.demo_mode and settings.has_live_llm()
                        ev_mode = "deepeval_llm" if use_llm else "demo_local"
                        scores, judge_lbl = evaluate_single_trace(
                            input_text=detail["input_text"],
                            actual_output=detail["output_text"],
                            expected_output="",
                            retrieval_context=detail.get("retrieval_context", []),
                            latency_ms=float(detail["latency_ms"]),
                            metric_names=run_m,
                            settings=settings,
                            eval_mode=ev_mode,
                        )
                        repo.save_external_trace_evals(detail["id"], detail["agent_id"], scores, judge_lbl)
                        if detail.get("langfuse_synced") and detail.get("external_id") and settings.has_langfuse():
                            lf = LangfuseAdapter(settings)
                            for s in scores:
                                lf.push_score(detail["external_id"], s["metric_name"], s["score"], s["reason"])
                        st.success(f"Saved {len(scores)} evaluation score(s) using `{judge_lbl}`.")
                        st.rerun()

    # --- TAB 3: Documentation ---
    with tab_docs:
        st.subheader("1. Python SDK Instrumentation Example")
        st.code(
            f'''from src.external.sdk import AgentLensExternalClient

client = AgentLensExternalClient(
    base_url="{ingest_url}",
    agent_id="your_registered_agent_id",
    api_key="agl_ext_your_bearer_token",
)

# Optional connection check
print(client.test_connection())

# Trace an external agent run with nested steps and tool calls
with client.trace_execution(
    input_text="Summarize Q4 customer retention.",
    model="your-external-model-id",
    retrieval_context=["Q4 monthly churn dropped from 3.4% to 2.6%."],
    tags=["production", "external"],
    run_evaluation=True,
    eval_metrics=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
) as run:
    with run.step("planner", span_type="agent", input_data={{"goal": "retention summary"}}):
        with run.tool_call("warehouse_sql", input_data={{"quarter": "Q4"}}) as tool:
            tool.output = {{"churn": "2.6%"}}
    answer = "Q4 monthly customer churn improved to 2.6%."
    run.set_output(answer, prompt_tokens=42, completion_tokens=15)

print("Ingested:", run.result)''',
            language="python",
        )

        st.subheader("2. HTTP API Endpoints & Authentication")
        st.markdown(
            f"- **Base URL:** `{ingest_url}`\n"
            f"- **Authentication Header:** `Authorization: Bearer <your_agent_token>` *(or `X-AgentLens-Key: <token>`)*\n"
            f"- **Ping Endpoint:** `POST {ingest_url}/api/v1/agents/{{agent_id}}/ping`\n"
            f"- **Trace Ingestion Endpoint:** `POST {ingest_url}/api/v1/traces`\n"
            f"- **Status Endpoint:** `GET {ingest_url}/api/v1/agents/{{agent_id}}/status`"
        )
        st.code(
            f'''curl -X POST "{ingest_url}/api/v1/traces" ^
  -H "Authorization: Bearer agl_ext_your_token" ^
  -H "Content-Type: application/json" ^
  -d "{{\\"agent_id\\": \\"your_agent_id\\", \\"input\\": \\"Hello\\", \\"output\\": \\"Hi there!\\", \\"status\\": \\"ok\\", \\"latency_ms\\": 145.2, \\"spans\\": [{{\\"name\\": \\"lookup_tool\\", \\"span_type\\": \\"tool\\", \\"duration_ms\\": 35.0}}]}}"''',
            language="bash",
        )

        st.subheader("3. Standalone Test Script & Langfuse Verification")
        st.code(
            "python examples/external_agent_test.py --agent-id <agent_id> --api-key <token>",
            language="bash",
        )
        st.markdown(
            "1. Run the test script or click **Send Test Execution**.\n"
            "2. Confirm `langfuse_synced: true` and note the returned `langfuse_trace_id`.\n"
            "3. Open the **Langfuse Trace URL** (or go to **Trace Explorer -> Langfuse Cloud Traces**) "
            "to inspect the parent `agentlens:<Agent Name>` trace, nested tool/retriever/generation observations, "
            "and attached DeepEval numeric scores."
        )
