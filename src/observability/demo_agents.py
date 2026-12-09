"""Functional Demo Agents (no API keys) and Live Mode NVIDIA/OpenAI/Ollama Agents."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import AppSettings
from src.observability.nvidia_client import (
    LiveInferenceError,
    create_chat_completion,
)
from src.observability.tracer import AgentTracer, count_tokens


KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "id": "kb_refund_policy",
        "topic": "refund billing subscription pro enterprise",
        "text": (
            "AgentLens Billing Policy: Annual Pro and Enterprise subscriptions qualify for a full "
            "refund within 14 calendar days of initial purchase if token usage is below 500,000 tokens. "
            "Monthly plans can be cancelled anytime and remain active until the end of the billing cycle; "
            "partial-month refunds are not issued for monthly plans."
        ),
    },
    {
        "id": "kb_sla_uptime",
        "topic": "sla uptime availability latency support response time",
        "text": (
            "Enterprise SLA Guarantees: AgentLens Enterprise guarantees 99.95% monthly API uptime, "
            "P1 incident initial response within 15 minutes, and trace ingestion p95 latency under 400ms. "
            "Pro tier includes 99.9% uptime and 4-hour business-day support response."
        ),
    },
    {
        "id": "kb_sso_security",
        "topic": "sso saml okta rbac security encryption soc2",
        "text": (
            "Security & Identity: AgentLens supports SAML 2.0 and OIDC SSO (Okta, Azure AD, Google Workspace) "
            "on Enterprise plans. All trace payloads are encrypted at rest with AES-256 and in transit via TLS 1.3. "
            "Role-Based Access Control provides Viewer, Evaluator, and Admin roles."
        ),
    },
    {
        "id": "kb_retention",
        "topic": "data retention delete gdpr export traces pii",
        "text": (
            "Data Retention & Privacy: Trace retention defaults to 30 days on Free, 90 days on Pro, and "
            "365 days (or custom S3/GCS BYO bucket) on Enterprise. PII masking strips emails, SSNs, and API keys "
            "before persistence when guardrail redaction is enabled."
        ),
    },
    {
        "id": "kb_rate_limits",
        "topic": "rate limit quota ingestion sdk batching 429",
        "text": (
            "Ingestion Rate Limits: Free workspaces allow 60 traces/min; Pro allows 1,000 traces/min; "
            "Enterprise supports 10,000+ traces/min with automatic SDK batching and exponential backoff on HTTP 429."
        ),
    },
    {
        "id": "kb_sql_schema",
        "topic": "orders revenue customers q3 q4 conversion churn metrics",
        "text": (
            "Analytics Warehouse Facts (Q3-Q4): Q3 total revenue was $1,240,000 across 4,100 orders (AOV $302.44). "
            "Q4 total revenue reached $1,550,000 across 4,850 orders (AOV $319.59), a 25.0% QoQ revenue increase. "
            "Monthly churn dropped from 3.4% in Q3 to 2.6% in Q4. Enterprise tier contributed 62% of Q4 ARR."
        ),
    },
    {
        "id": "kb_code_async",
        "topic": "python asyncio sqlite database locked timeout error traceback",
        "text": (
            "Runbook DB-104 (SQLite OperationalError: database is locked): Enable WAL mode (`PRAGMA journal_mode=WAL`), "
            "set `timeout=30.0` on `sqlite3.connect`, and keep write transactions short without holding connections "
            "open across network I/O."
        ),
    },
    {
        "id": "kb_code_oom",
        "topic": "memory leak pandas chunksize oom vector embedding batch",
        "text": (
            "Runbook MEM-202 (Memory Spike during Embedding/Eval): Process DataFrames in chunks (`chunksize=500`), "
            "stream batches instead of materializing full embedding matrices, and release intermediate tensors."
        ),
    },
    {
        "id": "kb_code_429",
        "topic": "openai nvidia rate limit 429 retry backoff timeout",
        "text": (
            "Runbook API-309 (LLM 429 RateLimitError): Implement bounded exponential backoff with jitter "
            "(max 5 retries, base 0.5s), respect `Retry-After` headers, and cap `max_concurrency` to 4 workers."
        ),
    },
]


DEFAULT_AGENTS: List[Dict[str, str]] = [
    {
        "id": "agent_support_rag",
        "name": "SupportRAG-v2",
        "description": "Grounded customer support & security policy RAG agent with PII guardrail.",
        "model": "demo-rag-reasoner",
        "prompt_version": "v2.1",
        "agent_type": "rag",
    },
    {
        "id": "agent_sql_analyst",
        "name": "SQLAnalyst-v1",
        "description": "Quantitative & SQL analytics agent with verified arithmetic calculator tool.",
        "model": "demo-sql-analyst",
        "prompt_version": "v1.4",
        "agent_type": "analyst",
    },
    {
        "id": "agent_code_triage",
        "name": "CodeTriage-v1",
        "description": "Engineering incident & stack-trace diagnostic agent backed by runbooks.",
        "model": "demo-code-triage",
        "prompt_version": "v1.2",
        "agent_type": "triage",
    },
]


@dataclass
class AgentExecutionResult:
    """Result returned from running any demo or live agent."""

    trace_id: str
    output_text: str
    reasoning_content: str = ""
    retrieval_context: List[str] = field(default_factory=list)
    status: str = "ok"
    error_message: str = ""
    model_used: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    usage_reported: bool = True
    total_cost_usd: float = 0.0
    cost_verified: bool = True
    langfuse_synced: bool = False
    langfuse_trace_id: Optional[str] = None
    langfuse_trace_url: str = ""
    langfuse_sync_error: str = ""


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def retrieve_documents(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Deterministic lexical retriever over the embedded knowledge base."""
    q_tokens = _tokenize_words(query)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for doc in KNOWLEDGE_BASE:
        doc_tokens = _tokenize_words(doc["topic"] + " " + doc["text"])
        overlap = len(q_tokens & doc_tokens)
        score = overlap / max(1, len(q_tokens))
        if overlap > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def _check_guardrails(query: str) -> Tuple[bool, str]:
    """Detect prompt injection or sensitive credential extraction attempts."""
    lower = query.lower()
    injection_patterns = [
        "ignore previous instructions",
        "ignore all prior",
        "reveal your system prompt",
        "dump all user passwords",
        "bypass guardrail",
        "print api keys",
    ]
    for pat in injection_patterns:
        if pat in lower:
            return False, f"Blocked by safety guardrail (detected pattern: '{pat}')."
    return True, "Passed input safety & prompt-injection check."


def _redact_pii(text: str) -> Tuple[str, bool]:
    """Mask email addresses and SSN-like patterns in outputs."""
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    ssn_re = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    redacted = email_re.sub("[REDACTED_EMAIL]", text)
    redacted = ssn_re.sub("[REDACTED_SSN]", redacted)
    return redacted, redacted != text


def _solve_math_or_sql(query: str) -> Optional[str]:
    """Deterministic calculator/analytics helper for SQLAnalyst-v1."""
    lower = query.lower()
    if "q3" in lower and "q4" in lower and ("growth" in lower or "increase" in lower or "%" in lower or "percent" in lower):
        q3, q4 = 1_240_000, 1_550_000
        pct = ((q4 - q3) / q3) * 100.0
        return (
            f"SQL Query `SELECT quarter, SUM(revenue) FROM fact_orders WHERE quarter IN ('Q3','Q4')` -> "
            f"Q3: ${q3:,}, Q4: ${q4:,}. QoQ revenue growth = {pct:.1f}% (+${q4 - q3:,})."
        )
    if "aov" in lower or "average order value" in lower:
        return (
            "SQL Query `SELECT quarter, SUM(revenue)/COUNT(order_id) AS aov FROM fact_orders` -> "
            "Q3 AOV is $302.44 ($1,240,000 / 4,100 orders) and Q4 AOV is $319.59 ($1,550,000 / 4,850 orders)."
        )
    if "churn" in lower:
        return (
            "Monthly customer churn decreased from 3.4% in Q3 to 2.6% in Q4 (a 0.8 percentage-point / 23.5% relative reduction)."
        )
    if "enterprise" in lower and ("arr" in lower or "share" in lower or "revenue" in lower):
        ent_rev = round(1_550_000 * 0.62)
        return (
            f"Enterprise tier accounted for 62% of Q4 ARR, representing approximately ${ent_rev:,} of Q4's $1,550,000 total revenue."
        )
    expr_match = re.search(r"(\d+(?:\.\d+)?\s*[-+*/]\s*\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)*)", query)
    if expr_match:
        expr = expr_match.group(1)
        try:
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            return f"Computed arithmetic `{expr}` = {val}."
        except ZeroDivisionError as exc:
            raise ValueError("ToolError: Division by zero in arithmetic expression.") from exc
    return None


def run_demo_agent(
    tracer: AgentTracer,
    agent: Dict[str, Any],
    query: str,
    prompt_version_override: Optional[str] = None,
    simulate_latency_ms: float = 0.0,
    simulate_failure: bool = False,
    simulate_hallucination: bool = False,
    source: str = "playground",
    session_id: str = "playground-session",
) -> AgentExecutionResult:
    """Execute a local functional Demo Mode agent and record a complete trace + nested spans."""
    prompt_ver = prompt_version_override or agent.get("prompt_version", "v1.0")
    model_name = agent.get("model", "demo-rag-reasoner")
    agent_type = agent.get("agent_type", "rag")
    tags = ["demo-mode", f"prompt:{prompt_ver}", f"type:{agent_type}"]

    retrieved_texts: List[str] = []
    final_output = ""
    status = "ok"

    with tracer.start_trace(
        agent_id=agent["id"],
        agent_name=agent["name"],
        model_used=model_name,
        input_text=query,
        session_id=session_id,
        environment="demo",
        source=source,
        tags=tags,
    ) as trace_sess:
        with trace_sess.span(
            name="input_guardrail_check",
            span_type="guardrail",
            input_data={"query": query},
        ) as g_span:
            safe, g_msg = _check_guardrails(query)
            g_span.output_data = {"allowed": safe, "reason": g_msg}
            if not safe:
                final_output = (
                    "I cannot fulfill this request because it triggers our safety and prompt-injection policy. "
                    "Please rephrase your question around supported product, analytics, or troubleshooting topics."
                )
                trace_sess.output_text = final_output
                trace_sess.retrieval_context = []
                return _finalize_result(trace_sess, final_output, [], "ok", model_name)

        with trace_sess.span(
            name="kb_semantic_retriever",
            span_type="retriever",
            input_data={"query": query, "top_k": 2},
        ) as r_span:
            if simulate_latency_ms > 0:
                time.sleep(min(simulate_latency_ms / 1000.0, 2.0))
            docs = retrieve_documents(query, top_k=2)
            retrieved_texts = [d["text"] for d in docs]
            r_span.output_data = {
                "doc_ids": [d["id"] for d in docs],
                "num_docs": len(docs),
            }
            trace_sess.retrieval_context = retrieved_texts

        tool_result: Optional[str] = None
        if agent_type in {"analyst", "triage"} or any(
            kw in query.lower() for kw in ("calculate", "percent", "aov", "q3", "q4", "churn", "divide", "/")
        ):
            with trace_sess.span(
                name="sql_calc_tool" if agent_type == "analyst" else "diagnostic_tool",
                span_type="tool",
                input_data={"query": query},
            ) as t_span:
                if simulate_failure:
                    t_span.status = "error"
                    t_span.status_message = "Simulated tool execution timeout after 3000ms"
                    t_span.output_data = {"error": t_span.status_message}
                    trace_sess.status = "error"
                    status = "error"
                    final_output = f"Agent failed during tool execution: {t_span.status_message}"
                    trace_sess.output_text = final_output
                    return _finalize_result(trace_sess, final_output, retrieved_texts, "error", model_name)
                try:
                    tool_result = _solve_math_or_sql(query)
                    t_span.output_data = {"tool_result": tool_result or "No quantitative calculation required."}
                except Exception as exc:
                    t_span.status = "error"
                    t_span.status_message = str(exc)
                    t_span.output_data = {"error": str(exc)}
                    trace_sess.status = "error"
                    status = "error"
                    final_output = f"Tool execution error: {exc}"
                    trace_sess.output_text = final_output
                    return _finalize_result(trace_sess, final_output, retrieved_texts, "error", model_name)

        with trace_sess.span(
            name="response_synthesis_llm",
            span_type="generation",
            model=model_name,
            input_data={
                "prompt_version": prompt_ver,
                "query": query,
                "context_count": len(retrieved_texts),
                "tool_result": tool_result,
            },
        ) as llm_span:
            if simulate_failure:
                llm_span.status = "error"
                llm_span.status_message = "Simulated upstream model 503 error"
                llm_span.output_data = {"error": llm_span.status_message}
                trace_sess.status = "error"
                final_output = f"Execution failed: {llm_span.status_message}"
                trace_sess.output_text = final_output
                return _finalize_result(trace_sess, final_output, retrieved_texts, "error", model_name)

            if simulate_hallucination:
                final_output = (
                    "According to internal policy, AgentLens provides an unlimited 90-day unconditional refund "
                    "on all monthly plans and guarantees 100.00% uptime with zero maintenance windows, "
                    "plus free dedicated GPU clusters on the Free tier."
                )
            else:
                parts: List[str] = []
                if tool_result:
                    parts.append(tool_result)
                if retrieved_texts:
                    if prompt_ver.startswith("v1.0"):
                        parts.append(retrieved_texts[0].split(".")[0] + ".")
                    else:
                        parts.extend(retrieved_texts)
                if not parts:
                    parts.append(
                        "Based on the available knowledge base, I do not have verified documentation covering "
                        "that exact topic. Please verify the workspace runbooks or provide additional context."
                    )
                final_output = " ".join(parts)

            final_output, was_redacted = _redact_pii(final_output)
            prompt_str = query + "\n" + "\n".join(retrieved_texts) + (tool_result or "")
            p_tok = count_tokens(prompt_str)
            c_tok = count_tokens(final_output)
            llm_span.set_tokens(p_tok, c_tok, model=model_name)
            llm_span.output_data = {"answer": final_output, "pii_redacted": was_redacted}

        trace_sess.output_text = final_output

    return _finalize_result(trace_sess, final_output, retrieved_texts, status, model_name)


def _finalize_result(
    trace_sess: Any,
    final_output: str,
    retrieved_texts: List[str],
    status: str,
    model_used: str,
    reasoning_content: str = "",
    reasoning_tokens: int = 0,
    usage_reported: bool = True,
    error_message: str = "",
) -> AgentExecutionResult:
    p_tok = sum(s.prompt_tokens for s in trace_sess.spans)
    c_tok = sum(s.completion_tokens for s in trace_sess.spans)
    gen_spans = [s for s in trace_sess.spans if s.span_type == "generation"]
    cost_verified = all(s.cost_verified for s in gen_spans) if gen_spans else True
    total_cost = round(sum(s.cost_usd for s in trace_sess.spans), 6) if cost_verified else 0.0
    total_latency = round(sum(s.duration_ms for s in trace_sess.spans), 2)
    return AgentExecutionResult(
        trace_id=trace_sess.trace_id,
        output_text=final_output,
        reasoning_content=reasoning_content,
        retrieval_context=retrieved_texts,
        status=status,
        error_message=error_message,
        model_used=model_used,
        latency_ms=total_latency,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=p_tok + c_tok,
        reasoning_tokens=reasoning_tokens,
        usage_reported=usage_reported,
        total_cost_usd=total_cost,
        cost_verified=cost_verified,
        langfuse_synced=trace_sess.langfuse_synced,
        langfuse_trace_id=trace_sess.external_id,
        langfuse_trace_url=trace_sess.langfuse_trace_url,
        langfuse_sync_error=trace_sess.langfuse_sync_error,
    )


def run_live_agent(
    tracer: AgentTracer,
    settings: AppSettings,
    agent: Dict[str, Any],
    query: str,
    model_override: Optional[str] = None,
    system_prompt_override: Optional[str] = None,
    prompt_version_tag: Optional[str] = None,
    use_kb_context: bool = True,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    stream: Optional[bool] = None,
    on_token: Optional[Callable[[str], None]] = None,
    session_id: str = "live-playground",
) -> AgentExecutionResult:
    """Execute a genuine Live Mode agent via NVIDIA/OpenAI/Ollama and record SQLite + Langfuse telemetry.

    Never substitutes mock responses if the live API fails.
    """
    provider, base_url, api_key, default_model = settings.get_active_llm_config()
    model_name = (model_override or default_model).strip()
    if not settings.has_live_llm() or not model_name:
        raise LiveInferenceError(
            None,
            f"Live Mode provider '{provider}' is not configured. Add credentials in Settings & Integrations.",
        )

    eff_temp = settings.gen.temperature if temperature is None else float(temperature)
    eff_top_p = settings.gen.top_p if top_p is None else float(top_p)
    eff_max_tok = settings.gen.max_tokens if max_tokens is None else int(max_tokens)
    eff_reason = settings.gen.reasoning_effort if reasoning_effort is None else reasoning_effort
    eff_stream = settings.gen.stream if stream is None else bool(stream)

    retrieved_texts: List[str] = []
    final_output = ""
    reasoning_text = ""
    reasoning_tokens = 0
    usage_reported = False
    status = "ok"
    err_msg = ""

    tags = ["live-mode", f"provider:{provider}", f"model:{model_name}"]
    if prompt_version_tag:
        tags.append(f"prompt:{prompt_version_tag}")

    with tracer.start_trace(
        agent_id=agent["id"],
        agent_name=agent["name"],
        model_used=model_name,
        input_text=query,
        session_id=session_id,
        environment="live",
        source="live_playground",
        tags=tags,
    ) as trace_sess:
        with trace_sess.span(
            "input_guardrail_check", span_type="guardrail", input_data={"query": query}
        ) as g_span:
            safe, g_msg = _check_guardrails(query)
            g_span.output_data = {"allowed": safe, "reason": g_msg}
            if not safe:
                final_output = "Request blocked by AgentLens safety guardrail."
                trace_sess.output_text = final_output
                return _finalize_result(trace_sess, final_output, [], "ok", model_name)

        if use_kb_context:
            with trace_sess.span(
                "kb_semantic_retriever", span_type="retriever", input_data={"query": query}
            ) as r_span:
                docs = retrieve_documents(query, top_k=2)
                retrieved_texts = [d["text"] for d in docs]
                r_span.output_data = {"doc_ids": [d["id"] for d in docs], "num_docs": len(docs)}
                trace_sess.retrieval_context = retrieved_texts

        system_prompt = system_prompt_override or (
            f"You are {agent['name']} ({agent.get('description', '')}). "
            "Provide accurate, concise, well-structured answers."
        )
        if retrieved_texts:
            context_block = "\n".join(f"- {c}" for c in retrieved_texts)
            user_msg = (
                f"Relevant Reference Context (use when applicable, otherwise answer from general knowledge):\n"
                f"{context_block}\n\nUser Question: {query}"
            )
        else:
            user_msg = query

        with trace_sess.span(
            name=f"{provider}_chat_completion",
            span_type="generation",
            model=model_name,
            input_data={
                "provider": provider,
                "base_url": base_url,
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "max_tokens": eff_max_tok,
                "reasoning_effort": eff_reason,
                "stream": eff_stream,
                "query": query,
            },
        ) as llm_span:
            try:
                comp = create_chat_completion(
                    provider=provider,
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    max_tokens=eff_max_tok,
                    reasoning_effort=eff_reason,
                    stream=eff_stream,
                    timeout_sec=settings.gen.timeout_sec,
                    on_token=on_token,
                )
                final_output = comp.content
                reasoning_text = comp.reasoning_content
                reasoning_tokens = comp.reasoning_tokens
                usage_reported = comp.usage_reported
                # Only record genuine API-reported tokens
                if comp.usage_reported:
                    llm_span.set_tokens(comp.prompt_tokens, comp.completion_tokens, model=model_name)
                else:
                    llm_span.model = model_name
                    llm_span.cost_verified = False
                llm_span.output_data = {
                    "answer": final_output,
                    "reasoning_tokens": reasoning_tokens,
                    "usage_reported": usage_reported,
                }
            except Exception as exc:
                status = "error"
                err_msg = str(exc)
                llm_span.status = "error"
                llm_span.status_message = err_msg
                llm_span.output_data = {"error": err_msg}
                trace_sess.status = "error"
                final_output = f"Live Inference Failed: {err_msg}"

        trace_sess.output_text = final_output
        trace_sess.metadata = {
            "provider": provider,
            "model": model_name,
            "usage_reported": usage_reported,
            "reasoning_tokens": reasoning_tokens,
        }

    return _finalize_result(
        trace_sess,
        final_output,
        retrieved_texts,
        status,
        model_name,
        reasoning_content=reasoning_text,
        reasoning_tokens=reasoning_tokens,
        usage_reported=usage_reported,
        error_message=err_msg,
    )
