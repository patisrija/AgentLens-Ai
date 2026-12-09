"""Validation, ingestion, Langfuse v5 forwarding, and DeepEval evaluation for external agents."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src.config import AppSettings, estimate_cost_usd
from src.db.repository import AgentLensRepository, new_id, utc_now_iso
from src.evaluation.metrics import AVAILABLE_METRIC_NAMES, evaluate_single_trace
from src.observability.langfuse_client import LangfuseAdapter


ALLOWED_SPAN_TYPES = {
    "agent",
    "span",
    "tool",
    "generation",
    "llm",
    "retriever",
    "guardrail",
    "chain",
    "embedding",
    "evaluator",
}


class ExternalSpanPayload(BaseModel):
    """Nested step or tool call reported by an external agent."""

    id: Optional[str] = None
    parent_span_id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=200)
    span_type: str = Field(default="span")
    model: Optional[str] = None
    status: Literal["ok", "error"] = "ok"
    status_message: str = ""
    input: Dict[str, Any] = Field(default_factory=dict)
    output: Dict[str, Any] = Field(default_factory=dict)
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    start_offset_ms: float = Field(default=0.0, ge=0.0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("span_type")
    @classmethod
    def normalize_span_type(cls, v: str) -> str:
        low = (v or "span").strip().lower()
        if low == "llm":
            return "generation"
        return low if low in ALLOWED_SPAN_TYPES else "span"


class ExternalTraceRequest(BaseModel):
    """Execution telemetry payload submitted by an external Python SDK or HTTP client."""

    agent_id: str = Field(..., min_length=1, max_length=120)
    input: str = Field(..., min_length=1)
    output: str = Field(default="")
    status: Literal["ok", "error"] = "ok"
    error_message: str = ""
    latency_ms: float = Field(..., ge=0.0)
    model: Optional[str] = None
    session_id: str = Field(default="external-session")
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    retrieval_context: List[str] = Field(default_factory=list)
    expected_output: str = ""
    spans: List[ExternalSpanPayload] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    source: Literal["external_sdk", "external_http"] = "external_http"
    run_evaluation: bool = True
    eval_metrics: List[str] = Field(
        default_factory=lambda: ["Answer Relevancy", "Hallucination Safety", "Latency SLA"]
    )
    eval_mode: Literal["demo_local", "deepeval_llm"] = "demo_local"


def ingest_external_execution(
    repo: AgentLensRepository,
    settings: AppSettings,
    payload: ExternalTraceRequest,
) -> Dict[str, Any]:
    """Persist external execution + nested spans, sync to Langfuse v5, and run DeepEval checks."""
    agent = repo.get_agent(payload.agent_id)
    if not agent or not agent.get("is_external"):
        raise ValueError(f"External agent '{payload.agent_id}' is not registered.")

    # Scope persistence strictly to the registered external agent's workspace
    ws_id = str(agent.get("workspace_id") or "ws_demo")
    repo = AgentLensRepository(repo.db_path, workspace_id=ws_id)

    trace_id = new_id("tr")
    started_at = utc_now_iso()
    model_used = (payload.model or agent.get("model") or "external-agent").strip()

    # Build nested spans without fabricating token usage
    span_dicts: List[Dict[str, Any]] = []
    span_prompt_sum = 0
    span_comp_sum = 0
    any_span_usage = False

    for sp in payload.spans:
        p_tok = sp.prompt_tokens if sp.prompt_tokens is not None else 0
        c_tok = sp.completion_tokens if sp.completion_tokens is not None else 0
        if sp.prompt_tokens is not None or sp.completion_tokens is not None:
            any_span_usage = True
        span_prompt_sum += p_tok
        span_comp_sum += c_tok

        sp_cost, _ = estimate_cost_usd(sp.model or model_used, p_tok, c_tok)
        span_dicts.append(
            {
                "id": sp.id or new_id("sp"),
                "parent_span_id": sp.parent_span_id,
                "name": sp.name,
                "span_type": sp.span_type,
                "model": sp.model or (model_used if sp.span_type == "generation" else None),
                "status": sp.status,
                "status_message": sp.status_message,
                "input": sp.input,
                "output": sp.output,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": sp_cost or 0.0,
                "start_offset_ms": round(sp.start_offset_ms, 2),
                "duration_ms": round(sp.duration_ms, 2),
                "metadata": sp.metadata,
            }
        )

    # Strictly preserve reported tokens; never fabricate when omitted
    usage_reported = (
        payload.prompt_tokens is not None
        or payload.completion_tokens is not None
        or payload.total_tokens is not None
        or any_span_usage
    )
    prompt_tokens = (
        payload.prompt_tokens
        if payload.prompt_tokens is not None
        else span_prompt_sum
    )
    completion_tokens = (
        payload.completion_tokens
        if payload.completion_tokens is not None
        else span_comp_sum
    )
    total_tokens = (
        payload.total_tokens
        if payload.total_tokens is not None
        else (prompt_tokens + completion_tokens)
    )

    cost_est, cost_verified = estimate_cost_usd(model_used, prompt_tokens, completion_tokens)
    metadata = dict(payload.metadata)
    metadata["external_origin"] = True
    metadata["usage_reported"] = usage_reported
    if payload.error_message:
        metadata["error_message"] = payload.error_message

    tags = sorted(set(payload.tags + ["external-agent", payload.source]))
    trace_payload: Dict[str, Any] = {
        "id": trace_id,
        "external_id": None,
        "agent_id": payload.agent_id,
        "agent_name": agent["name"],
        "model_used": model_used,
        "session_id": payload.session_id,
        "environment": "external",
        "status": payload.status,
        "input_text": payload.input,
        "output_text": payload.output if payload.output else payload.error_message,
        "retrieval_context": payload.retrieval_context,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": cost_est or 0.0,
        "cost_verified": cost_verified,
        "latency_ms": round(payload.latency_ms, 2),
        "source": payload.source,
        "langfuse_synced": False,
        "langfuse_trace_url": "",
        "langfuse_sync_error": "",
        "tags": tags,
        "metadata": metadata,
        "started_at": started_at,
    }

    # Forward genuine external execution to Langfuse v5 when configured
    if settings.has_langfuse():
        lf = LangfuseAdapter(settings)
        ext_id, lf_url, lf_err = lf.emit_trace(trace_payload, span_dicts)
        if ext_id:
            trace_payload["external_id"] = ext_id
            trace_payload["langfuse_synced"] = True
            trace_payload["langfuse_trace_url"] = lf_url or ""
        else:
            trace_payload["langfuse_sync_error"] = lf_err
    else:
        trace_payload["langfuse_sync_error"] = "Langfuse credentials not configured."

    repo.insert_trace(trace_payload, span_dicts)
    repo.mark_external_agent_connected(payload.agent_id, trace_id, started_at)

    # Run configured DeepEval metrics on captured output
    eval_results: List[Dict[str, Any]] = []
    judge_label = ""
    if payload.run_evaluation:
        valid_metrics = [m for m in payload.eval_metrics if m in AVAILABLE_METRIC_NAMES]
        if valid_metrics:
            eval_mode = (
                "deepeval_llm"
                if (payload.eval_mode == "deepeval_llm" and settings.has_live_llm())
                else "demo_local"
            )
            eval_results, judge_label = evaluate_single_trace(
                input_text=payload.input,
                actual_output=trace_payload["output_text"],
                expected_output=payload.expected_output,
                retrieval_context=payload.retrieval_context,
                latency_ms=payload.latency_ms,
                metric_names=valid_metrics,
                settings=settings,
                eval_mode=eval_mode,
            )
            repo.save_external_trace_evals(trace_id, payload.agent_id, eval_results, judge_label)
            if trace_payload["langfuse_synced"] and trace_payload["external_id"]:
                lf = LangfuseAdapter(settings)
                for ev in eval_results:
                    lf.push_score(
                        trace_id=trace_payload["external_id"],
                        name=ev["metric_name"],
                        value=ev["score"],
                        comment=ev["reason"],
                    )

    return {
        "trace_id": trace_id,
        "agent_id": payload.agent_id,
        "status": payload.status,
        "environment": "external",
        "source": payload.source,
        "span_count": len(span_dicts),
        "usage_reported": usage_reported,
        "total_tokens": total_tokens,
        "langfuse_synced": trace_payload["langfuse_synced"],
        "langfuse_trace_id": trace_payload["external_id"],
        "langfuse_trace_url": trace_payload["langfuse_trace_url"],
        "langfuse_sync_error": trace_payload["langfuse_sync_error"],
        "judge_model": judge_label,
        "eval_results": eval_results,
    }
