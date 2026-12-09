"""Unified trace and span recorder for AgentLens AI."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import tiktoken

from src.config import AppSettings, estimate_cost_usd
from src.db.repository import AgentLensRepository, new_id, utc_now_iso
from src.observability.langfuse_client import LangfuseAdapter


try:
    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base for local Demo Mode."""
    if not text:
        return 0
    if _ENCODING is not None:
        try:
            return len(_ENCODING.encode(text))
        except Exception:
            pass
    return max(1, int(len(text.split()) * 1.35))


@dataclass
class ActiveSpan:
    """Mutable state for an in-flight span."""

    id: str
    parent_span_id: Optional[str]
    name: str
    span_type: str
    start_perf: float
    start_offset_ms: float
    model: Optional[str] = None
    status: str = "ok"
    status_message: str = ""
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cost_verified: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    def set_tokens(
        self, prompt_tokens: int, completion_tokens: int, model: Optional[str] = None
    ) -> None:
        self.prompt_tokens = int(prompt_tokens)
        self.completion_tokens = int(completion_tokens)
        if model:
            self.model = model
        est, verified = estimate_cost_usd(
            self.model, self.prompt_tokens, self.completion_tokens
        )
        self.cost_usd = est or 0.0
        self.cost_verified = verified

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "span_type": self.span_type,
            "model": self.model,
            "status": self.status,
            "status_message": self.status_message,
            "input": self.input_data,
            "output": self.output_data,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "start_offset_ms": round(self.start_offset_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "metadata": self.metadata,
        }


class TraceSession:
    """Captures nested spans for a single agent execution."""

    def __init__(
        self,
        trace_id: str,
        agent_id: str,
        agent_name: str,
        model_used: str,
        input_text: str,
        session_id: str,
        environment: str,
        source: str,
        tags: Optional[List[str]] = None,
    ) -> None:
        self.trace_id = trace_id
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.model_used = model_used
        self.input_text = input_text
        self.output_text = ""
        self.retrieval_context: List[str] = []
        self.session_id = session_id
        self.environment = environment
        self.source = source
        self.tags = tags or []
        self.metadata: Dict[str, Any] = {}
        self.status = "ok"
        self.started_at = utc_now_iso()
        self.t0 = time.perf_counter()
        self.spans: List[ActiveSpan] = []
        self._stack: List[str] = []
        self.external_id: Optional[str] = None
        self.langfuse_synced: bool = False
        self.langfuse_trace_url: str = ""
        self.langfuse_sync_error: str = ""

    @contextmanager
    def span(
        self,
        name: str,
        span_type: str = "span",
        model: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Iterator[ActiveSpan]:
        start_perf = time.perf_counter()
        offset_ms = (start_perf - self.t0) * 1000.0
        parent_id = self._stack[-1] if self._stack else None
        sp = ActiveSpan(
            id=new_id("sp"),
            parent_span_id=parent_id,
            name=name,
            span_type=span_type,
            start_perf=start_perf,
            start_offset_ms=offset_ms,
            model=model,
            input_data=input_data or {},
        )
        self.spans.append(sp)
        self._stack.append(sp.id)
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.status_message = str(exc)
            self.status = "error"
            raise
        finally:
            sp.duration_ms = max(0.5, (time.perf_counter() - start_perf) * 1000.0)
            if sp.status == "error":
                self.status = "error"
            self._stack.pop()


class AgentTracer:
    """Manages TraceSession lifecycle and persists to SQLite + genuine Langfuse v5 delivery."""

    def __init__(self, repo: AgentLensRepository, settings: AppSettings) -> None:
        self.repo = repo
        self.settings = settings
        self.langfuse = LangfuseAdapter(settings)

    @contextmanager
    def start_trace(
        self,
        agent_id: str,
        agent_name: str,
        input_text: str,
        model_used: str = "",
        session_id: str = "playground-session",
        environment: Optional[str] = None,
        source: str = "playground",
        tags: Optional[List[str]] = None,
    ) -> Iterator[TraceSession]:
        env = environment or ("demo" if self.settings.demo_mode else "live")
        sess = TraceSession(
            trace_id=new_id("tr"),
            agent_id=agent_id,
            agent_name=agent_name,
            model_used=model_used,
            input_text=input_text,
            session_id=session_id,
            environment=env,
            source=source,
            tags=tags or [],
        )
        try:
            yield sess
        except Exception:
            sess.status = "error"
            raise
        finally:
            total_ms = max(1.0, (time.perf_counter() - sess.t0) * 1000.0)
            span_dicts = [s.to_dict() for s in sess.spans]
            prompt_tokens = sum(s.prompt_tokens for s in sess.spans)
            completion_tokens = sum(s.completion_tokens for s in sess.spans)
            gen_spans = [s for s in sess.spans if s.span_type == "generation"]
            cost_verified = all(s.cost_verified for s in gen_spans) if gen_spans else True
            total_cost = round(sum(s.cost_usd for s in sess.spans), 6) if cost_verified else 0.0

            trace_payload: Dict[str, Any] = {
                "id": sess.trace_id,
                "external_id": None,
                "agent_id": sess.agent_id,
                "agent_name": sess.agent_name,
                "model_used": sess.model_used,
                "session_id": sess.session_id,
                "environment": sess.environment,
                "status": sess.status,
                "input_text": sess.input_text,
                "output_text": sess.output_text,
                "retrieval_context": sess.retrieval_context,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "total_cost_usd": total_cost,
                "cost_verified": cost_verified,
                "latency_ms": round(total_ms, 2),
                "source": sess.source,
                "langfuse_synced": False,
                "langfuse_trace_url": "",
                "langfuse_sync_error": "",
                "tags": sess.tags,
                "metadata": sess.metadata,
                "started_at": sess.started_at,
            }

            if sess.environment == "live" and self.settings.has_langfuse():
                ext_id, lf_url, lf_err = self.langfuse.emit_trace(trace_payload, span_dicts)
                if ext_id:
                    trace_payload["external_id"] = ext_id
                    trace_payload["langfuse_synced"] = True
                    trace_payload["langfuse_trace_url"] = lf_url or ""
                    sess.external_id = ext_id
                    sess.langfuse_synced = True
                    sess.langfuse_trace_url = lf_url or ""
                else:
                    trace_payload["langfuse_synced"] = False
                    trace_payload["langfuse_sync_error"] = lf_err
                    sess.langfuse_sync_error = lf_err
            elif sess.environment == "live":
                trace_payload["langfuse_sync_error"] = "Langfuse credentials not configured."
                sess.langfuse_sync_error = "Langfuse credentials not configured."

            self.repo.insert_trace(trace_payload, span_dicts)
