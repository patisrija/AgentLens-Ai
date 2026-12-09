"""Python SDK for instrumenting and sending external AI agent executions to AgentLens AI."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import httpx


@dataclass
class SDKSpan:
    """Represents a captured span or tool call inside an external agent execution."""

    id: str
    parent_span_id: Optional[str]
    name: str
    span_type: str
    start_perf: float
    start_offset_ms: float
    model: Optional[str] = None
    status: str = "ok"
    status_message: str = ""
    input: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "span_type": self.span_type,
            "model": self.model,
            "status": self.status,
            "status_message": self.status_message,
            "input": self.input,
            "output": self.output,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "start_offset_ms": round(self.start_offset_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "metadata": self.metadata,
        }


class ExternalTraceRun:
    """Context-managed execution tracker capturing nested steps, tool calls, and outputs."""

    def __init__(
        self,
        client: "AgentLensExternalClient",
        input_text: str,
        model: Optional[str] = None,
        session_id: str = "external-sdk-session",
        retrieval_context: Optional[List[str]] = None,
        expected_output: str = "",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        run_evaluation: bool = True,
        eval_metrics: Optional[List[str]] = None,
        eval_mode: str = "demo_local",
    ) -> None:
        self._client = client
        self.input_text = input_text
        self.output_text = ""
        self.status = "ok"
        self.error_message = ""
        self.model = model
        self.session_id = session_id
        self.retrieval_context = retrieval_context or []
        self.expected_output = expected_output
        self.tags = tags or []
        self.metadata = metadata or {}
        self.run_evaluation = run_evaluation
        self.eval_metrics = eval_metrics or [
            "Answer Relevancy",
            "Hallucination Safety",
            "Latency SLA",
        ]
        self.eval_mode = eval_mode
        self.prompt_tokens: Optional[int] = None
        self.completion_tokens: Optional[int] = None
        self.total_tokens: Optional[int] = None
        self._t0 = time.perf_counter()
        self._spans: List[SDKSpan] = []
        self._stack: List[str] = []
        self.result: Optional[Dict[str, Any]] = None

    @contextmanager
    def step(
        self,
        name: str,
        span_type: str = "span",
        model: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Iterator[SDKSpan]:
        """Record a nested step (retriever, generation, agent, guardrail, chain, or span)."""
        t_start = time.perf_counter()
        offset_ms = (t_start - self._t0) * 1000.0
        parent_id = self._stack[-1] if self._stack else None
        sp = SDKSpan(
            id=f"sp_{uuid.uuid4().hex[:12]}",
            parent_span_id=parent_id,
            name=name,
            span_type=span_type,
            start_perf=t_start,
            start_offset_ms=offset_ms,
            model=model,
            input=input_data or {},
        )
        self._spans.append(sp)
        self._stack.append(sp.id)
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.status_message = str(exc)
            self.status = "error"
            self.error_message = str(exc)
            raise
        finally:
            sp.duration_ms = max(0.5, (time.perf_counter() - t_start) * 1000.0)
            if sp.status == "error":
                self.status = "error"
            self._stack.pop()

    @contextmanager
    def tool_call(
        self,
        name: str,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Iterator[SDKSpan]:
        """Convenience wrapper for recording a nested tool execution span."""
        with self.step(name=name, span_type="tool", input_data=input_data) as sp:
            yield sp

    def set_output(
        self,
        output_text: str,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        retrieval_context: Optional[List[str]] = None,
    ) -> None:
        """Set final output and genuine token usage (if reported by the external model)."""
        self.output_text = output_text
        if prompt_tokens is not None:
            self.prompt_tokens = int(prompt_tokens)
        if completion_tokens is not None:
            self.completion_tokens = int(completion_tokens)
        if total_tokens is not None:
            self.total_tokens = int(total_tokens)
        if retrieval_context is not None:
            self.retrieval_context = retrieval_context


class AgentLensExternalClient:
    """Official Python SDK client for external AI agents reporting into AgentLens AI."""

    def __init__(
        self,
        base_url: str,
        agent_id: str,
        api_key: str,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id.strip()
        self.api_key = api_key.strip()
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def test_connection(self) -> Dict[str, Any]:
        """Verify ingestion API reachability and Bearer token authentication."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/v1/agents/{self.agent_id}/ping",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_status(self) -> Dict[str, Any]:
        """Fetch current registration and connection status for this external agent."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/api/v1/agents/{self.agent_id}/status",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def submit_execution(
        self,
        *,
        input_text: str,
        output_text: str,
        latency_ms: float,
        status: str = "ok",
        error_message: str = "",
        model: Optional[str] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        retrieval_context: Optional[List[str]] = None,
        expected_output: str = "",
        spans: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        session_id: str = "external-sdk-session",
        source: str = "external_sdk",
        run_evaluation: bool = True,
        eval_metrics: Optional[List[str]] = None,
        eval_mode: str = "demo_local",
    ) -> Dict[str, Any]:
        """Submit a completed external agent execution to AgentLens AI."""
        payload: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "input": input_text,
            "output": output_text,
            "status": status,
            "error_message": error_message,
            "latency_ms": float(latency_ms),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "retrieval_context": retrieval_context or [],
            "expected_output": expected_output,
            "spans": spans or [],
            "metadata": metadata or {},
            "tags": tags or [],
            "session_id": session_id,
            "source": source,
            "run_evaluation": run_evaluation,
            "eval_metrics": eval_metrics
            or ["Answer Relevancy", "Hallucination Safety", "Latency SLA"],
            "eval_mode": eval_mode,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/v1/traces",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    @contextmanager
    def trace_execution(
        self,
        *,
        input_text: str,
        model: Optional[str] = None,
        session_id: str = "external-sdk-session",
        retrieval_context: Optional[List[str]] = None,
        expected_output: str = "",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        run_evaluation: bool = True,
        eval_metrics: Optional[List[str]] = None,
        eval_mode: str = "demo_local",
    ) -> Iterator[ExternalTraceRun]:
        """Context manager that times execution, captures nested spans, and submits on exit."""
        run = ExternalTraceRun(
            client=self,
            input_text=input_text,
            model=model,
            session_id=session_id,
            retrieval_context=retrieval_context,
            expected_output=expected_output,
            tags=tags,
            metadata=metadata,
            run_evaluation=run_evaluation,
            eval_metrics=eval_metrics,
            eval_mode=eval_mode,
        )
        try:
            yield run
        finally:
            total_ms = max(1.0, (time.perf_counter() - run._t0) * 1000.0)
            run.result = self.submit_execution(
                input_text=run.input_text,
                output_text=run.output_text,
                latency_ms=round(total_ms, 2),
                status=run.status,
                error_message=run.error_message,
                model=run.model,
                prompt_tokens=run.prompt_tokens,
                completion_tokens=run.completion_tokens,
                total_tokens=run.total_tokens,
                retrieval_context=run.retrieval_context,
                expected_output=run.expected_output,
                spans=[s.to_payload() for s in run._spans],
                metadata=run.metadata,
                tags=run.tags,
                session_id=run.session_id,
                source="external_sdk",
                run_evaluation=run.run_evaluation,
                eval_metrics=run.eval_metrics,
                eval_mode=run.eval_mode,
            )
