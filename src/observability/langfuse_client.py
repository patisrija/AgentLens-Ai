"""Langfuse v5 SDK wrapper and Langfuse-format JSON import/export."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from langfuse import Langfuse

from src.config import AppSettings


class LangfuseAdapter:
    """Adapter around Langfuse Python SDK v5.3+."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._client: Optional[Langfuse] = None
        self._client_sig: Optional[Tuple[str, str, str, bool]] = None

    def _get_client(self) -> Optional[Langfuse]:
        if not self.settings.has_langfuse():
            return None
        sig = (
            self.settings.langfuse_public_key.strip(),
            self.settings.langfuse_secret_key.strip(),
            self.settings.langfuse_base_url.strip(),
            bool(self.settings.demo_mode),
        )
        if self._client is None or self._client_sig != sig:
            self._client = Langfuse(
                public_key=sig[0],
                secret_key=sig[1],
                base_url=sig[2],
                environment="demo" if self.settings.demo_mode else "production",
            )
            self._client_sig = sig
        return self._client

    def test_connection(self) -> Tuple[bool, str]:
        """Verify Langfuse credentials using Langfuse v5 auth_check() and observations health probe."""
        if not self.settings.has_langfuse():
            return False, "Missing Langfuse Public Key, Secret Key, or Base URL."
        try:
            client = self._get_client()
            if client is None:
                return False, "Failed to initialize Langfuse client."
            ok = bool(client.auth_check())
            if not ok:
                return False, "Langfuse auth_check() returned False. Verify Public/Secret keys and Base URL."
            # Verify observations API access too
            client.api.observations.get_many(limit=1)
            return True, f"Connected and authenticated to Langfuse at {self.settings.langfuse_base_url}"
        except Exception as exc:
            return False, f"Langfuse connection/auth error ({type(exc).__name__}): {exc}"

    def emit_trace(
        self, trace: Dict[str, Any], spans: List[Dict[str, Any]]
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Forward a completed trace and its nested spans to Langfuse v5 via OpenTelemetry observations.

        Returns (langfuse_trace_id, langfuse_trace_url, error_message).
        """
        client = self._get_client()
        if client is None:
            return None, None, "Langfuse credentials not configured."
        try:
            root_name = f"agentlens:{trace.get('agent_name') or trace['agent_id']}"
            with client.start_as_current_observation(
                name=root_name,
                as_type="agent",
                input=trace.get("input_text"),
                output=trace.get("output_text"),
                metadata={
                    "agent_id": trace.get("agent_id"),
                    "model_used": trace.get("model_used"),
                    "session_id": trace.get("session_id"),
                    "tags": trace.get("tags", []),
                    "source": trace.get("source", "live_playground"),
                },
            ) as root_obs:
                trace_id = client.get_current_trace_id()
                for sp in spans:
                    as_type = sp.get("span_type", "span")
                    if as_type not in {
                        "span",
                        "generation",
                        "agent",
                        "tool",
                        "chain",
                        "retriever",
                        "evaluator",
                        "embedding",
                        "guardrail",
                    }:
                        as_type = "span"
                    kwargs: Dict[str, Any] = {
                        "name": sp.get("name", "step"),
                        "as_type": as_type,
                        "input": sp.get("input"),
                        "output": sp.get("output"),
                        "level": "ERROR" if sp.get("status") == "error" else "DEFAULT",
                        "status_message": sp.get("status_message") or None,
                        "metadata": sp.get("metadata"),
                    }
                    if as_type == "generation":
                        kwargs["model"] = sp.get("model")
                        p_tok = int(sp.get("prompt_tokens", 0) or 0)
                        c_tok = int(sp.get("completion_tokens", 0) or 0)
                        if p_tok > 0 or c_tok > 0:
                            kwargs["usage_details"] = {"input": p_tok, "output": c_tok}
                        if sp.get("cost_usd", 0.0) and float(sp["cost_usd"]) > 0:
                            kwargs["cost_details"] = {"total": float(sp["cost_usd"])}
                    obs = client.start_observation(**kwargs)
                    obs.end()
                root_obs.update(output=trace.get("output_text"))
            client.flush()
            trace_url = ""
            if trace_id:
                try:
                    trace_url = client.get_trace_url(trace_id=trace_id) or ""
                except Exception:
                    trace_url = f"{self.settings.langfuse_base_url.rstrip('/')}/trace/{trace_id}"
            return trace_id, trace_url, ""
        except Exception as exc:
            return None, None, f"Langfuse trace sync failed ({type(exc).__name__}): {exc}"

    def push_score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: str = "",
    ) -> Tuple[bool, str]:
        """Push an evaluation score back to Langfuse v5 via create_score()."""
        client = self._get_client()
        if client is None or not trace_id:
            return False, "Langfuse client or trace_id missing."
        try:
            client.create_score(
                trace_id=trace_id,
                name=name,
                value=float(value),
                data_type="NUMERIC",
                comment=comment[:500] if comment else None,
            )
            client.flush()
            return True, ""
        except Exception as exc:
            return False, f"Failed to push score to Langfuse: {exc}"

    def pull_recent_traces(self, limit: int = 25) -> Tuple[List[Dict[str, Any]], str]:
        """Pull recent observations via Langfuse v5 api.observations.get_many() and group into traces."""
        client = self._get_client()
        if client is None:
            return [], "Langfuse credentials are not configured."
        try:
            response = client.api.observations.get_many(
                limit=min(max(limit * 4, 20), 100),
                fields="core,basic,io,usage,metadata",
            )
            observations = getattr(response, "data", []) or []
            grouped: Dict[str, List[Any]] = {}
            for obs in observations:
                tid = getattr(obs, "trace_id", None) or "unknown"
                grouped.setdefault(tid, []).append(obs)

            imported: List[Dict[str, Any]] = []
            for tid, obs_list in list(grouped.items())[:limit]:
                obs_sorted = sorted(
                    obs_list,
                    key=lambda o: str(getattr(o, "start_time", "")),
                )
                root = obs_sorted[0]
                start_dt = getattr(root, "start_time", None)
                total_in = 0
                total_out = 0
                total_cost = 0.0
                spans: List[Dict[str, Any]] = []
                any_error = False
                model_seen = ""

                for idx, o in enumerate(obs_sorted):
                    o_in = getattr(o, "input", {})
                    o_out = getattr(o, "output", {})
                    usage = getattr(o, "usage_details", None) or {}
                    p_tok = int(usage.get("input", 0) or 0)
                    c_tok = int(usage.get("output", 0) or 0)
                    cost = float(getattr(o, "total_cost", 0.0) or 0.0)
                    total_in += p_tok
                    total_out += c_tok
                    total_cost += cost
                    if getattr(o, "model", None):
                        model_seen = str(getattr(o, "model"))
                    lvl = str(getattr(o, "level", "DEFAULT") or "DEFAULT").upper()
                    status = "error" if lvl == "ERROR" else "ok"
                    if status == "error":
                        any_error = True

                    o_start = getattr(o, "start_time", None)
                    o_end = getattr(o, "end_time", None)
                    dur_ms = 0.0
                    offset_ms = 0.0
                    if o_start and o_end:
                        dur_ms = max(0.0, (o_end - o_start).total_seconds() * 1000.0)
                    if start_dt and o_start:
                        offset_ms = max(0.0, (o_start - start_dt).total_seconds() * 1000.0)

                    obs_type = str(getattr(o, "type", "SPAN") or "SPAN").lower()
                    spans.append(
                        {
                            "id": str(getattr(o, "id", f"lf_sp_{idx}")),
                            "parent_span_id": getattr(o, "parent_observation_id", None),
                            "name": str(getattr(o, "name", f"step_{idx}")),
                            "span_type": obs_type,
                            "model": getattr(o, "model", None),
                            "status": status,
                            "status_message": str(getattr(o, "status_message", "") or ""),
                            "input": o_in if isinstance(o_in, dict) else {"value": o_in},
                            "output": o_out if isinstance(o_out, dict) else {"value": o_out},
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "cost_usd": cost,
                            "start_offset_ms": round(offset_ms, 2),
                            "duration_ms": round(dur_ms, 2),
                            "metadata": getattr(o, "metadata", {}) or {},
                        }
                    )

                total_latency = max((s["start_offset_ms"] + s["duration_ms"]) for s in spans) if spans else 0.0
                root_in = getattr(root, "input", "")
                last_out = getattr(obs_sorted[-1], "output", "")
                trace_url = f"{self.settings.langfuse_base_url.rstrip('/')}/trace/{tid}"
                imported.append(
                    {
                        "external_id": tid,
                        "model_used": model_seen,
                        "status": "error" if any_error else "ok",
                        "input_text": root_in if isinstance(root_in, str) else json.dumps(root_in),
                        "output_text": last_out if isinstance(last_out, str) else json.dumps(last_out),
                        "prompt_tokens": total_in,
                        "completion_tokens": total_out,
                        "total_tokens": total_in + total_out,
                        "total_cost_usd": round(total_cost, 6),
                        "cost_verified": total_cost > 0,
                        "latency_ms": round(total_latency, 2),
                        "source": "langfuse",
                        "environment": "live",
                        "langfuse_synced": True,
                        "langfuse_trace_url": trace_url,
                        "langfuse_sync_error": "",
                        "tags": ["langfuse-cloud"],
                        "started_at": start_dt.isoformat() if start_dt else None,
                        "spans": spans,
                    }
                )
            return imported, f"Pulled {len(imported)} trace(s) from Langfuse."
        except Exception as exc:
            return [], f"Failed to pull traces from Langfuse: {exc}"


def export_trace_to_langfuse_json(trace: Dict[str, Any]) -> str:
    """Serialize a stored trace and its spans in Langfuse-compatible JSON format."""
    payload = {
        "schema": "agentlens.langfuse.v5",
        "trace": {
            "id": trace["id"],
            "external_id": trace.get("external_id"),
            "langfuse_synced": trace.get("langfuse_synced", False),
            "langfuse_trace_url": trace.get("langfuse_trace_url", ""),
            "agent_id": trace["agent_id"],
            "agent_name": trace.get("agent_name"),
            "model_used": trace.get("model_used") or trace.get("agent_model"),
            "session_id": trace.get("session_id"),
            "environment": trace.get("environment"),
            "status": trace.get("status"),
            "input": trace.get("input_text"),
            "output": trace.get("output_text"),
            "retrieval_context": trace.get("retrieval_context", []),
            "usage": {
                "input": trace.get("prompt_tokens", 0),
                "output": trace.get("completion_tokens", 0),
                "total": trace.get("total_tokens", 0),
                "total_cost_usd": trace.get("total_cost_usd", 0.0),
                "cost_verified": trace.get("cost_verified", True),
            },
            "latency_ms": trace.get("latency_ms", 0.0),
            "tags": trace.get("tags", []),
            "started_at": trace.get("started_at"),
        },
        "observations": [
            {
                "id": sp["id"],
                "parent_observation_id": sp.get("parent_span_id"),
                "name": sp["name"],
                "type": sp.get("span_type", "span").upper(),
                "model": sp.get("model"),
                "level": "ERROR" if sp.get("status") == "error" else "DEFAULT",
                "status_message": sp.get("status_message", ""),
                "input": sp.get("input", {}),
                "output": sp.get("output", {}),
                "usage_details": {
                    "input": sp.get("prompt_tokens", 0),
                    "output": sp.get("completion_tokens", 0),
                },
                "cost_usd": sp.get("cost_usd", 0.0),
                "start_offset_ms": sp.get("start_offset_ms", 0.0),
                "duration_ms": sp.get("duration_ms", 0.0),
            }
            for sp in trace.get("spans", [])
        ],
    }
    return json.dumps(payload, indent=2)


def parse_langfuse_json_import(raw_json: str, fallback_agent_id: str) -> Dict[str, Any]:
    """Parse an exported Langfuse-compatible JSON payload into internal trace + spans dicts."""
    data = json.loads(raw_json)
    tr = data.get("trace", data)
    observations = data.get("observations", data.get("spans", []))

    usage = tr.get("usage", {})
    p_tok = int(usage.get("input", tr.get("prompt_tokens", 0)) or 0)
    c_tok = int(usage.get("output", tr.get("completion_tokens", 0)) or 0)
    t_tok = int(usage.get("total", p_tok + c_tok) or (p_tok + c_tok))
    cost = float(usage.get("total_cost_usd", tr.get("total_cost_usd", 0.0)) or 0.0)

    spans: List[Dict[str, Any]] = []
    for idx, obs in enumerate(observations):
        u = obs.get("usage_details", {})
        spans.append(
            {
                "id": obs.get("id") or f"imp_sp_{idx}",
                "parent_span_id": obs.get("parent_observation_id") or obs.get("parent_span_id"),
                "name": obs.get("name", f"step_{idx}"),
                "span_type": str(obs.get("type", obs.get("span_type", "span"))).lower(),
                "model": obs.get("model"),
                "status": "error"
                if str(obs.get("level", obs.get("status", "ok"))).upper() == "ERROR"
                else "ok",
                "status_message": obs.get("status_message", ""),
                "input": obs.get("input", {}),
                "output": obs.get("output", {}),
                "prompt_tokens": int(u.get("input", obs.get("prompt_tokens", 0)) or 0),
                "completion_tokens": int(u.get("output", obs.get("completion_tokens", 0)) or 0),
                "cost_usd": float(obs.get("cost_usd", 0.0) or 0.0),
                "start_offset_ms": float(obs.get("start_offset_ms", 0.0) or 0.0),
                "duration_ms": float(obs.get("duration_ms", 0.0) or 0.0),
                "metadata": obs.get("metadata", {}),
            }
        )

    trace_dict = {
        "external_id": tr.get("external_id") or tr.get("id"),
        "agent_id": tr.get("agent_id") or fallback_agent_id,
        "model_used": tr.get("model_used", ""),
        "session_id": tr.get("session_id", "imported-session"),
        "environment": tr.get("environment", "imported"),
        "status": tr.get("status", "ok"),
        "input_text": str(tr.get("input") or tr.get("input_text") or ""),
        "output_text": str(tr.get("output") or tr.get("output_text") or ""),
        "retrieval_context": tr.get("retrieval_context", []),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "total_cost_usd": cost,
        "cost_verified": bool(usage.get("cost_verified", cost > 0)),
        "latency_ms": float(tr.get("latency_ms", 0.0) or 0.0),
        "source": "imported",
        "langfuse_synced": False,
        "langfuse_trace_url": "",
        "langfuse_sync_error": "",
        "tags": list(set(tr.get("tags", []) + ["json-import"])),
        "started_at": tr.get("started_at"),
    }
    return {"trace": trace_dict, "spans": spans}
