"""Workspace-isolated PostgreSQL repository queries and persistence helpers for AgentLens AI."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.db.database import get_connection, resolve_db_target


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    """Generate a compact readable unique identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class AgentLensRepository:
    """Workspace-scoped data access layer for agents, traces, evaluations, prompts, and reports."""

    def __init__(self, db_path: Any = None, workspace_id: str = "ws_demo") -> None:
        self.db_path = resolve_db_target(db_path)
        self.workspace_id = workspace_id or "ws_demo"

    def _ws(self, workspace_id: Optional[str]) -> str:
        return workspace_id or self.workspace_id

    # --- Application Settings (Non-Secret Only, Scoped per Workspace) ---
    def save_app_settings(
        self, settings_dict: Dict[str, Any], workspace_id: Optional[str] = None
    ) -> None:
        ws = self._ws(workspace_id)
        key = f"runtime_preferences:{ws}"
        ts = utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (key) DO UPDATE SET
                    value_json = EXCLUDED.value_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (key, json.dumps(settings_dict), ts),
            )

    def load_app_settings(self, workspace_id: Optional[str] = None) -> Dict[str, Any]:
        ws = self._ws(workspace_id)
        key = f"runtime_preferences:{ws}"
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = %s",
                (key,),
            ).fetchone()
            if not row and ws == "ws_demo":
                row = conn.execute(
                    "SELECT value_json FROM app_settings WHERE key = %s",
                    ("runtime_preferences",),
                ).fetchone()
            if not row:
                return {}
            try:
                data = json.loads(row["value_json"])
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

    # --- Built-in & Custom Agents ---
    def upsert_agent(
        self,
        agent_id: str,
        name: str,
        description: str,
        model: str,
        prompt_version: str,
        agent_type: str,
        provider: str = "demo",
        created_at: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> None:
        ts = created_at or utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, workspace_id, name, description, provider, model, prompt_version, agent_type, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    description = EXCLUDED.description,
                    provider = EXCLUDED.provider,
                    model = EXCLUDED.model,
                    prompt_version = EXCLUDED.prompt_version,
                    agent_type = EXCLUDED.agent_type
                """,
                (agent_id, ws, name, description, provider, model, prompt_version, agent_type, ts),
            )

    def update_agent(
        self,
        agent_id: str,
        name: str,
        description: str,
        agent_type: str,
        model: str,
        provider: str = "demo",
        prompt_version: str = "v1.0",
        endpoint_url: str = "",
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE agents
                SET name = %s, description = %s, agent_type = %s, model = %s,
                    provider = %s, prompt_version = %s, endpoint_url = %s
                WHERE id = %s AND workspace_id = %s
                """,
                (
                    name,
                    description,
                    agent_type,
                    model,
                    provider,
                    prompt_version,
                    endpoint_url,
                    agent_id,
                    self.workspace_id,
                ),
            )

    def delete_agent(self, agent_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "DELETE FROM agents WHERE id = %s AND workspace_id = %s",
                (agent_id, self.workspace_id),
            )

    def list_agents(
        self,
        include_external: bool = True,
        external_only: bool = False,
        workspace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        query = "SELECT * FROM agents WHERE workspace_id = %s"
        params: List[Any] = [ws]
        if external_only:
            query += " AND is_external = 1"
        elif not include_external:
            query += " AND is_external = 0"
        query += " ORDER BY name ASC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM agents WHERE id = %s", (agent_id,)
            ).fetchone()
            return dict(row) if row else None

    # --- External Agents ---
    def register_external_agent(
        self,
        agent_id: str,
        name: str,
        description: str,
        agent_type: str,
        api_token_hash: str,
        token_prefix: str,
        endpoint_url: str = "",
        model: str = "external-agent",
        provider: str = "external",
        workspace_id: Optional[str] = None,
    ) -> None:
        ts = utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, workspace_id, name, description, provider, model, prompt_version, agent_type,
                    is_external, api_token_hash, token_prefix, endpoint_url,
                    connection_status, last_ping_at, last_seen_at, last_trace_id, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'external', %s, 1, %s, %s, %s, 'registered', '', '', '', %s)
                """,
                (
                    agent_id,
                    ws,
                    name,
                    description,
                    provider,
                    model,
                    agent_type,
                    api_token_hash,
                    token_prefix,
                    endpoint_url,
                    ts,
                ),
            )

    def rotate_external_agent_token(
        self, agent_id: str, api_token_hash: str, token_prefix: str
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE agents
                SET api_token_hash = %s, token_prefix = %s
                WHERE id = %s AND is_external = 1
                """,
                (api_token_hash, token_prefix, agent_id),
            )

    def record_external_ping(self, agent_id: str) -> None:
        ts = utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE agents
                SET last_ping_at = %s,
                    connection_status = CASE
                        WHEN connection_status = 'connected' THEN 'connected'
                        ELSE 'ping_ok'
                    END
                WHERE id = %s AND is_external = 1
                """,
                (ts, agent_id),
            )

    def mark_external_agent_connected(
        self, agent_id: str, trace_id: str, timestamp: Optional[str] = None
    ) -> None:
        ts = timestamp or utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE agents
                SET connection_status = 'connected',
                    last_seen_at = %s,
                    last_trace_id = %s
                WHERE id = %s AND is_external = 1
                """,
                (ts, trace_id, agent_id),
            )

    def list_external_agents(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    a.*,
                    COUNT(t.id) AS trace_count,
                    SUM(CASE WHEN t.status = 'error' THEN 1 ELSE 0 END) AS error_count,
                    COALESCE(AVG(t.latency_ms), 0.0) AS avg_latency_ms
                FROM agents a
                LEFT JOIN traces t ON a.id = t.agent_id AND t.environment = 'external'
                WHERE a.workspace_id = %s AND a.is_external = 1
                GROUP BY a.id
                ORDER BY a.created_at DESC
                """,
                (ws,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["trace_count"] = int(d.get("trace_count") or 0)
                d["error_count"] = int(d.get("error_count") or 0)
                d["avg_latency_ms"] = float(d.get("avg_latency_ms") or 0.0)
                out.append(d)
            return out

    def delete_external_agent(self, agent_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "DELETE FROM agents WHERE id = %s AND workspace_id = %s AND is_external = 1",
                (agent_id, self.workspace_id),
            )

    # --- Prompt Versions ---
    def upsert_prompt_version(
        self,
        name: str,
        agent_id: str,
        version_tag: str,
        system_prompt: str,
        user_template: str = "{query}",
        notes: str = "",
        prompt_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> str:
        pid = prompt_id or new_id("pv")
        ts = utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO prompt_versions (
                    id, workspace_id, name, agent_id, version_tag, system_prompt, user_template, notes, is_active, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, %s)
                ON CONFLICT (agent_id, version_tag) DO UPDATE SET
                    name = EXCLUDED.name,
                    system_prompt = EXCLUDED.system_prompt,
                    user_template = EXCLUDED.user_template,
                    notes = EXCLUDED.notes
                """,
                (pid, ws, name, agent_id, version_tag, system_prompt, user_template, notes, ts),
            )
            row = conn.execute(
                "SELECT id FROM prompt_versions WHERE agent_id = %s AND version_tag = %s",
                (agent_id, version_tag),
            ).fetchone()
            return str(row["id"])

    def list_prompt_versions(
        self, agent_id: Optional[str] = None, workspace_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        query = """
            SELECT pv.*, a.name AS agent_name
            FROM prompt_versions pv
            JOIN agents a ON pv.agent_id = a.id
            WHERE pv.workspace_id = %s
        """
        params: List[Any] = [ws]
        if agent_id and agent_id != "All":
            query += " AND pv.agent_id = %s"
            params.append(agent_id)
        query += " ORDER BY pv.created_at DESC, pv.version_tag DESC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    # --- Model Configurations (Non-Secret) ---
    def upsert_model_config(
        self,
        name: str,
        provider: str,
        model_id: str,
        base_url: str,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        reasoning_effort: str = "low",
        stream: bool = True,
        config_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> str:
        cid = config_id or new_id("mc")
        ts = utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO model_configs (
                    id, workspace_id, name, provider, model_id, base_url, temperature, top_p,
                    max_tokens, reasoning_effort, stream, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (workspace_id, name) DO UPDATE SET
                    provider = EXCLUDED.provider,
                    model_id = EXCLUDED.model_id,
                    base_url = EXCLUDED.base_url,
                    temperature = EXCLUDED.temperature,
                    top_p = EXCLUDED.top_p,
                    max_tokens = EXCLUDED.max_tokens,
                    reasoning_effort = EXCLUDED.reasoning_effort,
                    stream = EXCLUDED.stream
                """,
                (
                    cid,
                    ws,
                    name,
                    provider,
                    model_id,
                    base_url,
                    float(temperature),
                    float(top_p),
                    int(max_tokens),
                    reasoning_effort,
                    1 if stream else 0,
                    ts,
                ),
            )
            row = conn.execute(
                "SELECT id FROM model_configs WHERE workspace_id = %s AND name = %s",
                (ws, name),
            ).fetchone()
            return str(row["id"])

    def list_model_configs(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM model_configs WHERE workspace_id = %s ORDER BY name ASC",
                (ws,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Traces & Spans ---
    def insert_trace(self, trace: Dict[str, Any], spans: List[Dict[str, Any]]) -> str:
        trace_id = trace.get("id") or new_id("tr")
        ws = trace.get("workspace_id") or self.workspace_id
        with get_connection(self.db_path) as conn:
            if not trace.get("workspace_id"):
                ag_row = conn.execute(
                    "SELECT workspace_id FROM agents WHERE id = %s", (trace["agent_id"],)
                ).fetchone()
                if ag_row:
                    ws = ag_row["workspace_id"]
            conn.execute(
                """
                INSERT INTO traces (
                    id, workspace_id, external_id, agent_id, model_used, session_id, environment, status,
                    input_text, output_text, retrieval_context_json,
                    total_tokens, prompt_tokens, completion_tokens,
                    total_cost_usd, cost_verified, latency_ms, source,
                    langfuse_synced, langfuse_trace_url, langfuse_sync_error,
                    tags_json, metadata_json, started_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    workspace_id = EXCLUDED.workspace_id,
                    external_id = EXCLUDED.external_id,
                    agent_id = EXCLUDED.agent_id,
                    model_used = EXCLUDED.model_used,
                    session_id = EXCLUDED.session_id,
                    environment = EXCLUDED.environment,
                    status = EXCLUDED.status,
                    input_text = EXCLUDED.input_text,
                    output_text = EXCLUDED.output_text,
                    retrieval_context_json = EXCLUDED.retrieval_context_json,
                    total_tokens = EXCLUDED.total_tokens,
                    prompt_tokens = EXCLUDED.prompt_tokens,
                    completion_tokens = EXCLUDED.completion_tokens,
                    total_cost_usd = EXCLUDED.total_cost_usd,
                    cost_verified = EXCLUDED.cost_verified,
                    latency_ms = EXCLUDED.latency_ms,
                    source = EXCLUDED.source,
                    langfuse_synced = EXCLUDED.langfuse_synced,
                    langfuse_trace_url = EXCLUDED.langfuse_trace_url,
                    langfuse_sync_error = EXCLUDED.langfuse_sync_error,
                    tags_json = EXCLUDED.tags_json,
                    metadata_json = EXCLUDED.metadata_json,
                    started_at = EXCLUDED.started_at
                """,
                (
                    trace_id,
                    ws,
                    trace.get("external_id"),
                    trace["agent_id"],
                    trace.get("model_used", ""),
                    trace.get("session_id", "default-session"),
                    trace.get("environment", "demo"),
                    trace.get("status", "ok"),
                    trace["input_text"],
                    trace.get("output_text", ""),
                    json.dumps(trace.get("retrieval_context", [])),
                    int(trace.get("total_tokens", 0)),
                    int(trace.get("prompt_tokens", 0)),
                    int(trace.get("completion_tokens", 0)),
                    float(trace.get("total_cost_usd", 0.0) or 0.0),
                    1 if trace.get("cost_verified", True) else 0,
                    float(trace.get("latency_ms", 0.0)),
                    trace.get("source", "demo"),
                    1 if trace.get("langfuse_synced", False) else 0,
                    trace.get("langfuse_trace_url", "") or "",
                    trace.get("langfuse_sync_error", "") or "",
                    json.dumps(trace.get("tags", [])),
                    json.dumps(trace.get("metadata", {})),
                    trace.get("started_at") or utc_now_iso(),
                ),
            )
            conn.execute("DELETE FROM spans WHERE trace_id = %s", (trace_id,))
            for sp in spans:
                conn.execute(
                    """
                    INSERT INTO spans (
                        id, trace_id, parent_span_id, name, span_type, model,
                        status, status_message, input_json, output_json,
                        prompt_tokens, completion_tokens, cost_usd,
                        start_offset_ms, duration_ms, metadata_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        sp.get("id") or new_id("sp"),
                        trace_id,
                        sp.get("parent_span_id"),
                        sp["name"],
                        sp.get("span_type", "span"),
                        sp.get("model"),
                        sp.get("status", "ok"),
                        sp.get("status_message", ""),
                        json.dumps(sp.get("input", {})),
                        json.dumps(sp.get("output", {})),
                        int(sp.get("prompt_tokens", 0)),
                        int(sp.get("completion_tokens", 0)),
                        float(sp.get("cost_usd", 0.0) or 0.0),
                        float(sp.get("start_offset_ms", 0.0)),
                        float(sp.get("duration_ms", 0.0)),
                        json.dumps(sp.get("metadata", {})),
                    ),
                )
        return trace_id

    def list_traces(
        self,
        agent_id: Optional[str] = None,
        status: Optional[str] = None,
        source: Optional[str] = None,
        environment: Optional[str] = None,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 250,
        workspace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        query = """
            SELECT t.*, a.name AS agent_name, a.is_external AS is_external,
                   COALESCE(NULLIF(t.model_used, ''), a.model) AS agent_model,
                   a.prompt_version
            FROM traces t
            JOIN agents a ON t.agent_id = a.id
            WHERE t.workspace_id = %s
        """
        params: List[Any] = [ws]
        if agent_id and agent_id != "All":
            query += " AND t.agent_id = %s"
            params.append(agent_id)
        if status and status != "All":
            query += " AND t.status = %s"
            params.append(status)
        if source and source != "All":
            query += " AND t.source = %s"
            params.append(source)
        if environment and environment != "All":
            query += " AND t.environment = %s"
            params.append(environment)
        if date_from:
            query += " AND substr(t.started_at, 1, 10) >= %s"
            params.append(date_from)
        if date_to:
            query += " AND substr(t.started_at, 1, 10) <= %s"
            params.append(date_to)
        if search and search.strip():
            pattern = f"%{search.strip().lower()}%"
            query += (
                " AND (LOWER(t.input_text) LIKE %s OR LOWER(t.output_text) LIKE %s "
                "OR LOWER(t.id) LIKE %s OR LOWER(COALESCE(t.external_id, '')) LIKE %s)"
            )
            params.extend([pattern, pattern, pattern, pattern])

        query += " ORDER BY t.started_at DESC LIMIT %s"
        params.append(int(limit))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            results: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["langfuse_synced"] = bool(d.get("langfuse_synced", 0))
                d["cost_verified"] = bool(d.get("cost_verified", 1))
                d["latency_ms"] = float(d.get("latency_ms") or 0.0)
                d["total_cost_usd"] = float(d.get("total_cost_usd") or 0.0)
                d["retrieval_context"] = json.loads(d.pop("retrieval_context_json") or "[]")
                d["tags"] = json.loads(d.pop("tags_json") or "[]")
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                results.append(d)
            return results

    def get_trace_with_spans(self, trace_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            t_row = conn.execute(
                """
                SELECT t.*, a.name AS agent_name, a.is_external AS is_external,
                       COALESCE(NULLIF(t.model_used, ''), a.model) AS agent_model,
                       a.prompt_version
                FROM traces t
                JOIN agents a ON t.agent_id = a.id
                WHERE t.id = %s
                """,
                (trace_id,),
            ).fetchone()
            if not t_row:
                return None
            trace = dict(t_row)
            trace["langfuse_synced"] = bool(trace.get("langfuse_synced", 0))
            trace["cost_verified"] = bool(trace.get("cost_verified", 1))
            trace["latency_ms"] = float(trace.get("latency_ms") or 0.0)
            trace["total_cost_usd"] = float(trace.get("total_cost_usd") or 0.0)
            trace["retrieval_context"] = json.loads(trace.pop("retrieval_context_json") or "[]")
            trace["tags"] = json.loads(trace.pop("tags_json") or "[]")
            trace["metadata"] = json.loads(trace.pop("metadata_json") or "{}")

            s_rows = conn.execute(
                "SELECT * FROM spans WHERE trace_id = %s ORDER BY start_offset_ms ASC",
                (trace_id,),
            ).fetchall()
            spans: List[Dict[str, Any]] = []
            for s in s_rows:
                sd = dict(s)
                sd["start_offset_ms"] = float(sd.get("start_offset_ms") or 0.0)
                sd["duration_ms"] = float(sd.get("duration_ms") or 0.0)
                sd["cost_usd"] = float(sd.get("cost_usd") or 0.0)
                sd["input"] = json.loads(sd.pop("input_json") or "{}")
                sd["output"] = json.loads(sd.pop("output_json") or "{}")
                sd["metadata"] = json.loads(sd.pop("metadata_json") or "{}")
                spans.append(sd)
            trace["spans"] = spans
            return trace

    def get_kpis(
        self,
        agent_id: Optional[str] = None,
        environment: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ws = self._ws(workspace_id)
        clauses: List[str] = ["workspace_id = %s"]
        params: List[Any] = [ws]
        if agent_id and agent_id != "All":
            clauses.append("agent_id = %s")
            params.append(agent_id)
        if environment and environment != "All":
            clauses.append("environment = %s")
            params.append(environment)
        if date_from:
            clauses.append("substr(started_at, 1, 10) >= %s")
            params.append(date_from)
        if date_to:
            clauses.append("substr(started_at, 1, 10) <= %s")
            params.append(date_to)
        where = "WHERE " + " AND ".join(clauses)

        with get_connection(self.db_path) as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_traces,
                    SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS success_traces,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_traces,
                    SUM(CASE WHEN environment = 'live' THEN 1 ELSE 0 END) AS live_traces,
                    SUM(CASE WHEN environment = 'demo' THEN 1 ELSE 0 END) AS demo_traces,
                    SUM(CASE WHEN environment = 'external' THEN 1 ELSE 0 END) AS external_traces,
                    SUM(CASE WHEN langfuse_synced = 1 THEN 1 ELSE 0 END) AS langfuse_synced_traces,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(CASE WHEN cost_verified = 1 THEN total_cost_usd ELSE 0.0 END), 0.0) AS verified_cost_usd,
                    SUM(CASE WHEN cost_verified = 1 THEN 1 ELSE 0 END) AS cost_verified_count
                FROM traces
                {where}
                """,
                params,
            ).fetchone()
            lat_rows = conn.execute(
                f"SELECT latency_ms FROM traces {where} ORDER BY latency_ms ASC",
                params,
            ).fetchall()
            latencies = [float(r["latency_ms"]) for r in lat_rows]
            p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
            p50 = latencies[int(0.50 * (len(latencies) - 1))] if latencies else 0.0

            eval_row = conn.execute(
                """
                SELECT COALESCE(AVG(pass_rate), 0.0) AS avg_pass_rate,
                       COALESCE(AVG(avg_score), 0.0) AS avg_eval_score,
                       COUNT(*) AS total_runs
                FROM eval_runs
                WHERE workspace_id = %s
                """,
                (ws,),
            ).fetchone()

            ag_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_agents,
                    SUM(CASE WHEN is_external = 0 OR (is_external = 1 AND connection_status = 'connected') THEN 1 ELSE 0 END) AS connected_agents
                FROM agents
                WHERE workspace_id = %s
                """,
                (ws,),
            ).fetchone()

            total = int(row["total_traces"] or 0)
            success = int(row["success_traces"] or 0)
            errors = int(row["error_traces"] or 0)
            return {
                "total_traces": total,
                "success_traces": success,
                "error_traces": errors,
                "success_rate": (success / total) if total else 0.0,
                "error_rate": (errors / total) if total else 0.0,
                "live_traces": int(row["live_traces"] or 0),
                "demo_traces": int(row["demo_traces"] or 0),
                "external_traces": int(row["external_traces"] or 0),
                "langfuse_synced_traces": int(row["langfuse_synced_traces"] or 0),
                "avg_latency_ms": float(row["avg_latency_ms"] or 0.0),
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
                "total_tokens": int(row["total_tokens"] or 0),
                "total_cost_usd": float(row["verified_cost_usd"] or 0.0),
                "cost_verified_count": int(row["cost_verified_count"] or 0),
                "avg_pass_rate": float(eval_row["avg_pass_rate"] or 0.0),
                "avg_eval_score": float(eval_row["avg_eval_score"] or 0.0),
                "total_runs": int(eval_row["total_runs"] or 0),
                "total_agents": int(ag_row["total_agents"] or 0),
                "connected_agents": int(ag_row["connected_agents"] or 0),
            }

    def get_agent_summary(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    a.id,
                    a.name,
                    a.description,
                    a.provider,
                    a.model,
                    a.prompt_version,
                    a.agent_type,
                    a.is_external,
                    a.connection_status,
                    a.endpoint_url,
                    a.last_seen_at,
                    a.created_at,
                    COUNT(t.id) AS trace_count,
                    SUM(CASE WHEN t.status = 'error' THEN 1 ELSE 0 END) AS error_count,
                    COALESCE(AVG(t.latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(t.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(CASE WHEN t.cost_verified = 1 THEN t.total_cost_usd ELSE 0.0 END), 0.0) AS total_cost_usd,
                    MAX(t.started_at) AS last_execution_at
                FROM agents a
                LEFT JOIN traces t ON a.id = t.agent_id
                WHERE a.workspace_id = %s
                GROUP BY a.id
                ORDER BY a.is_external ASC, trace_count DESC, a.name ASC
                """,
                (ws,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["trace_count"] = int(d.get("trace_count") or 0)
                d["error_count"] = int(d.get("error_count") or 0)
                d["avg_latency_ms"] = float(d.get("avg_latency_ms") or 0.0)
                d["total_tokens"] = int(d.get("total_tokens") or 0)
                d["total_cost_usd"] = float(d.get("total_cost_usd") or 0.0)
                out.append(d)
            return out

    # --- Datasets & Cases ---
    def create_dataset(
        self,
        dataset_id: str,
        name: str,
        description: str,
        created_at: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> str:
        ts = created_at or utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO eval_datasets (id, workspace_id, name, description, created_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (workspace_id, name) DO UPDATE SET description = EXCLUDED.description
                """,
                (dataset_id, ws, name, description, ts),
            )
            row = conn.execute(
                "SELECT id FROM eval_datasets WHERE workspace_id = %s AND name = %s",
                (ws, name),
            ).fetchone()
            return str(row["id"])

    def list_datasets(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS case_count
                FROM eval_datasets d
                LEFT JOIN eval_cases c ON d.id = c.dataset_id
                WHERE d.workspace_id = %s
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """,
                (ws,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["case_count"] = int(d.get("case_count") or 0)
                out.append(d)
            return out

    def add_eval_case(
        self,
        dataset_id: str,
        category: str,
        input_text: str,
        expected_output: str,
        retrieval_context: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        case_id: Optional[str] = None,
    ) -> str:
        cid = case_id or new_id("case")
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO eval_cases (
                    id, dataset_id, category, input_text, expected_output,
                    retrieval_context_json, tags_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    dataset_id = EXCLUDED.dataset_id,
                    category = EXCLUDED.category,
                    input_text = EXCLUDED.input_text,
                    expected_output = EXCLUDED.expected_output,
                    retrieval_context_json = EXCLUDED.retrieval_context_json,
                    tags_json = EXCLUDED.tags_json
                """,
                (
                    cid,
                    dataset_id,
                    category,
                    input_text,
                    expected_output,
                    json.dumps(retrieval_context or []),
                    json.dumps(tags or []),
                    utc_now_iso(),
                ),
            )
        return cid

    def list_eval_cases(
        self, dataset_id: str, category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM eval_cases WHERE dataset_id = %s"
        params: List[Any] = [dataset_id]
        if category and category != "All":
            query += " AND category = %s"
            params.append(category)
        query += " ORDER BY category ASC, id ASC"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["retrieval_context"] = json.loads(d.pop("retrieval_context_json") or "[]")
                d["tags"] = json.loads(d.pop("tags_json") or "[]")
                out.append(d)
            return out

    # --- Evaluation Runs & Results ---
    def save_eval_run(
        self, run: Dict[str, Any], results: List[Dict[str, Any]]
    ) -> str:
        run_id = run.get("id") or new_id("run")
        ws = run.get("workspace_id") or self.workspace_id
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    id, workspace_id, name, dataset_id, agent_id, prompt_version,
                    eval_mode, judge_model, status, total_cases, passed_cases,
                    avg_score, pass_rate, avg_latency_ms, total_cost_usd, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    status = EXCLUDED.status,
                    total_cases = EXCLUDED.total_cases,
                    passed_cases = EXCLUDED.passed_cases,
                    avg_score = EXCLUDED.avg_score,
                    pass_rate = EXCLUDED.pass_rate,
                    avg_latency_ms = EXCLUDED.avg_latency_ms,
                    total_cost_usd = EXCLUDED.total_cost_usd
                """,
                (
                    run_id,
                    ws,
                    run["name"],
                    run["dataset_id"],
                    run["agent_id"],
                    run["prompt_version"],
                    run.get("eval_mode", "demo_local"),
                    run.get("judge_model", "deterministic-deepeval-v1"),
                    run.get("status", "completed"),
                    int(run.get("total_cases", 0)),
                    int(run.get("passed_cases", 0)),
                    float(run.get("avg_score", 0.0)),
                    float(run.get("pass_rate", 0.0)),
                    float(run.get("avg_latency_ms", 0.0)),
                    float(run.get("total_cost_usd", 0.0)),
                    run.get("created_at") or utc_now_iso(),
                ),
            )
            conn.execute("DELETE FROM eval_results WHERE run_id = %s", (run_id,))
            for res in results:
                conn.execute(
                    """
                    INSERT INTO eval_results (
                        id, run_id, case_id, trace_id, metric_name,
                        score, threshold, passed, reason, actual_output,
                        latency_ms, cost_usd, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        res.get("id") or new_id("res"),
                        run_id,
                        res["case_id"],
                        res.get("trace_id"),
                        res["metric_name"],
                        float(res["score"]),
                        float(res["threshold"]),
                        1 if res["passed"] else 0,
                        res.get("reason", ""),
                        res.get("actual_output", ""),
                        float(res.get("latency_ms", 0.0)),
                        float(res.get("cost_usd", 0.0)),
                        res.get("created_at") or utc_now_iso(),
                    ),
                )
        return run_id

    def list_eval_runs(
        self, agent_id: Optional[str] = None, workspace_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        query = """
            SELECT r.*, a.name AS agent_name, d.name AS dataset_name
            FROM eval_runs r
            JOIN agents a ON r.agent_id = a.id
            JOIN eval_datasets d ON r.dataset_id = d.id
            WHERE r.workspace_id = %s
        """
        params: List[Any] = [ws]
        if agent_id and agent_id != "All":
            query += " AND r.agent_id = %s"
            params.append(agent_id)
        query += " ORDER BY r.created_at DESC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["avg_score"] = float(d.get("avg_score") or 0.0)
                d["pass_rate"] = float(d.get("pass_rate") or 0.0)
                d["avg_latency_ms"] = float(d.get("avg_latency_ms") or 0.0)
                d["total_cost_usd"] = float(d.get("total_cost_usd") or 0.0)
                out.append(d)
            return out

    def get_eval_results(self, run_id: str) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT er.*, ec.category, ec.input_text, ec.expected_output, ec.retrieval_context_json
                FROM eval_results er
                JOIN eval_cases ec ON er.case_id = ec.id
                WHERE er.run_id = %s
                ORDER BY ec.category ASC, er.case_id ASC, er.metric_name ASC
                """,
                (run_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["passed"] = bool(d["passed"])
                d["score"] = float(d.get("score") or 0.0)
                d["threshold"] = float(d.get("threshold") or 0.0)
                d["latency_ms"] = float(d.get("latency_ms") or 0.0)
                d["cost_usd"] = float(d.get("cost_usd") or 0.0)
                d["retrieval_context"] = json.loads(d.pop("retrieval_context_json") or "[]")
                out.append(d)
            return out

    def get_run_metric_summary(self, run_id: str) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    metric_name,
                    COUNT(*) AS count,
                    AVG(score) AS avg_score,
                    AVG(passed) AS pass_rate,
                    MIN(score) AS min_score,
                    MAX(score) AS max_score
                FROM eval_results
                WHERE run_id = %s
                GROUP BY metric_name
                ORDER BY metric_name ASC
                """,
                (run_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["count"] = int(d.get("count") or 0)
                d["avg_score"] = float(d.get("avg_score") or 0.0)
                d["pass_rate"] = float(d.get("pass_rate") or 0.0)
                d["min_score"] = float(d.get("min_score") or 0.0)
                d["max_score"] = float(d.get("max_score") or 0.0)
                out.append(d)
            return out

    # --- Alerts ---
    def create_alert(
        self,
        severity: str,
        category: str,
        message: str,
        trace_id: Optional[str] = None,
        run_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> str:
        aid = new_id("alrt")
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO alerts (id, workspace_id, severity, category, message, trace_id, run_id, acknowledged, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 0, %s)
                """,
                (aid, ws, severity, category, message, trace_id, run_id, utc_now_iso()),
            )
        return aid

    def list_alerts(
        self, include_acknowledged: bool = False, workspace_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        where = (
            "WHERE workspace_id = %s"
            if include_acknowledged
            else "WHERE workspace_id = %s AND acknowledged = 0"
        )
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where} ORDER BY created_at DESC LIMIT 100",
                (ws,),
            ).fetchall()
            return [dict(r) for r in rows]

    def acknowledge_alert(self, alert_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE alerts SET acknowledged = 1 WHERE id = %s AND workspace_id = %s",
                (alert_id, self.workspace_id),
            )

    # --- External Trace Evaluations ---
    def save_external_trace_evals(
        self,
        trace_id: str,
        agent_id: str,
        eval_rows: List[Dict[str, Any]],
        judge_model: str,
        workspace_id: Optional[str] = None,
    ) -> None:
        ts = utc_now_iso()
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                "DELETE FROM external_trace_evals WHERE trace_id = %s", (trace_id,)
            )
            for row in eval_rows:
                conn.execute(
                    """
                    INSERT INTO external_trace_evals (
                        id, workspace_id, trace_id, agent_id, metric_name, score, threshold,
                        passed, reason, judge_model, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        new_id("xev"),
                        ws,
                        trace_id,
                        agent_id,
                        row["metric_name"],
                        float(row["score"]),
                        float(row["threshold"]),
                        1 if row["passed"] else 0,
                        row.get("reason", ""),
                        judge_model,
                        ts,
                    ),
                )

    def get_external_trace_evals(self, trace_id: str) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM external_trace_evals
                WHERE trace_id = %s
                ORDER BY metric_name ASC
                """,
                (trace_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["passed"] = bool(d["passed"])
                d["score"] = float(d.get("score") or 0.0)
                d["threshold"] = float(d.get("threshold") or 0.0)
                out.append(d)
            return out

    # --- Reports ---
    def save_report(
        self,
        user_id: str,
        report_type: str,
        title: str,
        fmt: str,
        content_preview: str,
        summary: Optional[Dict[str, Any]] = None,
        workspace_id: Optional[str] = None,
    ) -> str:
        rid = new_id("rpt")
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    id, workspace_id, user_id, report_type, title, format,
                    content_preview, summary_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    rid,
                    ws,
                    user_id,
                    report_type,
                    title,
                    fmt,
                    content_preview[:800],
                    json.dumps(summary or {}),
                    utc_now_iso(),
                ),
            )
        return rid

    def list_reports(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ws = self._ws(workspace_id)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM reports WHERE workspace_id = %s ORDER BY created_at DESC LIMIT 100",
                (ws,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["summary"] = json.loads(d.pop("summary_json") or "{}")
                out.append(d)
            return out
