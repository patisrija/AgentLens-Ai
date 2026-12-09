"""PostgreSQL database schema definitions for AgentLens AI SaaS platform."""

from __future__ import annotations

from typing import List

SCHEMA_STATEMENTS: List[str] = [
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        full_name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'member',
        terms_accepted INTEGER NOT NULL DEFAULT 1,
        onboarding_completed INTEGER NOT NULL DEFAULT 0,
        onboarding_step INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        last_login_at TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workspaces (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        owner_user_id TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        retention_days INTEGER NOT NULL DEFAULT 90,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_sessions (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        remember_me INTEGER NOT NULL DEFAULT 0,
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS password_reset_tokens (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        token_hash TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        used INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agents (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        provider TEXT NOT NULL DEFAULT 'demo',
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL DEFAULT 'v1.0',
        agent_type TEXT NOT NULL DEFAULT 'rag',
        is_external INTEGER NOT NULL DEFAULT 0,
        api_token_hash TEXT NOT NULL DEFAULT '',
        token_prefix TEXT NOT NULL DEFAULT '',
        endpoint_url TEXT NOT NULL DEFAULT '',
        connection_status TEXT NOT NULL DEFAULT 'registered',
        last_ping_at TEXT NOT NULL DEFAULT '',
        last_seen_at TEXT NOT NULL DEFAULT '',
        last_trace_id TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        UNIQUE(workspace_id, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agents_workspace ON agents(workspace_id, is_external)",
    """
    CREATE TABLE IF NOT EXISTS traces (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        external_id TEXT,
        agent_id TEXT NOT NULL,
        model_used TEXT DEFAULT '',
        session_id TEXT NOT NULL DEFAULT 'default-session',
        environment TEXT NOT NULL DEFAULT 'demo',
        status TEXT NOT NULL DEFAULT 'ok',
        input_text TEXT NOT NULL,
        output_text TEXT NOT NULL DEFAULT '',
        retrieval_context_json TEXT NOT NULL DEFAULT '[]',
        total_tokens INTEGER NOT NULL DEFAULT 0,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        total_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        cost_verified INTEGER NOT NULL DEFAULT 1,
        latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        source TEXT NOT NULL DEFAULT 'demo',
        langfuse_synced INTEGER NOT NULL DEFAULT 0,
        langfuse_trace_url TEXT DEFAULT '',
        langfuse_sync_error TEXT DEFAULT '',
        tags_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        started_at TEXT NOT NULL,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_traces_started_at ON traces(workspace_id, started_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_traces_agent_status ON traces(agent_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_traces_external_id ON traces(external_id)",
    """
    CREATE TABLE IF NOT EXISTS spans (
        id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        parent_span_id TEXT,
        name TEXT NOT NULL,
        span_type TEXT NOT NULL DEFAULT 'span',
        model TEXT,
        status TEXT NOT NULL DEFAULT 'ok',
        status_message TEXT NOT NULL DEFAULT '',
        input_json TEXT NOT NULL DEFAULT '{}',
        output_json TEXT NOT NULL DEFAULT '{}',
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        start_offset_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY (trace_id) REFERENCES traces(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id)",
    """
    CREATE TABLE IF NOT EXISTS prompt_versions (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        name TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        version_tag TEXT NOT NULL,
        system_prompt TEXT NOT NULL,
        user_template TEXT NOT NULL DEFAULT '{query}',
        notes TEXT NOT NULL DEFAULT '',
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        UNIQUE(agent_id, version_tag),
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_configs (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        name TEXT NOT NULL,
        provider TEXT NOT NULL,
        model_id TEXT NOT NULL,
        base_url TEXT NOT NULL DEFAULT '',
        temperature DOUBLE PRECISION NOT NULL DEFAULT 0.2,
        top_p DOUBLE PRECISION NOT NULL DEFAULT 0.9,
        max_tokens INTEGER NOT NULL DEFAULT 1024,
        reasoning_effort TEXT NOT NULL DEFAULT 'low',
        stream INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        UNIQUE(workspace_id, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS eval_datasets (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        UNIQUE(workspace_id, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS eval_cases (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        category TEXT NOT NULL,
        input_text TEXT NOT NULL,
        expected_output TEXT NOT NULL,
        retrieval_context_json TEXT NOT NULL DEFAULT '[]',
        tags_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        FOREIGN KEY (dataset_id) REFERENCES eval_datasets(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_eval_cases_dataset ON eval_cases(dataset_id, category)",
    """
    CREATE TABLE IF NOT EXISTS eval_runs (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        name TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        eval_mode TEXT NOT NULL DEFAULT 'demo_local',
        judge_model TEXT NOT NULL DEFAULT 'deterministic-deepeval-v1',
        status TEXT NOT NULL DEFAULT 'completed',
        total_cases INTEGER NOT NULL DEFAULT 0,
        passed_cases INTEGER NOT NULL DEFAULT 0,
        avg_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        pass_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        avg_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        total_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (dataset_id) REFERENCES eval_datasets(id) ON DELETE CASCADE,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS eval_results (
        id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        case_id TEXT NOT NULL,
        trace_id TEXT,
        metric_name TEXT NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        threshold DOUBLE PRECISION NOT NULL,
        passed INTEGER NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        actual_output TEXT NOT NULL DEFAULT '',
        latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (run_id) REFERENCES eval_runs(id) ON DELETE CASCADE,
        FOREIGN KEY (case_id) REFERENCES eval_cases(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results(run_id, metric_name)",
    """
    CREATE TABLE IF NOT EXISTS alerts (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        severity TEXT NOT NULL DEFAULT 'warning',
        category TEXT NOT NULL,
        message TEXT NOT NULL,
        trace_id TEXT,
        run_id TEXT,
        acknowledged INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_alerts_ack ON alerts(workspace_id, acknowledged, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS external_trace_evals (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        trace_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        metric_name TEXT NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        threshold DOUBLE PRECISION NOT NULL,
        passed INTEGER NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        judge_model TEXT NOT NULL DEFAULT 'deterministic-deepeval-v1',
        created_at TEXT NOT NULL,
        FOREIGN KEY (trace_id) REFERENCES traces(id) ON DELETE CASCADE,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ext_evals_trace ON external_trace_evals(trace_id)",
    """
    CREATE TABLE IF NOT EXISTS reports (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
        user_id TEXT NOT NULL DEFAULT 'demo_user',
        report_type TEXT NOT NULL,
        title TEXT NOT NULL,
        format TEXT NOT NULL,
        content_preview TEXT NOT NULL DEFAULT '',
        summary_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_reports_ws ON reports(workspace_id, created_at DESC)",
]

SCHEMA_SQL = ";\n".join(stmt.strip() for stmt in SCHEMA_STATEMENTS) + ";"
