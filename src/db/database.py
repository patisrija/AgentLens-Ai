"""SQLite database connection, lifecycle management, and safe non-destructive schema migrations."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Tuple

from src.config import DB_PATH
from src.db.schema import SCHEMA_SQL


def ensure_parent_dir(db_path: Path) -> None:
    """Create database parent directory if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with row access and FK enforcement."""
    ensure_parent_dir(db_path)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def _add_missing_columns(
    conn: sqlite3.Connection, table_name: str, columns: List[Tuple[str, str]]
) -> None:
    existing = _table_columns(conn, table_name)
    for col_name, col_def in columns:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")


def _rebuild_workspace_scoped_tables_if_needed(conn: sqlite3.Connection) -> None:
    """Upgrade legacy global UNIQUE(name) tables to UNIQUE(workspace_id, name) without losing rows."""
    agents_cols = _table_columns(conn, "agents")
    if "workspace_id" in agents_cols:
        return

    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        # 1. agents
        conn.execute(
            """
            CREATE TABLE agents_new (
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
            """
        )
        conn.execute(
            """
            INSERT INTO agents_new (
                id, workspace_id, name, description, provider, model, prompt_version, agent_type,
                is_external, api_token_hash, token_prefix, endpoint_url, connection_status,
                last_ping_at, last_seen_at, last_trace_id, created_at
            )
            SELECT
                id, 'ws_demo', name, description,
                CASE WHEN is_external = 1 THEN 'external' ELSE 'demo' END,
                model, prompt_version, agent_type,
                COALESCE(is_external, 0), COALESCE(api_token_hash, ''), COALESCE(token_prefix, ''),
                COALESCE(endpoint_url, ''), COALESCE(connection_status, 'registered'),
                COALESCE(last_ping_at, ''), COALESCE(last_seen_at, ''), COALESCE(last_trace_id, ''),
                created_at
            FROM agents
            """
        )
        conn.execute("DROP TABLE agents;")
        conn.execute("ALTER TABLE agents_new RENAME TO agents;")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_agents_workspace ON agents(workspace_id, is_external);")

        # 2. eval_datasets
        ds_cols = _table_columns(conn, "eval_datasets")
        if "workspace_id" not in ds_cols:
            conn.execute(
                """
                CREATE TABLE eval_datasets_new (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(workspace_id, name)
                )
                """
            )
            conn.execute(
                "INSERT INTO eval_datasets_new (id, workspace_id, name, description, created_at) "
                "SELECT id, 'ws_demo', name, description, created_at FROM eval_datasets"
            )
            conn.execute("DROP TABLE eval_datasets;")
            conn.execute("ALTER TABLE eval_datasets_new RENAME TO eval_datasets;")

        # 3. model_configs
        mc_cols = _table_columns(conn, "model_configs")
        if "workspace_id" not in mc_cols:
            conn.execute(
                """
                CREATE TABLE model_configs_new (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'ws_demo',
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    base_url TEXT NOT NULL DEFAULT '',
                    temperature REAL NOT NULL DEFAULT 0.2,
                    top_p REAL NOT NULL DEFAULT 0.9,
                    max_tokens INTEGER NOT NULL DEFAULT 1024,
                    reasoning_effort TEXT NOT NULL DEFAULT 'low',
                    stream INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    UNIQUE(workspace_id, name)
                )
                """
            )
            conn.execute(
                """
                INSERT INTO model_configs_new (
                    id, workspace_id, name, provider, model_id, base_url,
                    temperature, top_p, max_tokens, reasoning_effort, stream, created_at
                )
                SELECT
                    id, 'ws_demo', name, provider, model_id, base_url,
                    temperature, top_p, max_tokens, reasoning_effort, stream, created_at
                FROM model_configs
                """
            )
            conn.execute("DROP TABLE model_configs;")
            conn.execute("ALTER TABLE model_configs_new RENAME TO model_configs;")
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")


def _ensure_default_demo_workspace(conn: sqlite3.Connection) -> None:
    """Ensure the default Demo Workspace exists so legacy & demo data are cleanly owned."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT OR IGNORE INTO workspaces (id, name, owner_user_id, is_demo, retention_days, created_at)
        VALUES ('ws_demo', 'Demo Workspace', 'demo_user', 1, 90, ?)
        """,
        (now,),
    )


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables/indexes and run safe non-destructive schema migrations."""
    with get_connection(db_path) as conn:
        # Check if an older schema exists before running CREATE INDEX on workspace_id
        existing_tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "agents" in existing_tables:
            _rebuild_workspace_scoped_tables_if_needed(conn)
            _add_missing_columns(
                conn,
                "agents",
                [
                    ("provider", "TEXT NOT NULL DEFAULT 'demo'"),
                    ("is_external", "INTEGER NOT NULL DEFAULT 0"),
                    ("api_token_hash", "TEXT NOT NULL DEFAULT ''"),
                    ("token_prefix", "TEXT NOT NULL DEFAULT ''"),
                    ("endpoint_url", "TEXT NOT NULL DEFAULT ''"),
                    ("connection_status", "TEXT NOT NULL DEFAULT 'registered'"),
                    ("last_ping_at", "TEXT NOT NULL DEFAULT ''"),
                    ("last_seen_at", "TEXT NOT NULL DEFAULT ''"),
                    ("last_trace_id", "TEXT NOT NULL DEFAULT ''"),
                ],
            )
        if "traces" in existing_tables:
            _add_missing_columns(
                conn,
                "traces",
                [
                    ("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'"),
                    ("model_used", "TEXT DEFAULT ''"),
                    ("cost_verified", "INTEGER NOT NULL DEFAULT 1"),
                    ("langfuse_synced", "INTEGER NOT NULL DEFAULT 0"),
                    ("langfuse_trace_url", "TEXT DEFAULT ''"),
                    ("langfuse_sync_error", "TEXT DEFAULT ''"),
                ],
            )
        if "prompt_versions" in existing_tables:
            _add_missing_columns(
                conn, "prompt_versions", [("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'")]
            )
        if "eval_runs" in existing_tables:
            _add_missing_columns(
                conn, "eval_runs", [("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'")]
            )
        if "alerts" in existing_tables:
            _add_missing_columns(
                conn, "alerts", [("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'")]
            )
        if "external_trace_evals" in existing_tables:
            _add_missing_columns(
                conn,
                "external_trace_evals",
                [("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'")],
            )

        conn.executescript(SCHEMA_SQL)
        _ensure_default_demo_workspace(conn)


def is_db_empty(db_path: Path = DB_PATH, workspace_id: str = "ws_demo") -> bool:
    """Return True when no agents are present in the specified workspace."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM agents WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()
        return int(row["cnt"]) == 0


def clear_all_data(db_path: Path = DB_PATH) -> None:
    """Delete domain records inside Demo Workspace (never deletes real user accounts)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM external_trace_evals WHERE workspace_id = 'ws_demo'")
        conn.execute("DELETE FROM alerts WHERE workspace_id = 'ws_demo'")
        conn.execute(
            "DELETE FROM eval_results WHERE run_id IN (SELECT id FROM eval_runs WHERE workspace_id = 'ws_demo')"
        )
        conn.execute("DELETE FROM eval_runs WHERE workspace_id = 'ws_demo'")
        conn.execute(
            "DELETE FROM eval_cases WHERE dataset_id IN (SELECT id FROM eval_datasets WHERE workspace_id = 'ws_demo')"
        )
        conn.execute("DELETE FROM eval_datasets WHERE workspace_id = 'ws_demo'")
        conn.execute("DELETE FROM prompt_versions WHERE workspace_id = 'ws_demo'")
        conn.execute("DELETE FROM model_configs WHERE workspace_id = 'ws_demo'")
        conn.execute(
            "DELETE FROM spans WHERE trace_id IN (SELECT id FROM traces WHERE workspace_id = 'ws_demo')"
        )
        conn.execute("DELETE FROM traces WHERE workspace_id = 'ws_demo'")
        conn.execute("DELETE FROM agents WHERE workspace_id = 'ws_demo'")
