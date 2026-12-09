"""PostgreSQL (Supabase) connection lifecycle and safe non-destructive schema migrations."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import psycopg
from psycopg.rows import dict_row

from src.config import get_database_url, is_postgres_url
from src.db.schema import SCHEMA_STATEMENTS


class DatabaseConfigurationError(RuntimeError):
    """Raised when DATABASE_URL is missing or invalid."""


_INIT_LOCK = threading.Lock()
_INITIALIZED_TARGETS: set[str] = set()
_TEST_CONNECTION_FACTORY: Optional[Callable[[Any], Any]] = None


def register_test_connection_factory(
    factory: Optional[Callable[[Any], Any]],
) -> None:
    """Register an offline connection factory for local unit tests only."""
    global _TEST_CONNECTION_FACTORY
    _TEST_CONNECTION_FACTORY = factory


def clear_initialized_cache() -> None:
    """Reset the in-process schema initialization cache (useful in tests)."""
    with _INIT_LOCK:
        _INITIALIZED_TARGETS.clear()


def mask_database_url(dsn: str) -> str:
    """Return a masked PostgreSQL URL without exposing the password."""
    raw = str(dsn or "").strip()
    if not raw:
        return "Not Set"
    try:
        parsed = urlparse(raw)
        host = parsed.hostname or "unknown-host"
        port = f":{parsed.port}" if parsed.port else ""
        user = parsed.username or "postgres"
        pw_mask = ":***" if parsed.password else ""
        db_name = parsed.path or "/postgres"
        netloc = f"{user}{pw_mask}@{host}{port}"
        return urlunparse((parsed.scheme or "postgresql", netloc, db_name, "", "", ""))
    except Exception:
        return "postgresql://***@configured"


def _sanitize_db_error(err: Exception, dsn: str = "") -> str:
    """Remove any embedded credentials from PostgreSQL exception diagnostics."""
    msg = str(err)
    if dsn:
        parsed = urlparse(dsn)
        if parsed.password:
            msg = msg.replace(parsed.password, "***")
        msg = msg.replace(dsn, mask_database_url(dsn))
    return msg


def resolve_db_target(db_target: Any = None) -> Any:
    """Resolve an explicit database target (PostgreSQL DSN or test Path) or read DATABASE_URL."""
    if db_target is not None and str(db_target).strip() != "":
        if isinstance(db_target, str) and db_target.strip().startswith("postgres://"):
            return "postgresql://" + db_target.strip()[len("postgres://") :]
        return db_target

    dsn = get_database_url()
    if not dsn:
        raise DatabaseConfigurationError(
            "DATABASE_URL is not configured. Add your Supabase PostgreSQL connection string "
            "to Streamlit Cloud Secrets (App Settings -> Secrets) or your local .env file."
        )
    if not is_postgres_url(dsn):
        raise DatabaseConfigurationError(
            "DATABASE_URL must be a valid PostgreSQL connection string starting with postgresql:// or postgres://."
        )
    return dsn


def build_postgres_connect_kwargs(dsn: str) -> Tuple[str, Dict[str, Any]]:
    """Prepare psycopg v3 connection arguments with SSL enforced for remote Supabase hosts."""
    norm_dsn = str(dsn).strip()
    if norm_dsn.startswith("postgres://"):
        norm_dsn = "postgresql://" + norm_dsn[len("postgres://") :]

    parsed = urlparse(norm_dsn)
    host = (parsed.hostname or "").lower()
    kwargs: Dict[str, Any] = {
        "row_factory": dict_row,
        "prepare_threshold": None,
        "connect_timeout": 15,
    }
    if "sslmode=" not in norm_dsn.lower() and host not in {"localhost", "127.0.0.1", "::1"}:
        kwargs["sslmode"] = "require"
    return norm_dsn, kwargs


@contextmanager
def get_connection(db_target: Any = None) -> Iterator[Any]:
    """Yield a transactional PostgreSQL connection (or registered test connection)."""
    target = resolve_db_target(db_target)
    if _TEST_CONNECTION_FACTORY is not None and isinstance(target, Path):
        conn = _TEST_CONNECTION_FACTORY(target)
    else:
        if not is_postgres_url(target):
            raise DatabaseConfigurationError(
                f"Expected PostgreSQL DATABASE_URL (got unsupported target '{target}')."
            )
        dsn, kwargs = build_postgres_connect_kwargs(str(target))
        try:
            conn = psycopg.connect(dsn, **kwargs)
        except Exception as exc:
            raise DatabaseConfigurationError(
                f"PostgreSQL connection failed ({mask_database_url(dsn)}): {_sanitize_db_error(exc, dsn)}"
            ) from exc

    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _table_columns(conn: Any, table_name: str) -> set[str]:
    rows = conn.execute(
        """
        SELECT column_name AS name
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s
        """,
        (table_name,),
    ).fetchall()
    return {str(r["name"]) for r in rows}


def _add_missing_columns(
    conn: Any, table_name: str, columns: List[Tuple[str, str]]
) -> None:
    existing = _table_columns(conn, table_name)
    for col_name, col_def in columns:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")


def _ensure_default_demo_workspace(conn: Any) -> None:
    """Ensure the isolated Demo Workspace exists without adding any user to users table."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO workspaces (id, name, owner_user_id, is_demo, retention_days, created_at)
        VALUES ('ws_demo', 'Demo Workspace', 'demo_user', 1, 90, %s)
        ON CONFLICT (id) DO NOTHING
        """,
        (now,),
    )


def init_db(db_target: Any = None, force: bool = False) -> None:
    """Create PostgreSQL tables/indexes and run safe non-destructive schema migrations."""
    target = resolve_db_target(db_target)
    cache_key = str(target)
    with _INIT_LOCK:
        if not force and cache_key in _INITIALIZED_TARGETS:
            return

        with get_connection(target) as conn:
            for stmt in SCHEMA_STATEMENTS:
                conn.execute(stmt)

            existing_tables = {
                str(r["name"])
                for r in conn.execute(
                    "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = 'public'"
                ).fetchall()
            }

            if "agents" in existing_tables:
                _add_missing_columns(
                    conn,
                    "agents",
                    [
                        ("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'"),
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
            for tbl in ("prompt_versions", "eval_runs", "alerts", "external_trace_evals"):
                if tbl in existing_tables:
                    _add_missing_columns(
                        conn, tbl, [("workspace_id", "TEXT NOT NULL DEFAULT 'ws_demo'")]
                    )

            _ensure_default_demo_workspace(conn)

        _INITIALIZED_TARGETS.add(cache_key)


def check_database_connection(db_target: Any = None) -> Tuple[bool, str, Dict[str, Any]]:
    """Run a genuine SELECT 1 health check against Supabase PostgreSQL."""
    try:
        target = resolve_db_target(db_target)
        init_db(target)
        with get_connection(target) as conn:
            if is_postgres_url(target):
                row = conn.execute(
                    "SELECT 1 AS ok, current_database() AS db_name, version() AS pg_version"
                ).fetchone()
                user_row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
                return (
                    True,
                    f"Connected to PostgreSQL ({mask_database_url(str(target))}) with SSL.",
                    {
                        "database": row["db_name"],
                        "version": str(row["pg_version"]).split(",")[0],
                        "registered_users": int(user_row["cnt"]),
                        "target": mask_database_url(str(target)),
                    },
                )
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return (
                True,
                "Connected to local test database adapter.",
                {"registered_users": int(row["cnt"]), "target": str(target)},
            )
    except Exception as exc:
        return False, str(exc), {}


def is_db_empty(db_target: Any = None, workspace_id: str = "ws_demo") -> bool:
    """Return True when no agents are present in the specified workspace."""
    init_db(db_target)
    with get_connection(db_target) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM agents WHERE workspace_id = %s",
            (workspace_id,),
        ).fetchone()
        return int(row["cnt"]) == 0


def clear_all_data(db_target: Any = None) -> None:
    """Delete domain records inside Demo Workspace only (never deletes real user accounts)."""
    init_db(db_target)
    with get_connection(db_target) as conn:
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
