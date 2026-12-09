"""Safe, non-destructive helper to copy existing local SQLite records to Supabase PostgreSQL."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

from src.config import DB_PATH, get_database_url
from src.db.database import get_connection, init_db, is_postgres_url


TABLES_IN_ORDER = [
    "users",
    "workspaces",
    "user_sessions",
    "password_reset_tokens",
    "agents",
    "traces",
    "spans",
    "prompt_versions",
    "model_configs",
    "app_settings",
    "eval_datasets",
    "eval_cases",
    "eval_runs",
    "eval_results",
    "alerts",
    "external_trace_evals",
    "reports",
]


def migrate_sqlite_to_postgres(
    sqlite_path: Path = DB_PATH, database_url: str | None = None
) -> Dict[str, int]:
    """Copy non-duplicate records from local SQLite into Supabase PostgreSQL (ON CONFLICT DO NOTHING)."""
    dsn = (database_url or get_database_url()).strip()
    if not is_postgres_url(dsn):
        raise ValueError("A valid PostgreSQL DATABASE_URL is required.")
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Local SQLite file not found: {sqlite_path}")

    init_db(dsn)
    src_conn = sqlite3.connect(str(sqlite_path))
    src_conn.row_factory = sqlite3.Row
    inserted_counts: Dict[str, int] = {}

    try:
        with get_connection(dsn) as pg_conn:
            for tbl in TABLES_IN_ORDER:
                exists = src_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                    (tbl,),
                ).fetchone()
                if not exists:
                    continue
                rows = src_conn.execute(f"SELECT * FROM {tbl}").fetchall()
                if not rows:
                    inserted_counts[tbl] = 0
                    continue

                cols = list(rows[0].keys())
                col_list = ", ".join(cols)
                placeholders = ", ".join(["%s"] * len(cols))
                sql = f"INSERT INTO {tbl} ({col_list}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
                copied = 0
                for r in rows:
                    res = pg_conn.execute(sql, tuple(r[c] for c in cols))
                    copied += int(getattr(res, "rowcount", 0) or 0)
                inserted_counts[tbl] = copied
    finally:
        src_conn.close()

    return inserted_counts


if __name__ == "__main__":
    counts = migrate_sqlite_to_postgres()
    print("Migration complete (non-destructive ON CONFLICT DO NOTHING):", counts)
