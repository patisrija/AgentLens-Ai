"""Offline test-only SQLite shim for Path targets when running unit tests without network DATABASE_URL."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

import psycopg
import pytest

from src.db.database import clear_initialized_cache, register_test_connection_factory


class _CompatSQLiteConnection:
    """Thin test-only wrapper translating PostgreSQL placeholders (%s) to SQLite (?) for tmp_path unit tests."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")

    @staticmethod
    def _translate_sql(sql: str) -> str:
        s = sql.replace("DOUBLE PRECISION", "REAL")
        # Convert psycopg %s placeholders outside string literals to ?
        out: list[str] = []
        in_single = False
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == "'" and (i == 0 or s[i - 1] != "\\"):
                in_single = not in_single
                out.append(ch)
                i += 1
            elif not in_single and ch == "%" and i + 1 < len(s) and s[i + 1] == "s":
                out.append("?")
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    def execute(self, sql: str, params: Optional[Iterable[Any]] = None) -> Any:
        stripped = " ".join(sql.strip().split()).lower()
        if "from information_schema.tables" in stripped:
            return self._conn.execute(
                "SELECT name AS name FROM sqlite_master WHERE type = 'table'"
            )
        if "from information_schema.columns" in stripped and params:
            tbl = list(params)[0]
            return self._conn.execute(f"SELECT name AS name FROM pragma_table_info('{tbl}')")

        translated = self._translate_sql(sql)
        try:
            if params is None:
                return self._conn.execute(translated)
            return self._conn.execute(translated, tuple(params))
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise psycopg.errors.UniqueViolation(str(exc)) from exc
            raise

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


@pytest.fixture(autouse=True)
def _register_offline_path_adapter() -> Any:
    clear_initialized_cache()
    register_test_connection_factory(_CompatSQLiteConnection)
    yield
    register_test_connection_factory(None)
    clear_initialized_cache()
