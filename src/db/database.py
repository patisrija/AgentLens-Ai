"""PostgreSQL (Supabase) connection lifecycle, safe URI validation, and non-destructive migrations."""

from __future__ import annotations

import re
import socket
import ssl
import struct
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse, urlunparse

import psycopg
from psycopg.rows import dict_row

from src.config import get_database_url, is_postgres_url
from src.db.schema import SCHEMA_STATEMENTS


class DatabaseConfigurationError(RuntimeError):
    """Raised when DATABASE_URL is missing, malformed, or unreachable."""

    def __init__(self, message: str, diagnostics: Optional[Dict[str, Any]] = None) -> None:
        self.diagnostics = diagnostics or {}
        super().__init__(message)


_INIT_LOCK = threading.Lock()
_INITIALIZED_TARGETS: set[str] = set()
_TEST_CONNECTION_FACTORY: Optional[Callable[[Any], Any]] = None

_PG_AUTH_RE = re.compile(
    r"^(?:(?P<userinfo>.+)@)?"
    r"(?P<hostport>(?:\[[0-9a-fA-F:]+\]|[^/?#\[\]@]+))"
    r"(?P<tail>[/?#].*)?$"
)
_IPV6_HOSTPORT_RE = re.compile(r"^\[[0-9a-fA-F:]+\](?::\d+)?$")
_RESERVED_UNENCODED_PW_CHARS = set("[]@:/?# +&=")
_PLACEHOLDER_PASSWORDS = {
    "[YOUR-DATABASE-PASSWORD]",
    "YOUR-DATABASE-PASSWORD",
    "[PASSWORD]",
    "<PASSWORD>",
    "<YOUR-DB-PASSWORD>",
    "<YOUR-DATABASE-PASSWORD>",
    "YOUR_ACTUAL_PASSWORD",
}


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


def _needs_percent_encoding(raw_val: str) -> bool:
    if any(ch in _RESERVED_UNENCODED_PW_CHARS for ch in raw_val):
        return True
    # Detect bare '%' that is not part of a valid %XX hex escape
    stripped_escapes = re.sub(r"%[0-9a-fA-F]{2}", "", raw_val)
    return "%" in stripped_escapes


def _encode_credential_component(raw_val: str, safe_chars: str = "") -> str:
    if not raw_val:
        return raw_val
    if _needs_percent_encoding(raw_val):
        return quote(raw_val, safe=safe_chars)
    return raw_val


def _validate_hostport(hostport: str) -> Tuple[str, int]:
    """Validate authority host[:port] cleanly before calling urlparse."""
    if not hostport:
        raise DatabaseConfigurationError("DATABASE_URL is missing a PostgreSQL hostname.")
    if "[" in hostport or "]" in hostport:
        if not _IPV6_HOSTPORT_RE.match(hostport):
            raise DatabaseConfigurationError(
                "DATABASE_URL contains an invalid bracketed host. Check for stray '[' or ']' "
                "characters or replace placeholder brackets around your password."
            )
        if hostport.endswith("]"):
            return hostport, 5432
        host_part, port_str = hostport.rsplit(":", 1)
        port_num = int(port_str)
        if not (1 <= port_num <= 65535):
            raise DatabaseConfigurationError("DATABASE_URL port must be between 1 and 65535.")
        return host_part, port_num

    if ":" in hostport:
        host_part, port_str = hostport.rsplit(":", 1)
        if not host_part or not port_str.isdigit():
            raise DatabaseConfigurationError(
                "DATABASE_URL has a malformed host:port section (unencoded ':' in password or invalid port)."
            )
        port_num = int(port_str)
        if not (1 <= port_num <= 65535):
            raise DatabaseConfigurationError("DATABASE_URL port must be between 1 and 65535.")
        return host_part, port_num

    return hostport, 5432


def parse_and_normalize_postgres_uri(raw_dsn: str) -> Tuple[str, Dict[str, Any]]:
    """Validate and normalize a PostgreSQL / Supabase URI safely without failing in urlparse.

    Returns (normalized_dsn, safe_diagnostics_without_credentials).
    """
    raw = str(raw_dsn or "").strip()
    while len(raw) >= 2 and ((raw[0] == '"' and raw[-1] == '"') or (raw[0] == "'" and raw[-1] == "'")):
        raw = raw[1:-1].strip()

    if not raw or "://" not in raw:
        raise DatabaseConfigurationError(
            "DATABASE_URL must be a valid PostgreSQL URI starting with postgresql:// or postgres://."
        )

    scheme_raw, rest = raw.split("://", 1)
    scheme = scheme_raw.strip().lower()
    if scheme not in {"postgres", "postgresql"}:
        raise DatabaseConfigurationError(
            f"Unsupported DATABASE_URL scheme '{scheme_raw}'. Expected postgresql:// or postgres://."
        )
    norm_scheme = "postgresql"

    match = _PG_AUTH_RE.match(rest)
    if not match:
        raise DatabaseConfigurationError(
            "DATABASE_URL has an invalid authority or unencoded bracketed host. "
            "Verify the Supabase connection URI format: postgresql://user:password@host:5432/postgres"
        )

    userinfo = match.group("userinfo") or ""
    hostport = match.group("hostport") or ""
    tail = match.group("tail") or "/postgres"

    host, port = _validate_hostport(hostport)
    parsed_tail = urlparse(f"{norm_scheme}://placeholder{tail if tail.startswith(('/', '?')) else '/' + tail}")
    db_name = (parsed_tail.path or "/postgres").lstrip("/") or "postgres"
    query_params = parse_qs(parsed_tail.query)

    sslmode = (query_params.get("sslmode", [""])[0] or "").strip().lower()
    if not sslmode:
        sslmode = "disable" if host.lower() in {"localhost", "127.0.0.1", "::1"} else "require"

    pooler_mode = "session" if port == 5432 else ("transaction" if port == 6543 else "custom")
    raw_user = ""
    if userinfo:
        raw_user_part, _, _ = userinfo.partition(":")
        raw_user = unquote(raw_user_part)
    safe_diag: Dict[str, Any] = {
        "scheme": norm_scheme,
        "username": raw_user or "postgres",
        "hostname": host,
        "port": port,
        "database": db_name,
        "sslmode": sslmode,
        "pooler_mode": pooler_mode,
        "is_supabase_pooler": "pooler.supabase.com" in host.lower(),
    }

    safe_userinfo = ""
    if userinfo:
        user_raw, has_colon, pw_raw = userinfo.partition(":")
        pw_trimmed = pw_raw.strip()
        if has_colon and (
            pw_trimmed.upper() in _PLACEHOLDER_PASSWORDS
            or (pw_trimmed.startswith("[") and pw_trimmed.endswith("]") and "password" in pw_trimmed.lower())
        ):
            raise DatabaseConfigurationError(
                "DATABASE_URL still contains the Supabase placeholder password (`[YOUR-DATABASE-PASSWORD]`). "
                "Replace it with your actual Supabase database password without square brackets `[` `]`.",
                diagnostics=safe_diag,
            )

        safe_user = _encode_credential_component(user_raw, safe_chars="._-")
        if has_colon:
            safe_pw = _encode_credential_component(pw_raw, safe_chars="")
            safe_userinfo = f"{safe_user}:{safe_pw}"
        else:
            safe_userinfo = safe_user

    normalized_authority = f"{safe_userinfo}@{hostport}" if safe_userinfo else hostport
    norm_path = parsed_tail.path or "/postgres"
    normalized_dsn = urlunparse((norm_scheme, normalized_authority, norm_path, "", parsed_tail.query, ""))

    # Verify normalized URI parses cleanly with stdlib urlparse as final invariant check
    try:
        verified = urlparse(normalized_dsn)
        safe_diag["hostname"] = verified.hostname or host
        safe_diag["port"] = verified.port or port
        if verified.username:
            safe_diag["username"] = unquote(verified.username)
    except ValueError as exc:
        raise DatabaseConfigurationError(
            f"DATABASE_URL failed URI validation ({exc}). Safe target: {norm_scheme}://{host}:{port}/{db_name}",
            diagnostics=safe_diag,
        ) from exc

    return normalized_dsn, safe_diag


def describe_database_target(dsn: str) -> Dict[str, Any]:
    """Return safe, secret-free PostgreSQL diagnostics (scheme, hostname, port, database, sslmode)."""
    raw = str(dsn or "").strip()
    if not raw or not is_postgres_url(raw):
        return {}
    try:
        _, diag = parse_and_normalize_postgres_uri(raw)
        return diag
    except DatabaseConfigurationError as exc:
        return dict(exc.diagnostics)
    except Exception:
        return {}


def mask_database_url(dsn: str) -> str:
    """Return a masked PostgreSQL URL without ever exposing user password or crashing on invalid URIs."""
    raw = str(dsn or "").strip()
    if not raw:
        return "Not Set"
    try:
        norm_dsn, diag = parse_and_normalize_postgres_uri(raw)
        parsed = urlparse(norm_dsn)
        user = parsed.username or "postgres"
        pw_mask = ":***" if parsed.password else ""
        host = diag.get("hostname", "unknown-host")
        port = f":{diag['port']}" if diag.get("port") else ""
        db_name = f"/{diag.get('database', 'postgres')}"
        return f"{diag.get('scheme', 'postgresql')}://{user}{pw_mask}@{host}{port}{db_name}"
    except Exception:
        # Regex fallback strips any userinfo password safely even on malformed URIs
        return re.sub(r"(postgres(?:ql)?://[^:/@\s]+):[^@\s]+@", r"\1:***@", raw)


def _sanitize_db_error(err: Exception, dsn: str = "") -> str:
    """Remove any embedded credentials (raw or URL-encoded) from PostgreSQL exception diagnostics."""
    msg = str(err)
    if dsn:
        msg = msg.replace(dsn, mask_database_url(dsn))
        try:
            parsed = urlparse(dsn)
            if parsed.password:
                msg = msg.replace(parsed.password, "***")
                decoded_pw = unquote(parsed.password)
                if decoded_pw:
                    msg = msg.replace(decoded_pw, "***")
        except Exception:
            pass
    msg = re.sub(r"(postgres(?:ql)?://[^:/@\s]+):[^@\s]+@", r"\1:***@", msg)
    return msg


def resolve_db_target(db_target: Any = None) -> Any:
    """Resolve an explicit database target (PostgreSQL DSN or test Path) or read DATABASE_URL."""
    if db_target is not None and str(db_target).strip() != "":
        if isinstance(db_target, str) and is_postgres_url(db_target):
            norm_dsn, _ = parse_and_normalize_postgres_uri(db_target)
            return norm_dsn
        return db_target

    dsn = get_database_url()
    if not dsn:
        raise DatabaseConfigurationError(
            "DATABASE_URL is not configured. Add your Supabase PostgreSQL connection string "
            "to Streamlit Cloud Secrets (App Settings -> Secrets) or your local .env file."
        )
    norm_dsn, _ = parse_and_normalize_postgres_uri(dsn)
    return norm_dsn


def build_postgres_connect_kwargs(dsn: str) -> Tuple[str, Dict[str, Any]]:
    """Prepare discrete psycopg v3 connection parameters preserving full Supabase pooler username & SSL."""
    norm_dsn, diag = parse_and_normalize_postgres_uri(dsn)
    parsed = urlparse(norm_dsn)
    host = str(diag.get("hostname", "")).strip()
    port = int(diag.get("port", 5432))
    dbname = str(diag.get("database", "postgres"))
    full_user = unquote(parsed.username) if parsed.username else str(diag.get("username", "postgres"))
    kwargs: Dict[str, Any] = {
        "host": host,
        "port": port,
        "dbname": dbname,
        "user": full_user,
        "row_factory": dict_row,
        "prepare_threshold": None,
        "connect_timeout": 15,
    }
    if parsed.password is not None:
        kwargs["password"] = unquote(parsed.password)
    if "sslmode=" in norm_dsn.lower() or host.lower() not in {"localhost", "127.0.0.1", "::1"}:
        kwargs["sslmode"] = str(diag.get("sslmode") or "require")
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
        diag = describe_database_target(dsn)
        try:
            conn = psycopg.connect(**kwargs)
        except Exception as exc:
            err_text = _sanitize_db_error(exc, dsn)
            extra = ""
            if "password authentication failed" in err_text.lower() and diag.get("is_supabase_pooler"):
                sent_user = str(kwargs.get("user", diag.get("username", "")))
                extra = (
                    f" [Verified pooler username sent: '{sent_user}' to {kwargs.get('host')}:{kwargs.get('port')} "
                    f"with sslmode='{kwargs.get('sslmode', 'require')}'. Supabase's pooler reports backend role "
                    f"'postgres' in FATAL errors, meaning the password in DATABASE_URL was rejected for project "
                    f"'{sent_user.split('.', 1)[-1]}'.]"
                )
            raise DatabaseConfigurationError(
                f"PostgreSQL connection failed ({mask_database_url(dsn)}): {err_text}{extra}",
                diagnostics=diag,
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


def _probe_postgres_ssl(host: str, port: int, sslmode: str) -> Tuple[bool, str]:
    """Perform a TCP + PostgreSQL SSLRequest + TLS handshake check (no credentials sent)."""
    if sslmode == "disable":
        return True, "SSL disabled explicitly (localhost/dev)."
    ctx = ssl.create_default_context()
    if sslmode not in {"verify-ca", "verify-full"}:
        # Match PostgreSQL sslmode=require semantics: encrypt TLS without requiring public root CA match
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    with socket.create_connection((host, port), timeout=6.0) as raw_sock:
        # PostgreSQL wire protocol SSLRequest packet (length=8, code=80877103)
        raw_sock.sendall(struct.pack("!II", 8, 80877103))
        reply = raw_sock.recv(1)
        if reply != b"S":
            return False, f"Server rejected PostgreSQL SSLRequest (response={reply!r})."
        with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
            cipher = tls_sock.cipher()
            cipher_name = cipher[0] if cipher else "TLS"
            return True, f"TLS verified ({cipher_name}, sslmode={sslmode})."


def run_database_diagnostics(db_target: Any = None) -> Dict[str, Any]:
    """Run safe 9-step PostgreSQL diagnostics without exposing passwords or raw URLs."""
    summary: List[str] = []
    checks: Dict[str, str] = {}
    details: Dict[str, Any] = {}

    raw_input = str(db_target).strip() if db_target is not None else ""
    try:
        if not raw_input:
            raw_input = get_database_url()
        if not raw_input:
            checks["DATABASE CONFIGURATION"] = "FAIL"
            summary.append("DATABASE CONFIGURATION: FAIL (DATABASE_URL is not set)")
            return {
                "ok": False,
                "checks": checks,
                "summary": summary,
                "details": details,
                "exception_type": "DatabaseConfigurationError",
                "error": "DATABASE_URL is not configured in Streamlit Secrets or .env.",
            }
        checks["DATABASE CONFIGURATION"] = "PASS"
        summary.append("DATABASE CONFIGURATION: PASS")
    except Exception as exc:
        checks["DATABASE CONFIGURATION"] = "FAIL"
        summary.append(f"DATABASE CONFIGURATION: FAIL ({type(exc).__name__})")
        return {"ok": False, "checks": checks, "summary": summary, "details": details, "exception_type": type(exc).__name__, "error": str(exc)}

    try:
        norm_dsn, kwargs = build_postgres_connect_kwargs(raw_input)
        diag = describe_database_target(norm_dsn)
        details.update(
            {
                "scheme": diag.get("scheme"),
                "username": diag.get("username"),
                "hostname": diag.get("hostname"),
                "port": diag.get("port"),
                "database": diag.get("database"),
                "sslmode": diag.get("sslmode"),
                "pooler_mode": diag.get("pooler_mode"),
                "is_supabase_pooler": diag.get("is_supabase_pooler"),
            }
        )
        checks["CONNECTION STRING PARSING"] = "PASS"
        summary.append(
            f"CONNECTION STRING PARSING: PASS (user={diag.get('username')}, host={diag.get('hostname')}:{diag.get('port')}, db={diag.get('database')})"
        )
    except DatabaseConfigurationError as exc:
        details.update(exc.diagnostics)
        checks["CONNECTION STRING PARSING"] = "FAIL"
        summary.append(f"CONNECTION STRING PARSING: FAIL ({type(exc).__name__})")
        return {
            "ok": False,
            "checks": checks,
            "summary": summary,
            "details": details,
            "exception_type": type(exc).__name__,
            "error": str(exc),
        }

    host = str(kwargs["host"])
    port = int(kwargs["port"])
    sslmode = str(kwargs.get("sslmode", "require"))

    try:
        addrs = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        details["resolved_ips"] = sorted({str(a[4][0]) for a in addrs})[:4]
        checks["HOST RESOLUTION"] = "PASS"
        summary.append(f"HOST RESOLUTION: PASS ({len(details['resolved_ips'])} address(es))")
    except Exception as exc:
        checks["HOST RESOLUTION"] = "FAIL"
        summary.append(f"HOST RESOLUTION: FAIL ({type(exc).__name__})")
        return {"ok": False, "checks": checks, "summary": summary, "details": details, "exception_type": type(exc).__name__, "error": str(exc)}

    try:
        with socket.create_connection((host, port), timeout=6.0):
            pass
        checks["DATABASE CONNECTIVITY"] = "PASS"
        summary.append(f"DATABASE CONNECTIVITY: PASS ({host}:{port} reachable)")
    except Exception as exc:
        checks["DATABASE CONNECTIVITY"] = "FAIL"
        summary.append(f"DATABASE CONNECTIVITY: FAIL ({type(exc).__name__})")
        return {"ok": False, "checks": checks, "summary": summary, "details": details, "exception_type": type(exc).__name__, "error": str(exc)}

    try:
        ssl_ok, ssl_msg = _probe_postgres_ssl(host, port, sslmode)
        if not ssl_ok:
            checks["SSL CONFIGURATION"] = "FAIL"
            summary.append(f"SSL CONFIGURATION: FAIL ({ssl_msg})")
            return {"ok": False, "checks": checks, "summary": summary, "details": details, "exception_type": "SSLError", "error": ssl_msg}
        checks["SSL CONFIGURATION"] = "PASS"
        summary.append(f"SSL CONFIGURATION: PASS ({ssl_msg})")
    except Exception as exc:
        checks["SSL CONFIGURATION"] = "FAIL"
        summary.append(f"SSL CONFIGURATION: FAIL ({type(exc).__name__})")
        return {"ok": False, "checks": checks, "summary": summary, "details": details, "exception_type": type(exc).__name__, "error": str(exc)}

    try:
        conn = psycopg.connect(**kwargs)
        try:
            checks["AUTHENTICATION"] = "PASS"
            summary.append(f"AUTHENTICATION: PASS (accepted user={kwargs.get('user')})")
            row = conn.execute(
                "SELECT 1 AS ok, current_user AS current_user, current_database() AS current_database, version() AS pg_version"
            ).fetchone()
            details["authenticated_user"] = row["current_user"]
            details["current_database"] = row["current_database"]
            details["version"] = str(row["pg_version"]).split(",")[0]
            checks["DATABASE QUERY"] = "PASS"
            summary.append(
                f"DATABASE QUERY: PASS (SELECT 1 -> current_user={row['current_user']}, current_database={row['current_database']})"
            )
            return {"ok": True, "checks": checks, "summary": summary, "details": details, "exception_type": "", "error": ""}
        finally:
            conn.close()
    except Exception as exc:
        err_msg = _sanitize_db_error(exc, norm_dsn)
        checks["AUTHENTICATION"] = "FAIL"
        summary.append(f"AUTHENTICATION: FAIL ({type(exc).__name__})")
        checks["DATABASE QUERY"] = "SKIPPED"
        summary.append("DATABASE QUERY: SKIPPED")
        return {
            "ok": False,
            "checks": checks,
            "summary": summary,
            "details": details,
            "exception_type": type(exc).__name__,
            "error": err_msg,
        }


def check_database_connection(db_target: Any = None) -> Tuple[bool, str, Dict[str, Any]]:
    """Run a genuine SELECT 1 health check against Supabase PostgreSQL."""
    try:
        target = resolve_db_target(db_target)
        init_db(target)
        with get_connection(target) as conn:
            if is_postgres_url(target):
                diag = describe_database_target(str(target))
                row = conn.execute(
                    "SELECT 1 AS ok, current_user AS current_user, current_database() AS db_name, version() AS pg_version"
                ).fetchone()
                user_row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
                return (
                    True,
                    f"Connected to PostgreSQL ({mask_database_url(str(target))}) with SSL.",
                    {
                        "scheme": diag.get("scheme", "postgresql"),
                        "username": diag.get("username", ""),
                        "authenticated_user": row["current_user"],
                        "hostname": diag.get("hostname", ""),
                        "port": diag.get("port", 5432),
                        "database": row["db_name"],
                        "sslmode": diag.get("sslmode", "require"),
                        "pooler_mode": diag.get("pooler_mode", "session"),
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
    except DatabaseConfigurationError as exc:
        return False, str(exc), exc.diagnostics
    except Exception as exc:
        return False, _sanitize_db_error(exc, str(db_target or "")), {}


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
