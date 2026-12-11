"""Tests for Supabase PostgreSQL SSL driver configuration, error masking, and live DB persistence."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import psycopg
import pytest

from src.auth.service import AuthService
from src.config import get_database_url, is_postgres_url
from src.db.database import (
    DatabaseConfigurationError,
    build_postgres_connect_kwargs,
    check_database_connection,
    clear_initialized_cache,
    describe_database_target,
    get_connection,
    mask_database_url,
    parse_and_normalize_postgres_uri,
    resolve_db_target,
    run_database_diagnostics,
)
from src.db.repository import AgentLensRepository
from src.db.seed_demo import provision_user_workspace


def test_postgres_dsn_normalization_ssl_and_secret_masking() -> None:
    raw = "postgres://postgres.proj:MyS3cretPw@aws-0-us-east-1.pooler.supabase.com:6543/postgres"
    assert is_postgres_url(raw) is True
    masked = mask_database_url(raw)
    assert "MyS3cretPw" not in masked
    assert "***" in masked
    assert "pooler.supabase.com:6543" in masked

    dsn, kwargs = build_postgres_connect_kwargs(raw)
    assert dsn.startswith("postgresql://")
    assert kwargs["user"] == "postgres.proj"
    assert kwargs["password"] == "MyS3cretPw"
    assert kwargs["host"] == "aws-0-us-east-1.pooler.supabase.com"
    assert kwargs["port"] == 6543
    assert kwargs["dbname"] == "postgres"
    assert kwargs["sslmode"] == "require"
    assert kwargs["prepare_threshold"] is None
    assert kwargs["connect_timeout"] == 15

    # Localhost does not force remote sslmode unless explicitly provided
    _, local_kwargs = build_postgres_connect_kwargs("postgresql://postgres:pw@localhost:5432/postgres")
    assert "sslmode" not in local_kwargs
    assert local_kwargs["user"] == "postgres"


def test_supabase_session_pooler_brackets_special_chars_and_url_encoded_passwords() -> None:
    # 1. Exact Supabase placeholder template must fail cleanly (never unhandled ValueError in _check_bracketed_netloc)
    placeholder_dsn = (
        "postgresql://postgres.yumvwozklzbgrmzfedcz:[YOUR-DATABASE-PASSWORD]"
        "@aws-0-ap-southeast-2.pooler.supabase.com:5432/postgres"
    )
    with pytest.raises(DatabaseConfigurationError) as exc_info:
        parse_and_normalize_postgres_uri(placeholder_dsn)
    assert "YOUR-DATABASE-PASSWORD" in str(exc_info.value)
    assert exc_info.value.diagnostics["scheme"] == "postgresql"
    assert exc_info.value.diagnostics["hostname"] == "aws-0-ap-southeast-2.pooler.supabase.com"
    assert exc_info.value.diagnostics["port"] == 5432
    assert "YOUR-DATABASE-PASSWORD" not in mask_database_url(placeholder_dsn)

    # 2. Password containing raw special characters including brackets, @, #, / must percent-encode safely
    raw_special_dsn = (
        "postgresql://postgres.yumvwozklzbgrmzfedcz:P@ss[123]#/%ok"
        "@aws-0-ap-southeast-2.pooler.supabase.com:5432/postgres"
    )
    norm_dsn, kw_special = build_postgres_connect_kwargs(raw_special_dsn)
    assert kw_special["sslmode"] == "require"
    assert kw_special["user"] == "postgres.yumvwozklzbgrmzfedcz"
    assert kw_special["password"] == "P@ss[123]#/%ok"
    assert kw_special["host"] == "aws-0-ap-southeast-2.pooler.supabase.com"
    assert kw_special["port"] == 5432
    norm_uri, parsed_diag = parse_and_normalize_postgres_uri(raw_special_dsn)
    assert parsed_diag["username"] == "postgres.yumvwozklzbgrmzfedcz"
    assert "P%40ss%5B123%5D%23%2F%25ok@" in norm_uri
    assert parsed_diag["hostname"] == "aws-0-ap-southeast-2.pooler.supabase.com"
    assert parsed_diag["port"] == 5432
    assert parsed_diag["pooler_mode"] == "session"
    assert "P@ss" not in mask_database_url(raw_special_dsn)

    # 3. Already URL-encoded password must not be double-encoded
    encoded_dsn = (
        "postgresql://postgres.yumvwozklzbgrmzfedcz:My%40Pass%5B9%5D"
        "@aws-0-ap-southeast-2.pooler.supabase.com:5432/postgres?sslmode=require"
    )
    norm_enc, diag_enc = parse_and_normalize_postgres_uri(encoded_dsn)
    assert "My%40Pass%5B9%5D@" in norm_enc
    assert diag_enc["sslmode"] == "require"
    assert "My%40Pass" not in str(describe_database_target(encoded_dsn))

    # 4. Malformed bracketed hostname must raise DatabaseConfigurationError instead of urlparse ValueError
    with pytest.raises(DatabaseConfigurationError):
        parse_and_normalize_postgres_uri("postgresql://postgres:Secret123@bad[host]:5432/postgres")


def test_missing_database_url_raises_clear_config_error() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with patch("streamlit.secrets", {}):
            with pytest.raises(DatabaseConfigurationError) as exc_info:
                resolve_db_target(None)
            assert "DATABASE_URL" in str(exc_info.value)


def test_postgres_connection_error_never_exposes_password() -> None:
    secret_dsn = "postgresql://postgres.proj123:UltraSecretPass987@aws-0-ap-southeast-2.pooler.supabase.com:5432/postgres"
    with patch("src.db.database.psycopg.connect", side_effect=psycopg.OperationalError(f"auth failed for {secret_dsn}")) as mock_conn:
        with pytest.raises(DatabaseConfigurationError) as exc_info:
            with get_connection(secret_dsn):
                pass
        assert "UltraSecretPass987" not in str(exc_info.value)
        assert "***" in str(exc_info.value)
        assert mock_conn.call_args.kwargs["user"] == "postgres.proj123"
        assert mock_conn.call_args.kwargs["host"] == "aws-0-ap-southeast-2.pooler.supabase.com"
        assert mock_conn.call_args.kwargs["port"] == 5432
        assert mock_conn.call_args.kwargs["sslmode"] == "require"


def test_run_database_diagnostics_pass_and_auth_fail_never_expose_secrets() -> None:
    secret_dsn = "postgresql://postgres.proj123:HiddenSecretPass@aws-0-ap-southeast-2.pooler.supabase.com:5432/postgres"
    fake_addr = [(2, 1, 6, "", ("13.238.183.126", 5432))]
    fake_conn = MagicMock()
    fake_conn.execute.return_value.fetchone.return_value = {
        "ok": 1,
        "current_user": "postgres",
        "current_database": "postgres",
        "pg_version": "PostgreSQL 15.8",
    }

    with (
        patch("src.db.database.socket.getaddrinfo", return_value=fake_addr),
        patch("src.db.database.socket.create_connection", return_value=MagicMock()),
        patch("src.db.database._probe_postgres_ssl", return_value=(True, "TLS verified (TLS_AES_256_GCM_SHA384)")),
        patch("src.db.database.psycopg.connect", return_value=fake_conn),
    ):
        res = run_database_diagnostics(secret_dsn)
        assert res["ok"] is True
        assert res["checks"]["DATABASE CONFIGURATION"] == "PASS"
        assert res["checks"]["HOST RESOLUTION"] == "PASS"
        assert res["checks"]["DATABASE CONNECTIVITY"] == "PASS"
        assert res["checks"]["SSL CONFIGURATION"] == "PASS"
        assert res["checks"]["AUTHENTICATION"] == "PASS"
        assert res["checks"]["DATABASE QUERY"] == "PASS"
        assert "HiddenSecretPass" not in str(res)

    with (
        patch("src.db.database.socket.getaddrinfo", return_value=fake_addr),
        patch("src.db.database.socket.create_connection", return_value=MagicMock()),
        patch("src.db.database._probe_postgres_ssl", return_value=(True, "TLS verified")),
        patch(
            "src.db.database.psycopg.connect",
            side_effect=psycopg.OperationalError('FATAL: password authentication failed for user "postgres"'),
        ),
    ):
        fail_res = run_database_diagnostics(secret_dsn)
        assert fail_res["ok"] is False
        assert fail_res["checks"]["SSL CONFIGURATION"] == "PASS"
        assert fail_res["checks"]["AUTHENTICATION"] == "FAIL"
        assert fail_res["exception_type"] == "OperationalError"
        assert "HiddenSecretPass" not in str(fail_res)


def _has_real_database_url() -> bool:
    dsn = get_database_url()
    if not dsn:
        return False
    try:
        parse_and_normalize_postgres_uri(dsn)
        return True
    except DatabaseConfigurationError:
        return False


@pytest.mark.skipif(
    not _has_real_database_url(),
    reason="Set valid non-placeholder DATABASE_URL to run live Supabase PostgreSQL integration tests",
)
def test_live_supabase_postgresql_auth_and_persistence() -> None:
    """Verify real signup, hashed session, logout, restart reload, and workspace isolation on Supabase PostgreSQL."""
    dsn = get_database_url()
    ok_db, msg_db, details = check_database_connection(dsn)
    assert ok_db, f"Live Supabase PostgreSQL check failed: {msg_db}"
    assert details.get("database")

    u1_email = f"pgtest_{uuid.uuid4().hex[:8]}@example.com"
    u2_email = f"pgtest_{uuid.uuid4().hex[:8]}@example.com"
    created_user_ids: list[str] = []
    created_ws_ids: list[str] = []

    try:
        svc1 = AuthService(dsn)
        ok1, msg1, ctx1 = svc1.register_user(
            "PG Test One", u1_email, "PassPG1234", "PassPG1234", terms_accepted=True
        )
        assert ok1 and ctx1 is not None, msg1
        created_user_ids.append(ctx1.user_id)
        created_ws_ids.append(ctx1.workspace_id)
        provision_user_workspace(dsn, ctx1.workspace_id)

        # Duplicate normalized email rejected
        ok_dup, _, _ = svc1.register_user(
            "PG Test Dup", f"  {u1_email.upper()}  ", "PassPG1234", "PassPG1234", terms_accepted=True
        )
        assert not ok_dup

        # Logout invalidates session
        svc1.logout_session(ctx1.session_token)
        assert svc1.validate_session(ctx1.session_token) is None

        # Simulate app restart by clearing in-process cache and creating fresh AuthService
        clear_initialized_cache()
        svc_restarted = AuthService(dsn)
        ok_in, _, ctx_in = svc_restarted.login_user(u1_email, "PassPG1234", remember_me=True)
        assert ok_in and ctx_in is not None and ctx_in.session_token is not None
        assert svc_restarted.validate_session(ctx_in.session_token) is not None

        # Create extra workspace & verify persistence
        ok_ws, _, extra_ws_id = svc_restarted.create_workspace(ctx_in.user_id, "PG Staging Lab")
        assert ok_ws and extra_ws_id is not None
        created_ws_ids.append(extra_ws_id)
        provision_user_workspace(dsn, extra_ws_id)

        # Second user isolation check
        ok2, _, ctx2 = svc_restarted.register_user(
            "PG Test Two", u2_email, "PassPG5678", "PassPG5678", terms_accepted=True
        )
        assert ok2 and ctx2 is not None
        created_user_ids.append(ctx2.user_id)
        created_ws_ids.append(ctx2.workspace_id)
        provision_user_workspace(dsn, ctx2.workspace_id)

        repo1 = AgentLensRepository(dsn, workspace_id=ctx1.workspace_id)
        repo2 = AgentLensRepository(dsn, workspace_id=ctx2.workspace_id)
        priv_id = f"{ctx1.workspace_id}_priv_pg"
        repo1.upsert_agent(priv_id, "PG Private Agent", "User 1 only", "demo-rag-reasoner", "v1.0", "rag")
        assert all(a["id"] != priv_id for a in repo2.list_agents())
    finally:
        with get_connection(dsn) as conn:
            for wid in created_ws_ids:
                conn.execute("DELETE FROM alerts WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM reports WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM model_configs WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM eval_runs WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM eval_datasets WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM agents WHERE workspace_id = %s", (wid,))
                conn.execute("DELETE FROM workspaces WHERE id = %s", (wid,))
            for uid in created_user_ids:
                conn.execute("DELETE FROM users WHERE id = %s", (uid,))
