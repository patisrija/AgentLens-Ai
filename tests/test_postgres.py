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
    get_connection,
    mask_database_url,
    resolve_db_target,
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
    assert kwargs["sslmode"] == "require"
    assert kwargs["prepare_threshold"] is None
    assert kwargs["connect_timeout"] == 15

    # Localhost does not force remote sslmode unless explicitly provided
    _, local_kwargs = build_postgres_connect_kwargs("postgresql://postgres:pw@localhost:5432/postgres")
    assert "sslmode" not in local_kwargs


def test_missing_database_url_raises_clear_config_error() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with patch("streamlit.secrets", {}):
            with pytest.raises(DatabaseConfigurationError) as exc_info:
                resolve_db_target(None)
            assert "DATABASE_URL" in str(exc_info.value)


def test_postgres_connection_error_never_exposes_password() -> None:
    secret_dsn = "postgresql://postgres:UltraSecretPass987@db.example.supabase.co:5432/postgres"
    with patch("src.db.database.psycopg.connect", side_effect=psycopg.OperationalError(f"auth failed for {secret_dsn}")):
        with pytest.raises(DatabaseConfigurationError) as exc_info:
            with get_connection(secret_dsn):
                pass
        assert "UltraSecretPass987" not in str(exc_info.value)
        assert "***" in str(exc_info.value)


@pytest.mark.skipif(not get_database_url(), reason="Set DATABASE_URL to run live Supabase PostgreSQL integration tests")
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
