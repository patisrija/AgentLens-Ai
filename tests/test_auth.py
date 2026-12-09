"""Tests for multi-user authentication, scrypt hashing, session expiry, password reset, and workspace isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.auth.security import hash_password, hash_token_sha256, verify_password
from src.auth.service import AuthService
from src.db.database import get_connection
from src.db.repository import AgentLensRepository
from src.db.seed_demo import provision_user_workspace


def test_password_hashing_and_registration_validation(tmp_path: Path) -> None:
    hashed = hash_password("Secret123")
    assert hashed.startswith("scrypt$")
    assert "Secret123" not in hashed
    assert verify_password("Secret123", hashed) is True
    assert verify_password("WrongPass1", hashed) is False

    db_file = tmp_path / "auth.db"
    svc = AuthService(db_file)

    ok_terms, msg_terms, _ = svc.register_user(
        "Alice Dev", "alice@example.com", "Password1", "Password1", terms_accepted=False
    )
    assert not ok_terms and "Terms" in msg_terms

    ok_reg, msg_reg, ctx = svc.register_user(
        "Alice Dev", "alice@example.com", "Password1", "Password1", terms_accepted=True
    )
    assert ok_reg and ctx is not None
    assert ctx.session_token is not None

    # Duplicate email rejected
    ok_dup, _, _ = svc.register_user(
        "Alice Two", "alice@example.com", "Password1", "Password1", terms_accepted=True
    )
    assert not ok_dup


def test_login_logout_session_expiration_and_password_reset(tmp_path: Path) -> None:
    db_file = tmp_path / "sess.db"
    svc = AuthService(db_file)
    ok, _, ctx = svc.register_user(
        "Bob Engineer", "bob@example.com", "Pass1234", "Pass1234", terms_accepted=True
    )
    assert ok and ctx is not None
    svc.logout_session(ctx.session_token)
    assert svc.validate_session(ctx.session_token) is None

    # Wrong password rejected
    ok_bad, _, _ = svc.login_user("bob@example.com", "WrongPass99")
    assert not ok_bad

    # Valid login
    ok_in, _, ctx_in = svc.login_user("bob@example.com", "Pass1234", remember_me=True)
    assert ok_in and ctx_in is not None and ctx_in.session_token is not None
    assert svc.validate_session(ctx_in.session_token) is not None

    # Simulate expired session
    tok_hash = hash_token_sha256(ctx_in.session_token)
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    with get_connection(db_file) as conn:
        conn.execute("UPDATE user_sessions SET expires_at = %s WHERE token_hash = %s", (past, tok_hash))
    assert svc.validate_session(ctx_in.session_token) is None

    # Password reset flow
    ok_req, _, reset_code = svc.request_password_reset("bob@example.com")
    assert ok_req and reset_code is not None
    ok_rst, _ = svc.complete_password_reset("bob@example.com", reset_code, "NewPass99", "NewPass99")
    assert ok_rst
    ok_new, _, _ = svc.login_user("bob@example.com", "NewPass99")
    assert ok_new


def test_workspace_data_isolation_across_users(tmp_path: Path) -> None:
    db_file = tmp_path / "iso.db"
    svc = AuthService(db_file)
    _, _, u1 = svc.register_user("User One", "u1@example.com", "Pass1234", "Pass1234", True)
    _, _, u2 = svc.register_user("User Two", "u2@example.com", "Pass1234", "Pass1234", True)
    assert u1 is not None and u2 is not None

    provision_user_workspace(db_file, u1.workspace_id)
    provision_user_workspace(db_file, u2.workspace_id)

    r1 = AgentLensRepository(db_file, workspace_id=u1.workspace_id)
    r2 = AgentLensRepository(db_file, workspace_id=u2.workspace_id)

    r1.upsert_agent(
        agent_id=f"{u1.workspace_id}_private_ag",
        name="User1 Private Agent",
        description="Only visible to user 1",
        model="demo-rag-reasoner",
        prompt_version="v1.0",
        agent_type="rag",
    )
    r1.insert_trace(
        {
            "agent_id": f"{u1.workspace_id}_private_ag",
            "input_text": "Private query",
            "output_text": "Private output",
            "status": "ok",
            "latency_ms": 50.0,
        },
        [],
    )

    assert len(r1.list_traces()) == 1
    assert len(r2.list_traces()) == 0
    assert any(a["name"] == "User1 Private Agent" for a in r1.list_agents())
    assert not any(a["name"] == "User1 Private Agent" for a in r2.list_agents())
