"""Authentication, session management, password reset, and workspace provisioning (PostgreSQL)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import psycopg

from src.auth.security import (
    generate_opaque_token,
    hash_password,
    hash_token_sha256,
    validate_registration_inputs,
    verify_password,
)
from src.db.database import get_connection, init_db, resolve_db_target
from src.db.repository import new_id, utc_now_iso


@dataclass
class AuthContext:
    """Authenticated user + active workspace state."""

    user_id: str
    full_name: str
    email: str
    workspace_id: str
    workspace_name: str
    is_demo: bool
    onboarding_completed: bool
    onboarding_step: int
    session_token: Optional[str] = None


class AuthService:
    """Handles account creation, login, session expiration, password reset, and workspace isolation."""

    def __init__(self, db_path: Any = None) -> None:
        self.db_path = resolve_db_target(db_path)
        init_db(self.db_path)

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        confirm_password: str,
        terms_accepted: bool,
        workspace_name: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[AuthContext]]:
        """Create a hashed user account, isolated personal workspace, and active session."""
        ok, err = validate_registration_inputs(
            full_name, email, password, confirm_password, terms_accepted
        )
        if not ok:
            return False, err, None

        norm_email = email.strip().lower()
        clean_name = full_name.strip()
        ws_title = (workspace_name or f"{clean_name.split()[0]}'s Workspace").strip()

        try:
            with get_connection(self.db_path) as conn:
                existing = conn.execute(
                    "SELECT id FROM users WHERE LOWER(email) = %s", (norm_email,)
                ).fetchone()
                if existing:
                    return False, "An account with this email already exists. Please sign in.", None

                user_id = new_id("usr")
                ws_id = new_id("ws")
                now = utc_now_iso()
                pw_hash = hash_password(password)

                conn.execute(
                    """
                    INSERT INTO users (
                        id, full_name, email, password_hash, role,
                        terms_accepted, onboarding_completed, onboarding_step, created_at, last_login_at
                    )
                    VALUES (%s, %s, %s, %s, 'owner', 1, 0, 1, %s, %s)
                    """,
                    (user_id, clean_name, norm_email, pw_hash, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO workspaces (id, name, owner_user_id, is_demo, retention_days, created_at)
                    VALUES (%s, %s, %s, 0, 90, %s)
                    """,
                    (ws_id, ws_title, user_id, now),
                )

                raw_tok, tok_hash = generate_opaque_token("agl_sess")
                exp = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(timespec="seconds")
                conn.execute(
                    """
                    INSERT INTO user_sessions (token_hash, user_id, workspace_id, remember_me, expires_at, created_at)
                    VALUES (%s, %s, %s, 0, %s, %s)
                    """,
                    (tok_hash, user_id, ws_id, exp, now),
                )
        except psycopg.errors.UniqueViolation:
            return False, "An account with this email already exists. Please sign in.", None

        ctx = AuthContext(
            user_id=user_id,
            full_name=clean_name,
            email=norm_email,
            workspace_id=ws_id,
            workspace_name=ws_title,
            is_demo=False,
            onboarding_completed=False,
            onboarding_step=1,
            session_token=raw_tok,
        )
        return True, "Account created successfully.", ctx

    def login_user(
        self, email: str, password: str, remember_me: bool = False
    ) -> Tuple[bool, str, Optional[AuthContext]]:
        """Authenticate email & password and issue a server-side expiring session."""
        norm_email = email.strip().lower()
        if not norm_email or not password:
            return False, "Email and password are required.", None

        with get_connection(self.db_path) as conn:
            user = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = %s", (norm_email,)
            ).fetchone()
            if not user or not verify_password(password, user["password_hash"]):
                return False, "Invalid email or password.", None

            ws = conn.execute(
                "SELECT * FROM workspaces WHERE owner_user_id = %s ORDER BY created_at ASC LIMIT 1",
                (user["id"],),
            ).fetchone()
            if not ws:
                ws_id = new_id("ws")
                now = utc_now_iso()
                ws_name = f"{user['full_name'].split()[0]}'s Workspace"
                conn.execute(
                    """
                    INSERT INTO workspaces (id, name, owner_user_id, is_demo, retention_days, created_at)
                    VALUES (%s, %s, %s, 0, 90, %s)
                    """,
                    (ws_id, ws_name, user["id"], now),
                )
            else:
                ws_id = ws["id"]
                ws_name = ws["name"]

            now = utc_now_iso()
            conn.execute(
                "UPDATE users SET last_login_at = %s WHERE id = %s",
                (now, user["id"]),
            )
            ttl = timedelta(days=30) if remember_me else timedelta(hours=24)
            exp = (datetime.now(timezone.utc) + ttl).isoformat(timespec="seconds")
            raw_tok, tok_hash = generate_opaque_token("agl_sess")
            conn.execute(
                """
                INSERT INTO user_sessions (token_hash, user_id, workspace_id, remember_me, expires_at, created_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (tok_hash, user["id"], ws_id, 1 if remember_me else 0, exp, now),
            )

        return (
            True,
            "Signed in successfully.",
            AuthContext(
                user_id=user["id"],
                full_name=user["full_name"],
                email=user["email"],
                workspace_id=ws_id,
                workspace_name=ws_name,
                is_demo=False,
                onboarding_completed=bool(user["onboarding_completed"]),
                onboarding_step=int(user["onboarding_step"] or 1),
                session_token=raw_tok,
            ),
        )

    def validate_session(self, raw_token: Optional[str]) -> Optional[AuthContext]:
        """Verify session token exists and is not expired."""
        if not raw_token:
            return None
        tok_hash = hash_token_sha256(raw_token)
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT s.*, u.full_name, u.email, u.onboarding_completed, u.onboarding_step,
                       w.name AS workspace_name, w.is_demo
                FROM user_sessions s
                JOIN users u ON s.user_id = u.id
                JOIN workspaces w ON s.workspace_id = w.id
                WHERE s.token_hash = %s
                """,
                (tok_hash,),
            ).fetchone()
            if not row:
                return None
            exp = datetime.fromisoformat(row["expires_at"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) >= exp:
                conn.execute("DELETE FROM user_sessions WHERE token_hash = %s", (tok_hash,))
                return None
            return AuthContext(
                user_id=row["user_id"],
                full_name=row["full_name"],
                email=row["email"],
                workspace_id=row["workspace_id"],
                workspace_name=row["workspace_name"],
                is_demo=bool(row["is_demo"]),
                onboarding_completed=bool(row["onboarding_completed"]),
                onboarding_step=int(row["onboarding_step"] or 1),
                session_token=raw_token,
            )

    def logout_session(self, raw_token: Optional[str]) -> None:
        """Invalidate the server-side session token."""
        if not raw_token:
            return
        tok_hash = hash_token_sha256(raw_token)
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM user_sessions WHERE token_hash = %s", (tok_hash,))

    def switch_workspace(self, raw_token: Optional[str], workspace_id: str) -> Optional[AuthContext]:
        """Switch active workspace if owned by the authenticated user."""
        ctx = self.validate_session(raw_token)
        if not ctx or not raw_token:
            return None
        tok_hash = hash_token_sha256(raw_token)
        with get_connection(self.db_path) as conn:
            ws = conn.execute(
                "SELECT * FROM workspaces WHERE id = %s AND owner_user_id = %s",
                (workspace_id, ctx.user_id),
            ).fetchone()
            if not ws:
                return None
            conn.execute(
                "UPDATE user_sessions SET workspace_id = %s WHERE token_hash = %s",
                (workspace_id, tok_hash),
            )
        ctx.workspace_id = ws["id"]
        ctx.workspace_name = ws["name"]
        ctx.is_demo = bool(ws["is_demo"])
        return ctx

    def list_user_workspaces(self, user_id: str) -> List[Dict[str, Any]]:
        """List all workspaces owned by a user."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces WHERE owner_user_id = %s ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_workspace(self, user_id: str, name: str) -> Tuple[bool, str, Optional[str]]:
        """Create a new isolated workspace for an authenticated user."""
        clean = name.strip()
        if len(clean) < 2:
            return False, "Workspace name must be at least 2 characters.", None
        ws_id = new_id("ws")
        now = utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO workspaces (id, name, owner_user_id, is_demo, retention_days, created_at)
                VALUES (%s, %s, %s, 0, 90, %s)
                """,
                (ws_id, clean, user_id, now),
            )
        return True, f"Workspace '{clean}' created.", ws_id

    def update_workspace_retention(self, workspace_id: str, retention_days: int) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE workspaces SET retention_days = %s WHERE id = %s",
                (int(retention_days), workspace_id),
            )

    def get_workspace(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = %s", (workspace_id,)
            ).fetchone()
            return dict(row) if row else None

    def update_onboarding_progress(
        self, user_id: str, step: int, completed: bool = False
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE users
                SET onboarding_step = %s, onboarding_completed = %s
                WHERE id = %s
                """,
                (int(step), 1 if completed else 0, user_id),
            )

    def update_profile(self, user_id: str, full_name: str) -> bool:
        clean = full_name.strip()
        if len(clean) < 2:
            return False
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE users SET full_name = %s WHERE id = %s",
                (clean, user_id),
            )
        return True

    def request_password_reset(self, email: str) -> Tuple[bool, str, Optional[str]]:
        """Generate a single-use expiring password reset code."""
        norm_email = email.strip().lower()
        with get_connection(self.db_path) as conn:
            user = conn.execute(
                "SELECT id FROM users WHERE LOWER(email) = %s", (norm_email,)
            ).fetchone()
            if not user:
                return False, "No account found for that email address.", None
            raw_code, code_hash = generate_opaque_token("rst")
            exp = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, used, created_at)
                VALUES (%s, %s, %s, %s, 0, %s)
                """,
                (new_id("prt"), user["id"], code_hash, exp, utc_now_iso()),
            )
        return True, "Password reset code generated (valid for 15 minutes).", raw_code

    def complete_password_reset(
        self, email: str, reset_code: str, new_password: str, confirm_password: str
    ) -> Tuple[bool, str]:
        """Validate reset code, update scrypt password hash, and revoke prior sessions."""
        if len(new_password) < 8:
            return False, "New password must be at least 8 characters long."
        if new_password != confirm_password:
            return False, "Passwords do not match."

        norm_email = email.strip().lower()
        code_hash = hash_token_sha256(reset_code)
        with get_connection(self.db_path) as conn:
            user = conn.execute(
                "SELECT id FROM users WHERE LOWER(email) = %s", (norm_email,)
            ).fetchone()
            if not user:
                return False, "Account not found."
            tok = conn.execute(
                """
                SELECT * FROM password_reset_tokens
                WHERE user_id = %s AND token_hash = %s AND used = 0
                ORDER BY created_at DESC LIMIT 1
                """,
                (user["id"], code_hash),
            ).fetchone()
            if not tok:
                return False, "Invalid or already used reset code."
            exp = datetime.fromisoformat(tok["expires_at"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) >= exp:
                return False, "Reset code has expired. Request a new one."

            conn.execute(
                "UPDATE users SET password_hash = %s WHERE id = %s",
                (hash_password(new_password), user["id"]),
            )
            conn.execute(
                "UPDATE password_reset_tokens SET used = 1 WHERE id = %s",
                (tok["id"],),
            )
            conn.execute("DELETE FROM user_sessions WHERE user_id = %s", (user["id"],))

        return True, "Password updated. You can now sign in with your new password."

    @staticmethod
    def demo_context() -> AuthContext:
        """Return the isolated Demo Workspace context for 'Try Demo Without Signing Up'."""
        return AuthContext(
            user_id="demo_user",
            full_name="Demo Explorer",
            email="demo@agentlens.local",
            workspace_id="ws_demo",
            workspace_name="Demo Workspace",
            is_demo=True,
            onboarding_completed=True,
            onboarding_step=3,
            session_token=None,
        )
