"""Token generation, SHA-256 hashing, and Bearer/Header authentication for external agents."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Dict, Optional, Tuple

from src.config import _get_secret


def generate_agent_token() -> Tuple[str, str, str]:
    """Generate (raw_token, sha256_hash, masked_prefix) for an external agent."""
    raw = f"agl_ext_{secrets.token_hex(16)}"
    return raw, hash_token(raw), mask_token_prefix(raw)


def hash_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest of a raw bearer token."""
    return hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()


def mask_token_prefix(raw_token: str) -> str:
    """Return a non-secret prefix representation suitable for display in SQLite/UI."""
    s = raw_token.strip()
    if len(s) <= 12:
        return "agl_ext_****"
    return f"{s[:12]}...{s[-4:]}"


def extract_bearer_token(authorization: Optional[str], x_api_key: Optional[str]) -> str:
    """Extract raw token from Authorization: Bearer <tok> or X-AgentLens-Key header."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if x_api_key:
        return x_api_key.strip()
    return ""


def verify_agent_credentials(
    agent_record: Optional[Dict[str, object]],
    raw_token: str,
) -> Tuple[bool, int, str]:
    """Validate an incoming request token against a registered external agent.

    Returns (authorized, http_status_code, detail_message).
    """
    if agent_record is None:
        return False, 404, "External agent_id is not registered."
    if not bool(agent_record.get("is_external")):
        return False, 403, "Target agent_id is an internal AgentLens profile, not an external agent."
    if not raw_token:
        return False, 401, "Missing authentication token. Provide 'Authorization: Bearer <token>' or 'X-AgentLens-Key'."

    stored_hash = str(agent_record.get("api_token_hash") or "")
    provided_hash = hash_token(raw_token)
    if stored_hash and hmac.compare_digest(stored_hash, provided_hash):
        return True, 200, "Authenticated"

    shared_key = _get_secret("AGENTLENS_INGEST_KEY", "")
    if shared_key and hmac.compare_digest(shared_key, raw_token):
        return True, 200, "Authenticated via AGENTLENS_INGEST_KEY"

    return False, 403, "Invalid API token for the specified external agent."
