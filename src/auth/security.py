"""Password hashing (scrypt), session tokens, and input validation helpers."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Tuple


EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def hash_password(password: str) -> str:
    """Hash a password with a per-user 16-byte random salt using hashlib.scrypt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt$16384$8$1${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_opaque_token(prefix: str = "agl_sess") -> Tuple[str, str]:
    """Generate (raw_token, sha256_hex) for sessions or password resets."""
    raw = f"{prefix}_{secrets.token_urlsafe(24)}"
    return raw, hash_token_sha256(raw)


def hash_token_sha256(raw_token: str) -> str:
    """Compute SHA-256 hex digest of a session or reset token."""
    return hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()


def validate_registration_inputs(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    terms_accepted: bool,
) -> Tuple[bool, str]:
    """Validate user sign-up form fields."""
    if not full_name.strip() or len(full_name.strip()) < 2:
        return False, "Please enter your full name (at least 2 characters)."
    if not EMAIL_RE.match(email.strip()):
        return False, "Please enter a valid email address."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return False, "Password must include at least one letter and one number."
    if password != confirm_password:
        return False, "Password and Confirm Password do not match."
    if not terms_accepted:
        return False, "Please accept the Terms of Service and Privacy Policy to continue."
    return True, ""
