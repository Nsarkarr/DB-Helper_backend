from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid

_PBKDF2_ITERATIONS = 210_000
_SALT_BYTES = 16


# --------------------------------------------------------------------------
# Password hashing (PBKDF2-HMAC-SHA256, stdlib only)
# --------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(
        _PBKDF2_ITERATIONS,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_b64, digest_b64 = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(digest_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Verified against when the username does not exist, so login timing does not
# reveal whether an account is present. Computed once at import.
_DUMMY_HASH = hash_password("dummy-password-for-timing-parity")


def verify_password_dummy(password: str) -> bool:
    return verify_password(password, _DUMMY_HASH)


# --------------------------------------------------------------------------
# JWT (HS256) implemented with stdlib hmac/hashlib
# --------------------------------------------------------------------------

def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_access_token(
    *,
    username: str,
    role: str,
    secret: str,
    expiry_seconds: int,
) -> tuple[str, int]:
    now = int(time.time())
    expires = now + max(60, int(expiry_seconds))
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role if role in {"admin", "user"} else "user",
        "iat": now,
        "exp": expires,
        "jti": uuid.uuid4().hex,
    }
    signing_input = "{}.{}".format(
        _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
        _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
    )
    signature = hmac.new(
        secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    token = "{}.{}".format(signing_input, _b64url_encode(signature))
    return token, expires - now


def decode_access_token(token: str, secret: str) -> dict | None:
    """Return the JWT payload when the signature and expiry are valid."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, signature_b64 = parts
        header = json.loads(_b64url_decode(header_b64))
        if header.get("alg") != "HS256":
            return None
        signing_input = "{}.{}".format(header_b64, payload_b64)
        expected = hmac.new(
            secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256
        ).digest()
        provided = _b64url_decode(signature_b64)
        if not hmac.compare_digest(expected, provided):
            return None
        payload = json.loads(_b64url_decode(payload_b64))
        expires = payload.get("exp")
        if not isinstance(expires, (int, float)) or int(expires) < int(time.time()):
            return None
        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject:
            return None
        return payload
    except (ValueError, TypeError, KeyError):
        return None
