from __future__ import annotations

import time

import pytest

from app.guardrails import GuardrailContext, Guardrails
from app.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


# --------------------------------------------------------------------------
# Password hashing
# --------------------------------------------------------------------------

def test_password_roundtrip() -> None:
    stored = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", stored)
    assert not verify_password("wrong password", stored)


def test_password_hash_is_salted() -> None:
    assert hash_password("same") != hash_password("same")


def test_password_rejects_garbage() -> None:
    assert not verify_password("x", "not-a-hash")
    assert not verify_password("x", "")


# --------------------------------------------------------------------------
# JWT
# --------------------------------------------------------------------------

def test_jwt_roundtrip() -> None:
    token, expires_in = create_access_token(
        username="alice", role="admin", secret="test-secret", expiry_seconds=3600
    )
    assert expires_in > 0
    payload = decode_access_token(token, "test-secret")
    assert payload is not None
    assert payload["sub"] == "alice"
    assert payload["role"] == "admin"


def test_jwt_rejects_wrong_secret() -> None:
    token, _ = create_access_token(
        username="alice", role="user", secret="test-secret", expiry_seconds=3600
    )
    assert decode_access_token(token, "other-secret") is None


def test_jwt_rejects_expired() -> None:
    token, _ = create_access_token(
        username="alice", role="user", secret="test-secret", expiry_seconds=60
    )
    # Forge an expired token by building one directly.
    import base64
    import hashlib
    import hmac
    import json

    def b64(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    header = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(
        json.dumps(
            {"sub": "alice", "role": "user", "iat": int(time.time()) - 10, "exp": int(time.time()) - 5}
        ).encode()
    )
    signing = f"{header}.{body}"
    sig = b64(hmac.new(b"test-secret", signing.encode("ascii"), hashlib.sha256).digest())
    assert decode_access_token(f"{signing}.{sig}", "test-secret") is None


def test_jwt_rejects_tampered_payload() -> None:
    token, _ = create_access_token(
        username="alice", role="user", secret="test-secret", expiry_seconds=3600
    )
    head, payload, sig = token.split(".")
    tampered = f"{head}.{payload[:-2]}aa.{sig}"
    assert decode_access_token(tampered, "test-secret") is None


def test_jwt_rejects_garbage() -> None:
    assert decode_access_token("garbage", "s") is None
    assert decode_access_token("a.b.c", "s") is None


# --------------------------------------------------------------------------
# Guardrails: role-aware writes
# --------------------------------------------------------------------------

@pytest.fixture()
def context() -> GuardrailContext:
    return GuardrailContext(
        schema_name="public",
        allowed_tables={"orders", "customers"},
        allowed_columns={"id", "total_amount", "status", "customer_id", "ssn"},
        sensitive_columns={"ssn"},
    )


def test_user_cannot_write(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500)
    for sql in [
        "INSERT INTO orders (customer_id, total_amount) VALUES (1, 10)",
        "UPDATE orders SET status = 'x' WHERE id = 1",
        "DELETE FROM orders WHERE id = 1",
    ]:
        decision = guards.validate(sql)
        assert not decision.allowed, sql
        assert decision.rule == "not_select", (sql, decision.rule)


def test_admin_can_insert_with_explicit_columns(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    decision = guards.validate(
        "INSERT INTO orders (customer_id, total_amount) VALUES (1, 10) RETURNING *"
    )
    assert decision.allowed, decision.message
    assert decision.operation == "insert"
    assert decision.write_table == "orders"
    # Writes are not wrapped with the read row-cap.
    assert decision.wrapped_sql == decision.executed_sql


def test_admin_can_update_and_delete_with_where(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    update = guards.validate("UPDATE orders SET status = 'done' WHERE id = 1 RETURNING *")
    assert update.allowed and update.operation == "update", update
    delete = guards.validate("DELETE FROM orders WHERE id = 1 RETURNING *")
    assert delete.allowed and delete.operation == "delete", delete


def test_admin_write_requires_where(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    assert guards.validate("UPDATE orders SET status = 'x'").rule == "write_requires_where"
    assert guards.validate("DELETE FROM orders").rule == "write_requires_where"


def test_admin_insert_requires_columns_and_values(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    no_cols = guards.validate("INSERT INTO orders VALUES (1, 10)")
    assert not no_cols.allowed and no_cols.rule == "write_columns_required", no_cols
    from_select = guards.validate(
        "INSERT INTO orders (customer_id) SELECT id FROM customers"
    )
    assert not from_select.allowed, from_select


def test_admin_write_cannot_touch_app_schema(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    decision = guards.validate("INSERT INTO ttq_app.users (username) VALUES ('x')")
    assert not decision.allowed, decision


def test_admin_write_respects_sensitive_columns(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    decision = guards.validate("UPDATE orders SET ssn = 'x' WHERE id = 1")
    assert not decision.allowed and decision.rule == "sensitive_column", decision
    insert = guards.validate("INSERT INTO orders (customer_id, ssn) VALUES (1, 'x')")
    assert not insert.allowed and insert.rule == "sensitive_column", insert


def test_admin_write_still_single_statement(context: GuardrailContext) -> None:
    guards = Guardrails(context, max_rows=500, allow_writes=True)
    decision = guards.validate(
        "DELETE FROM orders WHERE id = 1; DELETE FROM customers WHERE id = 1"
    )
    assert not decision.allowed, decision
