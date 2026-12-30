from __future__ import annotations

import pytest

from app.guardrails import GuardrailContext, Guardrails


@pytest.fixture()
def guards() -> Guardrails:
    context = GuardrailContext(
        schema_name="public",
        allowed_tables={
            "regions",
            "customers",
            "products",
            "orders",
            "order_items",
            "employees",
        },
        allowed_columns={
            "id",
            "name",
            "code",
            "email",
            "region_id",
            "segment",
            "created_at",
            "category",
            "unit_price",
            "active",
            "customer_id",
            "order_date",
            "status",
            "channel",
            "total_amount",
            "discount_pct",
            "order_id",
            "product_id",
            "quantity",
            "line_total",
            "salary",
            "ssn",
            "role",
        },
        sensitive_columns={"salary", "ssn", "email"},
    )
    return Guardrails(context, max_rows=500)


def test_allows_read_only_select(guards: Guardrails) -> None:
    sql = """
        SELECT r.name AS region, SUM(o.total_amount) AS total_sales
        FROM orders o
        JOIN customers c ON o.customer_id = c.id
        JOIN regions r ON c.region_id = r.id
        GROUP BY r.name
        ORDER BY total_sales DESC
    """
    decision = guards.validate(sql)
    assert decision.allowed, decision.message
    assert decision.rule == "allowed"
    assert decision.referenced_tables == ["orders", "customers", "regions"]
    assert "__ttq_limited" in (decision.wrapped_sql or "")
    assert "LIMIT 501" in (decision.wrapped_sql or "")


def test_allows_cte_with_select(guards: Guardrails) -> None:
    sql = """
        WITH recent AS (
            SELECT customer_id, total_amount
            FROM orders
            WHERE order_date >= CURRENT_DATE - INTERVAL '30 days'
        )
        SELECT customer_id, SUM(total_amount) AS total
        FROM recent
        GROUP BY customer_id
    """
    decision = guards.validate(sql)
    assert decision.allowed, decision.message


@pytest.mark.parametrize(
    "sql, expected_rule",
    [
        ("DELETE FROM orders", "not_select"),
        ("UPDATE orders SET status = 'cancelled'", "not_select"),
        ("INSERT INTO orders (customer_id) VALUES (1)", "not_select"),
        ("DROP TABLE orders", "not_select"),
        ("SELECT * FROM orders; DROP TABLE orders", "multiple_statements"),
        (
            "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
            "write_operation",
        ),
        ("SELECT * INTO archived_orders FROM orders", "select_into"),
        ("SELECT * FROM orders FOR UPDATE", "locking_read"),
    ],
)
def test_blocks_writes_and_unsafe_statements(
    guards: Guardrails, sql: str, expected_rule: str
) -> None:
    decision = guards.validate(sql)
    assert not decision.allowed
    assert decision.rule == expected_rule


@pytest.mark.parametrize(
    "sql, expected_rule",
    [
        ("SELECT * FROM internal_notes", "table_not_allowed"),
        ("SELECT * FROM pg_catalog.pg_user", "table_not_allowed"),
        ("SELECT * FROM other_schema.orders", "table_not_allowed"),
        (
            "WITH hidden AS (SELECT * FROM api_keys) SELECT * FROM hidden",
            "table_not_allowed",
        ),
        (
            "SELECT * FROM orders WHERE customer_id IN (SELECT id FROM internal_notes)",
            "table_not_allowed",
        ),
    ],
)
def test_blocks_non_allowlisted_tables(
    guards: Guardrails, sql: str, expected_rule: str
) -> None:
    decision = guards.validate(sql)
    assert not decision.allowed
    assert decision.rule == expected_rule


def test_blocks_update_in_from_clause(guards: Guardrails) -> None:
    decision = guards.validate(
        "SELECT * FROM (UPDATE orders SET status = 'x' RETURNING *) AS x"
    )
    assert not decision.allowed
    assert decision.rule in {"invalid_sql", "not_select", "write_operation"}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT salary FROM employees",
        "SELECT e.ssn FROM employees e",
        "SELECT SUM(salary) AS payroll FROM employees",
        "SELECT email FROM customers",
        "SELECT * FROM employees WHERE salary > 100000",
    ],
)
def test_blocks_sensitive_columns(guards: Guardrails, sql: str) -> None:
    decision = guards.validate(sql)
    assert not decision.allowed
    assert decision.rule == "sensitive_column"


def test_blocks_unknown_columns(guards: Guardrails) -> None:
    decision = guards.validate("SELECT password_hash FROM customers")
    assert not decision.allowed
    assert decision.rule == "column_not_allowed"


def test_blocks_forbidden_functions(guards: Guardrails) -> None:
    decision = guards.validate("SELECT pg_read_file('/etc/passwd')")
    assert not decision.allowed
    assert decision.rule == "forbidden_function"


def test_requires_parameter_values(guards: Guardrails) -> None:
    decision = guards.validate(
        "SELECT id FROM orders WHERE status = :status", params={}
    )
    assert not decision.allowed
    assert decision.rule == "missing_parameter"


def test_binds_valid_parameters(guards: Guardrails) -> None:
    decision = guards.validate(
        "SELECT id FROM orders WHERE status = :status",
        params={"status": "completed"},
    )
    assert decision.allowed, decision.message
    assert decision.placeholders == ["status"]


def test_rejects_invalid_parameter_names(guards: Guardrails) -> None:
    decision = guards.validate(
        "SELECT id FROM orders WHERE status = :status",
        params={"status": "completed", "not a name": "x"},
    )
    assert not decision.allowed
    assert decision.rule == "invalid_parameter"


def test_rejects_oversized_parameters(guards: Guardrails) -> None:
    decision = guards.validate(
        "SELECT id FROM orders WHERE status = :status",
        params={"status": "x" * 4_001},
    )
    assert not decision.allowed
    assert decision.rule == "parameter_too_long"


def test_rejects_empty_sql(guards: Guardrails) -> None:
    decision = guards.validate("   ")
    assert not decision.allowed
    assert decision.rule == "empty_sql"


def test_rejects_oversized_sql(guards: Guardrails) -> None:
    decision = guards.validate("SELECT 1 -- " + "x" * 20_000)
    assert not decision.allowed
    assert decision.rule == "sql_too_long"


def test_rejects_invalid_sql(guards: Guardrails) -> None:
    decision = guards.validate("SELEKT * FROM orders")
    assert not decision.allowed
    assert decision.rule == "invalid_sql"
