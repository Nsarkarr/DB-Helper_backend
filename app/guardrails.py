from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from .errors import GuardrailViolation

logger = logging.getLogger(__name__)

MAX_SQL_LENGTH = 20_000
MAX_PARAMETERS = 50
MAX_PARAM_VALUE_LENGTH = 4_000

FORBIDDEN_FUNCTIONS = {
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_ls_logdir",
    "pg_ls_waldir",
    "pg_ls_archive_statusdir",
    "pg_ls_tmpdir",
    "pg_stat_file",
    "pg_sleep",
    "pg_sleep_for",
    "pg_sleep_until",
    "pg_execute_server_program",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_reload_conf",
    "pg_rotate_logfile",
    "pg_switch_wal",
    "pg_create_restore_point",
    "pg_promote",
    "pg_drop_replication_slot",
    "dblink",
    "dblink_exec",
    "dblink_connect",
    "dblink_connect_u",
    "dblink_disconnect",
    "lo_import",
    "lo_export",
    "lo_create",
    "lo_unlink",
    "query_to_xml",
    "query_to_xmlschema",
    "query_to_xml_and_xmlschema",
    "cursor_to_xml",
    "table_to_xml",
    "table_to_xmlschema",
    "set_config",
    "current_setting",
    "pg_read_server_files",
    "pg_write_server_files",
    "pg_execute_server_files",
}

_FORBIDDEN_PREFIXES = (
    "pg_read_",
    "pg_ls_",
    "pg_stat_file",
    "pg_sleep",
    "dblink",
    "lo_import",
    "lo_export",
)

_DANGEROUS_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Create",
    "Drop",
    "Alter",
    "TruncateTable",
    "Merge",
    "Grant",
    "Revoke",
    "Copy",
    "LoadData",
    "Set",
    "Show",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "Command",
    "Into",
    "Lock",
)


@dataclass
class GuardrailDecision:
    allowed: bool
    rule: str = "allowed"
    message: str = ""
    executed_sql: str | None = None
    wrapped_sql: str | None = None
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    operation: str = "read"  # read | insert | update | delete
    write_table: str | None = None


@dataclass
class GuardrailContext:
    schema_name: str
    allowed_tables: set[str]
    allowed_columns: set[str]
    sensitive_columns: set[str]


class Guardrails:
    """Code-enforced rules. The LLM prompt is never the only line of defence.

    Read queries run for every authenticated identity. Write statements
    (single INSERT/UPDATE/DELETE against an allowlisted table) are only
    permitted when ``allow_writes`` is set — the service layer passes it
    exclusively for administrator logins. Normal users and API keys can
    therefore never reach the write path here or in the database layer.
    """

    def __init__(
        self,
        context: GuardrailContext,
        max_rows: int,
        *,
        allow_writes: bool = False,
        app_schema_name: str = "ttq_app",
    ) -> None:
        self.context = context
        self.max_rows = max_rows
        self.allow_writes = allow_writes
        self.app_schema_name = (app_schema_name or "ttq_app").lower()

    def validate(self, sql: str, params: dict[str, Any] | None = None) -> GuardrailDecision:
        params = params or {}
        decision = GuardrailDecision(allowed=False)
        try:
            decision = self._validate(sql, params)
        except GuardrailViolation as exc:
            decision = GuardrailDecision(
                allowed=False,
                rule=exc.rule,
                message=exc.public_message,
                referenced_tables=decision.referenced_tables,
                referenced_columns=decision.referenced_columns,
            )
        if not decision.allowed:
            logger.info("Guardrail blocked SQL: rule=%s", decision.rule)
        return decision

    # -------------------------------------------------------------- statements
    def _statement_operation(self, expression: Any) -> tuple[str, Any | None]:
        """Classify the top-level statement.

        Returns ``(operation, write_target_node)`` where the target node is
        the ``exp.Table`` a write acts on (``None`` for reads).
        """
        if isinstance(expression, exp.Insert):
            return "insert", expression.this
        if isinstance(expression, exp.Update):
            return "update", expression.this
        if isinstance(expression, exp.Delete):
            return "delete", expression.this
        return "read", None

    def _validate(self, sql: str, params: dict[str, Any]) -> GuardrailDecision:
        if not sql or not sql.strip():
            raise GuardrailViolation("empty_sql", "The model did not produce a SQL statement.")
        if len(sql) > MAX_SQL_LENGTH:
            raise GuardrailViolation("sql_too_long", "The generated query is too large.")

        try:
            statements = [parsed for parsed in sqlglot.parse(sql, read="postgres") if parsed is not None]
        except ParseError as exc:
            logger.info("SQL parse failed: %s", exc)
            raise GuardrailViolation("invalid_sql", "The generated query is not valid PostgreSQL.") from exc

        if len(statements) == 0:
            raise GuardrailViolation("empty_sql", "The model did not produce a SQL statement.")
        if len(statements) > 1:
            raise GuardrailViolation(
                "multiple_statements", "Only one SQL statement is allowed per request."
            )

        expression = statements[0]
        if isinstance(expression, exp.Subquery):
            expression = expression.this

        operation, write_target = self._statement_operation(expression)
        is_write = operation != "read"

        if not is_write and not isinstance(
            expression, (exp.Select, exp.Union, exp.Intersect, exp.Except)
        ):
            raise GuardrailViolation(
                "not_select", "Only read-only SELECT statements are allowed."
            )
        if is_write and not self.allow_writes:
            raise GuardrailViolation(
                "not_select",
                "Only read-only SELECT statements are allowed.",
            )
        if is_write:
            self._validate_write_shape(expression, operation, write_target)

        # Report the specific rule for SELECT INTO and locking reads before the
        # generic dangerous-node walk, so clients get actionable rule names.
        # Some sqlglot versions expose SELECT INTO as a child node rather than
        # an argument on the Select expression.
        if any(True for _ in expression.find_all(exp.Into)):
            raise GuardrailViolation(
                "select_into", "SELECT INTO is not permitted; the service is read-only."
            )
        for select in expression.find_all(exp.Select):
            if select.args.get("into") is not None:
                raise GuardrailViolation(
                    "select_into", "SELECT INTO is not permitted; the service is read-only."
                )
            if select.args.get("locks"):
                raise GuardrailViolation(
                    "locking_read", "Locking reads are not permitted."
                )
        if any(True for _ in expression.find_all(exp.Lock)):
            raise GuardrailViolation(
                "locking_read", "Locking reads are not permitted."
            )

        # Defence in depth: reject every non-query node anywhere in the tree,
        # including inside CTEs such as WITH x AS (DELETE ... RETURNING *).
        # The single write node at the root of an admin write is the one
        # permitted exception; writes nested anywhere else stay blocked.
        root_node = next((n for n in expression.walk() if n is not None), None)
        for node in expression.walk():
            if node is None:
                continue
            if is_write and node is root_node:
                continue
            node_name = type(node).__name__
            if node_name in _DANGEROUS_NODE_NAMES:
                raise GuardrailViolation(
                    "write_operation", "Only read-only SELECT statements are allowed."
                )

        # Writes may only ever touch allowlisted application tables — never
        # the ttq_app bookkeeping schema, whatever the allowlist says.
        if is_write:
            for target in expression.find_all(exp.Table):
                if (target.db or "").lower() == self.app_schema_name:
                    raise GuardrailViolation(
                        "table_not_allowed",
                        "The query references a table that is not available.",
                    )

        cte_names = {
            cte.alias_or_name.lower() for cte in expression.find_all(exp.CTE) if cte.alias_or_name
        }
        output_aliases = {
            alias.alias.lower()
            for alias in expression.find_all(exp.Alias)
            if alias.alias and alias.alias != "*"
        }

        referenced_tables: list[str] = []
        for table in expression.find_all(exp.Table):
            name = (table.name or "").lower()
            if name and name in cte_names:
                continue
            if not name:
                raise GuardrailViolation(
                    "table_function", "Table functions are not permitted in this service."
                )
            if table.catalog:
                raise GuardrailViolation(
                    "table_not_allowed", "The query references a table that is not available."
                )
            db = (table.db or "").lower()
            if db and db != self.context.schema_name.lower():
                raise GuardrailViolation(
                    "table_not_allowed", "The query references a table that is not available."
                )
            if name not in self.context.allowed_tables:
                raise GuardrailViolation(
                    "table_not_allowed", "The query references a table that is not available."
                )
            if name not in referenced_tables:
                referenced_tables.append(name)

        # INSERT target columns live in a Schema node's Identifier list and
        # do not appear as exp.Column, so check them explicitly first.
        if isinstance(expression, exp.Insert) and isinstance(expression.this, exp.Schema):
            for ident in expression.this.args.get("expressions") or []:
                col_name = (getattr(ident, "name", "") or "").lower()
                if not col_name:
                    continue
                if col_name in self.context.sensitive_columns:
                    raise GuardrailViolation(
                        "sensitive_column", "The query references a protected field."
                    )
                if col_name not in self.context.allowed_columns:
                    raise GuardrailViolation(
                        "column_not_allowed",
                        "The query references a field that is not available.",
                    )

        referenced_columns: list[str] = []
        for column in expression.find_all(exp.Column):
            if isinstance(column.this, exp.Star):
                continue
            name = (column.name or "").lower()
            if not name:
                continue
            if name in self.context.sensitive_columns and name not in output_aliases:
                raise GuardrailViolation(
                    "sensitive_column", "The query references a protected field."
                )
            if (
                name not in self.context.allowed_columns
                and name not in output_aliases
                and name not in cte_names
            ):
                raise GuardrailViolation(
                    "column_not_allowed", "The query references a field that is not available."
                )
            if name not in referenced_columns:
                referenced_columns.append(name)

        for func in expression.find_all(exp.Func):
            func_name = (
                func.name.lower()
                if isinstance(func, exp.Anonymous) and func.name
                else (func.sql_name() or "").lower()
            )
            if not func_name:
                continue
            if func_name in FORBIDDEN_FUNCTIONS or func_name.startswith(_FORBIDDEN_PREFIXES):
                raise GuardrailViolation(
                    "forbidden_function", "The query uses a function that is not permitted."
                )

        placeholders: list[str] = []
        for placeholder in expression.find_all(exp.Placeholder):
            name = (placeholder.name or "").lower()
            if not name:
                raise GuardrailViolation("invalid_parameter", "The query contains an invalid parameter.")
            if name not in params:
                raise GuardrailViolation(
                    "missing_parameter", "The query is missing a required parameter value."
                )
            if name not in placeholders:
                placeholders.append(name)
        if len(params) > MAX_PARAMETERS:
            raise GuardrailViolation("too_many_parameters", "Too many parameter values were supplied.")
        for key, value in params.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key or ""):
                raise GuardrailViolation("invalid_parameter", "A parameter name is invalid.")
            if isinstance(value, str) and len(value) > MAX_PARAM_VALUE_LENGTH:
                raise GuardrailViolation("parameter_too_long", "A parameter value is too long.")

        executed_sql = expression.sql(dialect="postgres")
        # Read queries keep the bounded wrapper; writes are executed exactly
        # as generated (they are single, allowlisted, parameter-bound
        # statements and carry their own RETURNING row when present).
        wrapped_sql = executed_sql
        if not is_write:
            wrapped_sql = (
                f'SELECT * FROM ({executed_sql}) AS "__ttq_limited" '
                f"LIMIT {self.max_rows + 1}"
            )

        return GuardrailDecision(
            allowed=True,
            rule="allowed",
            message="The query passed all guardrails.",
            executed_sql=executed_sql,
            wrapped_sql=wrapped_sql,
            referenced_tables=referenced_tables,
            referenced_columns=referenced_columns,
            placeholders=placeholders,
            operation=operation,
            write_table=referenced_tables[0] if is_write and referenced_tables else None,
        )

    # ------------------------------------------------------------ write shape
    def _validate_write_shape(
        self, expression: Any, operation: str, write_target: Any
    ) -> None:
        """Restrict admin writes to one allowlisted table and one statement.

        INSERT must name explicit columns (no ``INSERT ... SELECT`` from
        other tables). UPDATE/DELETE must carry a WHERE clause so a stray
        generation cannot rewrite or wipe a whole table.
        """
        tables = [t for t in expression.find_all(exp.Table)]
        named = [t for t in tables if (t.name or "").lower()]
        if not named:
            raise GuardrailViolation(
                "table_not_allowed", "The query references a table that is not available."
            )
        if operation == "insert":
            # sqlglot wraps the INSERT target in a Schema node:
            # Schema(this=Table, expressions=[Identifier, ...]) when the
            # column list is present.
            target_table: Any = None
            target_columns: list[str] = []
            if isinstance(write_target, exp.Schema):
                target_table = write_target.this
                target_columns = [
                    c.name for c in (write_target.args.get("expressions") or [])
                ]
            elif isinstance(write_target, exp.Table):
                target_table = write_target
            if target_table is not None and not target_columns:
                raise GuardrailViolation(
                    "write_columns_required",
                    "INSERT statements must list the target columns explicitly.",
                )
            if any(True for _ in expression.find_all(exp.Select)):
                raise GuardrailViolation(
                    "write_operation",
                    "INSERT statements must use VALUES, not a SELECT.",
                )
            target_name = (
                (target_table.name or "").lower()
                if isinstance(target_table, exp.Table)
                else ""
            )
            for extra in named:
                if (extra.name or "").lower() != target_name:
                    # A second, different table (e.g. INSERT ... SELECT FROM)
                    # is not allowed in an admin write.
                    raise GuardrailViolation(
                        "write_operation",
                        "A write may reference only its target table.",
                    )
        if operation in {"update", "delete"}:
            if expression.args.get("where") is None:
                raise GuardrailViolation(
                    "write_requires_where",
                    "UPDATE and DELETE statements must include a WHERE clause.",
                )
