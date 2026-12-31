from __future__ import annotations

import asyncio
import base64
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row, tuple_row

from .config import Settings
from .database import DatabaseManager
from .errors import DatabaseUnavailableError, QueryExecutionError, QueryTimeoutError

logger = logging.getLogger(__name__)


@dataclass
class ResultColumn:
    name: str
    type_name: str
    type_oid: int


@dataclass
class ExecutionResult:
    columns: list[ResultColumn]
    rows: list[list[Any]]
    raw_row_count: int
    scanned_rows: int
    execution_ms: float
    truncated: bool
    warnings: list[str] = field(default_factory=list)


def serialize_value(value: Any) -> Any:
    """Convert psycopg values into stable, documented JSON primitives."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "base64:" + base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (int, str)):
        return value
    return str(value)


class Database:
    """Read-only query execution and schema introspection.

    Runs exclusively against the DATA database pool owned by
    :class:`~app.database.DatabaseManager` (reconnectable from the admin UI);
    this class only borrows it for reads. ``_type_map`` caches pg_type OIDs
    for display typing.
    """

    def __init__(
        self,
        settings: Settings,
        manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.manager = manager
        self._pool = None  # retained for backwards-compatible shape checks
        self._type_map: dict[int, str] = {}

    # ------------------------------------------------------------------ pool
    @property
    def pool(self):
        if self.manager is None:
            raise DatabaseUnavailableError("Connection pool is not initialised")
        return self.manager.pool

    async def _load_type_map(self) -> None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute("SELECT oid, typname FROM pg_catalog.pg_type")
            rows = await cursor.fetchall()
            self._type_map = {int(oid): str(name) for oid, name in rows}

    def _type_name(self, oid: int) -> str:
        name = self._type_map.get(oid)
        if not name:
            return "text"
        if name.startswith("_"):
            return f"{name[1:]}[]"
        return name

    # ------------------------------------------------------------------- health
    async def health(self) -> tuple[bool, str, float]:
        started = asyncio.get_running_loop().time()
        try:
            async with asyncio.timeout(self.settings.db_connect_timeout_seconds + 2):
                async with self.pool.connection() as conn:
                    cursor = await conn.execute("SELECT 1")
                    await cursor.fetchone()
                if not self._type_map:
                    await self._load_type_map()
            elapsed = (asyncio.get_running_loop().time() - started) * 1000
            return True, "PostgreSQL connection is healthy.", elapsed
        except Exception as exc:  # noqa: BLE001 - health endpoint must not raise
            elapsed = (asyncio.get_running_loop().time() - started) * 1000
            logger.warning("Database health check failed: %s", exc)
            return False, f"PostgreSQL connection failed: {exc.__class__.__name__}", elapsed

    # ------------------------------------------------------------- introspection
    async def list_hidden_columns(self) -> list[dict[str, Any]]:
        """Admin field restrictions, read from the application database."""
        if self.manager is None:
            return []
        return await self.manager.app_database.list_hidden_columns(
            data_holder=self.manager.data_database.holder
        )

    async def list_schemas(self) -> list[dict[str, Any]]:
        """All user schemas in the connected data database with table counts.

        System catalogs (pg_*), information_schema and the Querywise
        bookkeeping schema are excluded — they must never become NL datasets.
        """
        query = """
            SELECT n.nspname AS schema_name,
                   count(c.oid) FILTER (WHERE c.relkind IN ('r', 'p')) AS table_count
            FROM pg_catalog.pg_namespace n
            LEFT JOIN pg_catalog.pg_class c
              ON c.relnamespace = n.oid
            WHERE n.nspname NOT LIKE 'pg\\_%'
              AND n.nspname <> 'information_schema'
              AND n.nspname <> 'ttq_app'
            GROUP BY n.nspname
            HAVING count(c.oid) FILTER (WHERE c.relkind IN ('r', 'p')) > 0
            ORDER BY n.nspname
        """
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cursor:
                    await cursor.execute(query)
                    return list(await cursor.fetchall())
        except psycopg.OperationalError as exc:
            raise DatabaseUnavailableError(f"Schema listing failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise QueryExecutionError(
                f"Schema listing failed: {exc}", public_message="The schemas could not be read."
            ) from exc

    async def introspect_schema(self, schema_name: str) -> list[dict[str, Any]]:
        query = """
            SELECT
                c.relname AS table_name,
                a.attname AS column_name,
                pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
                NOT a.attnotnull AS nullable,
                pg_catalog.col_description(c.oid, a.attnum) AS comment,
                COALESCE(pk.is_primary_key, FALSE) AS is_primary_key,
                fk.foreign_key AS foreign_key,
                c.reltuples::bigint AS row_estimate
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_catalog.pg_attribute a
              ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
            LEFT JOIN LATERAL (
                SELECT TRUE AS is_primary_key
                FROM pg_catalog.pg_constraint con
                WHERE con.conrelid = c.oid
                  AND con.contype = 'p'
                  AND a.attnum = ANY (con.conkey)
                LIMIT 1
            ) pk ON TRUE
            LEFT JOIN LATERAL (
                SELECT fn.nspname || '.' || fa.attname AS foreign_key
                FROM pg_catalog.pg_constraint con
                JOIN pg_catalog.pg_class fc ON fc.oid = con.confrelid
                JOIN pg_catalog.pg_namespace fn ON fn.oid = fc.relnamespace
                JOIN pg_catalog.pg_attribute fa
                  ON fa.attrelid = con.confrelid
                  AND fa.attnum = con.confkey[array_position(con.conkey, a.attnum)]
                WHERE con.conrelid = c.oid
                  AND con.contype = 'f'
                  AND a.attnum = ANY (con.conkey)
                LIMIT 1
            ) fk ON TRUE
            WHERE n.nspname = %s
              AND c.relkind IN ('r', 'p')
            ORDER BY c.relname, a.attnum
        """
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cursor:
                    await cursor.execute(query, (schema_name,))
                    return list(await cursor.fetchall())
        except psycopg.OperationalError as exc:
            raise DatabaseUnavailableError(f"Schema introspection failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise QueryExecutionError(
                f"Schema introspection failed: {exc}", public_message="The schema could not be read."
            ) from exc

    # ---------------------------------------------------------------- execution
    async def execute_readonly(
        self,
        sql: str,
        params: dict[str, Any] | None,
        timeout_ms: int,
        max_rows: int,
    ) -> ExecutionResult:
        bound_params = _prepare_params(params)
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                return await self._execute_once(sql, bound_params, timeout_ms, max_rows)
            except (QueryTimeoutError, QueryExecutionError):
                raise
            except psycopg.OperationalError as exc:
                last_error = exc
                if attempt == 0:
                    logger.warning("Connection error during query, retrying once: %s", exc)
                    await asyncio.sleep(0.2)
                    continue
                raise DatabaseUnavailableError(f"Database connection lost: {exc}") from exc
            except Exception as exc:  # noqa: BLE001
                raise QueryExecutionError(f"Query execution failed: {exc}") from exc
        raise DatabaseUnavailableError(f"Database connection lost: {last_error}")

    async def _execute_once(
        self,
        sql: str,
        params: dict[str, Any] | None,
        timeout_ms: int,
        max_rows: int,
    ) -> ExecutionResult:
        started = asyncio.get_running_loop().time()
        try:
            async with self.pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute("SET TRANSACTION READ ONLY")
                    # The value is an integer from configuration, never user input.
                    await conn.execute(
                        f"SET LOCAL statement_timeout = {int(max(1, timeout_ms))}"
                    )
                    async with conn.cursor(row_factory=tuple_row) as cursor:
                        await cursor.execute(sql, params, prepare=False)
                        description = cursor.description or []
                        raw_rows = await cursor.fetchmany(max_rows + 1)
                    truncated = len(raw_rows) > max_rows
                    rows = raw_rows[:max_rows]
                    columns = [
                        ResultColumn(
                            name=column.name,
                            type_oid=column.type_code,
                            type_name=self._type_name(column.type_code),
                        )
                        for column in description
                    ]
            elapsed = (asyncio.get_running_loop().time() - started) * 1000
            return ExecutionResult(
                columns=columns,
                rows=[[serialize_value(value) for value in row] for row in rows],
                raw_row_count=len(rows),
                scanned_rows=len(raw_rows),
                execution_ms=elapsed,
                truncated=truncated,
            )
        except psycopg.errors.QueryCanceled as exc:
            raise QueryTimeoutError(f"Query cancelled after {timeout_ms} ms") from exc
        except psycopg.errors.ReadOnlySqlTransaction as exc:
            raise QueryExecutionError(
                "Query attempted a write in a read-only transaction",
                public_message="The query was rejected because it is not read-only.",
            ) from exc
        except psycopg.OperationalError:
            raise
        except psycopg.Error as exc:
            raise QueryExecutionError(f"PostgreSQL error: {exc}") from exc


def _prepare_params(params: dict[str, Any] | None) -> dict[str, Any] | None:
    if not params:
        return None
    prepared: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (dict, list)):
            import json

            prepared[key] = json.dumps(value)
        elif isinstance(value, (datetime, date, time, UUID, Decimal)):
            prepared[key] = str(value)
        else:
            prepared[key] = value
    return prepared
