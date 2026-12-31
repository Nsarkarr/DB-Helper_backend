from __future__ import annotations

import asyncio
import logging
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .config import Settings
from .errors import DatabaseUnavailableError, QueryExecutionError
from .runtime_config import RuntimeConfigStore

logger = logging.getLogger(__name__)

# Application tables live in their own schema inside the *application*
# database (APP_DATABASE_URL). The identifiers below are fixed literals from
# this module — they are never built from user input.
APP_SCHEMA_DDL = """
CREATE SCHEMA IF NOT EXISTS ttq_app;
CREATE TABLE IF NOT EXISTS ttq_app.users (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username   TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role       TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    is_active  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ttq_app.hidden_columns (
    dataset     TEXT NOT NULL,
    table_name  TEXT NOT NULL,
    column_name TEXT NOT NULL,
    PRIMARY KEY (dataset, table_name, column_name)
);
"""


def _prepare_params(params: dict[str, Any] | None) -> dict[str, Any] | None:
    if not params:
        return None
    prepared: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, dict):
            import json

            prepared[key] = json.dumps(value)
        elif isinstance(value, list):
            prepared[key] = value
        elif isinstance(value, bool) or value is None or isinstance(value, (str, int, float)):
            prepared[key] = value
        else:
            prepared[key] = str(value)
    return prepared


class _PoolHolder:
    """One lazily-opened async pool with an optional admin-managed swap."""

    def __init__(self, settings: Settings, name: str) -> None:
        self.settings = settings
        self.name = name
        self._pool: AsyncConnectionPool | None = None
        self._url: str | None = None
        self._lock = asyncio.Lock()

    def _make_pool(self, url: str) -> AsyncConnectionPool:
        return AsyncConnectionPool(
            conninfo=url,
            min_size=self.settings.db_pool_min_size,
            max_size=self.settings.db_pool_max_size,
            open=False,
            timeout=self.settings.db_connect_timeout_seconds,
            kwargs={
                "autocommit": True,
                "connect_timeout": self.settings.db_connect_timeout_seconds,
                "application_name": f"nl2sql-service-{self.name}",
            },
            name=f"nl2sql-{self.name}-pool",
        )

    async def connect(self, url: str) -> None:
        self._url = url
        self._pool = self._make_pool(url)
        await self._pool.open(wait=False)
        try:
            await self._pool.wait(timeout=self.settings.db_connect_timeout_seconds)
            logger.info("%s database pool connected", self.name.capitalize())
        except Exception as exc:  # noqa: BLE001 - service starts degraded
            logger.warning("%s database not ready at startup: %s", self.name.capitalize(), exc)

    async def close(self) -> None:
        if self._pool is not None and not self._pool.closed:
            try:
                await self._pool.close()
            except Exception:  # noqa: BLE001
                logger.debug("%s pool close failed", self.name.capitalize(), exc_info=True)
        self._pool = None

    @property
    def pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise DatabaseUnavailableError("Connection pool is not initialised")
        return self._pool

    @property
    def current_url(self) -> str | None:
        return self._url

    @property
    def is_open(self) -> bool:
        return self._pool is not None and not self._pool.closed

    async def reconnect(self, new_url: str) -> None:
        """Swap to ``new_url``; raises (keeping the old pool) on failure."""
        async with self._lock:
            old_pool = self._pool
            new_pool = self._make_pool(new_url)
            await new_pool.open(wait=False)
            try:
                await new_pool.wait(timeout=self.settings.db_connect_timeout_seconds)
                async with new_pool.connection() as conn:
                    await conn.execute("SELECT 1")
            except Exception:
                try:
                    await new_pool.close()
                except Exception:  # noqa: BLE001
                    pass
                raise
            self._pool = new_pool
            self._url = new_url
            if old_pool is not None and not old_pool.closed:
                try:
                    await old_pool.close()
                except Exception:  # noqa: BLE001
                    logger.debug("Old %s pool close failed after reconnect", self.name, exc_info=True)
            logger.info("%s database pool reconnected to the configured database", self.name.capitalize())

    async def execute_raw(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        bound = _prepare_params(params)
        timeout = int(timeout_ms or self.settings.db_statement_timeout_ms)
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cursor:
                    await cursor.execute(f"SET LOCAL statement_timeout = {max(1, timeout)}")
                    await cursor.execute(sql, bound, prepare=False)
                    if cursor.description is None:
                        return []
                    return [dict(row) for row in await cursor.fetchall()]
        except psycopg.OperationalError as exc:
            raise DatabaseUnavailableError(f"Database connection lost: {exc}") from exc
        except psycopg.Error as exc:
            raise QueryExecutionError(f"PostgreSQL error: {exc}") from exc

    async def fetchone(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        rows = await self.execute_raw(sql, params)
        return rows[0] if rows else None

    async def health(self) -> tuple[bool, str, float]:
        started = asyncio.get_running_loop().time()
        try:
            async with asyncio.timeout(self.settings.db_connect_timeout_seconds + 2):
                async with self.pool.connection() as conn:
                    cursor = await conn.execute("SELECT 1")
                    await cursor.fetchone()
            elapsed = (asyncio.get_running_loop().time() - started) * 1000
            return True, "PostgreSQL connection is healthy.", elapsed
        except Exception as exc:  # noqa: BLE001 - health endpoint must not raise
            elapsed = (asyncio.get_running_loop().time() - started) * 1000
            return False, f"PostgreSQL connection failed: {exc.__class__.__name__}", elapsed


class AppDatabase:
    """Application database: users and hidden-column restrictions.

    Targeted by ``APP_DATABASE_URL`` (fixed at deployment). When that setting
    is empty this store borrows the data pool so single-database deployments
    keep working unchanged.
    """

    def __init__(self, settings: Settings, runtime_config: RuntimeConfigStore) -> None:
        self.settings = settings
        self.runtime_config = runtime_config
        self._holder = _PoolHolder(settings, "app")
        self._standalone: bool = bool(settings.app_database_url.strip())

    # --------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        if self._standalone:
            await self._holder.connect(self.settings.app_database_url)
        else:
            logger.info("APP_DATABASE_URL unset; application tables use the data database")

    async def close(self) -> None:
        if self._standalone:
            await self._holder.close()

    @property
    def pool(self) -> AsyncConnectionPool:
        return self._holder.pool

    @property
    def is_standalone(self) -> bool:
        return self._standalone

    async def health(self) -> tuple[bool, str, float]:
        if not self._standalone:
            return True, "Application tables share the data database.", 0.0
        return await self._holder.health()

    def _execute(self, data_holder: _PoolHolder | None = None):
        holder = self._holder if self._standalone else data_holder
        if holder is None:
            raise DatabaseUnavailableError("Application database is not initialised")
        return holder

    # ------------------------------------------------------------ app schema
    async def ensure_app_schema(self, data_holder: _PoolHolder | None = None) -> None:
        """Create the ttq_app schema/tables if the role is allowed to."""
        try:
            await self._execute(data_holder).execute_raw(APP_SCHEMA_DDL)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not ensure application schema: %s", exc)

    # ------------------------------------------------------------- execution
    # Every method takes the data holder so the single-DB fallback can borrow
    # it. DatabaseManager passes its own holder through.
    async def execute_raw(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        data_holder: _PoolHolder | None = None,
        timeout_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        return await self._execute(data_holder).execute_raw(sql, params, timeout_ms=timeout_ms)

    async def fetchone(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        data_holder: _PoolHolder | None = None,
    ) -> dict[str, Any] | None:
        rows = await self.execute_raw(sql, params, data_holder=data_holder)
        return rows[0] if rows else None

    async def find_user(
        self, username: str, *, data_holder: _PoolHolder | None = None
    ) -> dict[str, Any] | None:
        return await self.fetchone(
            "SELECT id, username, password_hash, role, is_active "
            "FROM ttq_app.users WHERE username = %(username)s",
            {"username": username},
            data_holder=data_holder,
        )

    async def list_users(
        self, *, data_holder: _PoolHolder | None = None
    ) -> list[dict[str, Any]]:
        return await self.execute_raw(
            "SELECT id, username, role, is_active, created_at, updated_at "
            "FROM ttq_app.users ORDER BY id",
            data_holder=data_holder,
        )

    async def count_users(self, *, data_holder: _PoolHolder | None = None) -> int:
        row = await self.fetchone(
            "SELECT COUNT(*) AS n FROM ttq_app.users", data_holder=data_holder
        )
        return int(row["n"]) if row else 0

    async def count_active_admins(self, *, data_holder: _PoolHolder | None = None) -> int:
        row = await self.fetchone(
            "SELECT COUNT(*) AS n FROM ttq_app.users "
            "WHERE role = 'admin' AND is_active = TRUE",
            data_holder=data_holder,
        )
        return int(row["n"]) if row else 0

    async def insert_user(
        self,
        username: str,
        password_hash: str,
        role: str,
        *,
        data_holder: _PoolHolder | None = None,
    ) -> dict[str, Any]:
        return await self.execute_raw(
            "INSERT INTO ttq_app.users (username, password_hash, role) "
            "VALUES (%(username)s, %(password_hash)s, %(role)s) "
            "RETURNING id, username, role, is_active, created_at, updated_at",
            {"username": username, "password_hash": password_hash, "role": role},
            data_holder=data_holder,
        )

    async def update_user(
        self,
        user_id: int,
        *,
        password_hash: str | None = None,
        role: str | None = None,
        is_active: bool | None = None,
        data_holder: _PoolHolder | None = None,
    ) -> dict[str, Any] | None:
        assignments: list[str] = []
        params: dict[str, Any] = {"id": user_id}
        if password_hash is not None:
            assignments.append("password_hash = %(password_hash)s")
            params["password_hash"] = password_hash
        if role is not None:
            assignments.append("role = %(role)s")
            params["role"] = role
        if is_active is not None:
            assignments.append("is_active = %(is_active)s")
            params["is_active"] = is_active
        if not assignments:
            assignments.append("updated_at = updated_at")
        rows = await self.execute_raw(
            "UPDATE ttq_app.users SET " + ", ".join(assignments) +
            ", updated_at = now() WHERE id = %(id)s "
            "RETURNING id, username, role, is_active, created_at, updated_at",
            params,
            data_holder=data_holder,
        )
        return rows[0] if rows else None

    async def get_user_by_id(
        self, user_id: int, *, data_holder: _PoolHolder | None = None
    ) -> dict[str, Any] | None:
        return await self.fetchone(
            "SELECT id, username, password_hash, role, is_active "
            "FROM ttq_app.users WHERE id = %(id)s",
            {"id": user_id},
            data_holder=data_holder,
        )

    async def delete_user(
        self, user_id: int, *, data_holder: _PoolHolder | None = None
    ) -> bool:
        rows = await self.execute_raw(
            "DELETE FROM ttq_app.users WHERE id = %(id)s RETURNING id",
            {"id": user_id},
            data_holder=data_holder,
        )
        return bool(rows)

    # --------------------------------------------------------- hidden columns
    async def list_hidden_columns(
        self, *, data_holder: _PoolHolder | None = None
    ) -> list[dict[str, Any]]:
        return await self.execute_raw(
            "SELECT dataset, table_name, column_name FROM ttq_app.hidden_columns "
            "ORDER BY dataset, table_name, column_name",
            data_holder=data_holder,
        )

    async def insert_hidden_column(
        self,
        dataset: str,
        table: str,
        column: str,
        *,
        data_holder: _PoolHolder | None = None,
    ) -> None:
        await self.execute_raw(
            "INSERT INTO ttq_app.hidden_columns (dataset, table_name, column_name) "
            "VALUES (%(dataset)s, %(table)s, %(column)s) "
            "ON CONFLICT (dataset, table_name, column_name) DO NOTHING",
            {"dataset": dataset, "table": table, "column": column},
            data_holder=data_holder,
        )

    async def delete_hidden_column(
        self,
        dataset: str,
        table: str,
        column: str,
        *,
        data_holder: _PoolHolder | None = None,
    ) -> bool:
        rows = await self.execute_raw(
            "DELETE FROM ttq_app.hidden_columns "
            "WHERE dataset = %(dataset)s AND table_name = %(table)s "
            "AND column_name = %(column)s RETURNING dataset",
            {"dataset": dataset, "table": table, "column": column},
            data_holder=data_holder,
        )
        return bool(rows)


class DataDatabase:
    """Data database: the admin-configured user data.

    Introspection, read-only NL queries, and administrator write statements
    all run here. The URL comes from the runtime config (admin UI override
    wins over ``DATABASE_URL``) and can be swapped without touching the
    application database.
    """

    def __init__(self, settings: Settings, runtime_config: RuntimeConfigStore) -> None:
        self.settings = settings
        self.runtime_config = runtime_config
        self.holder = _PoolHolder(settings, "data")

    async def connect(self) -> None:
        await self.holder.connect(self.runtime_config.effective_database_url())

    async def close(self) -> None:
        await self.holder.close()

    async def reconnect(self, new_url: str) -> None:
        await self.holder.reconnect(new_url)

    @property
    def pool(self) -> AsyncConnectionPool:
        return self.holder.pool

    @property
    def current_url(self) -> str | None:
        return self.holder.current_url

    async def health(self) -> tuple[bool, str, float]:
        return await self.holder.health()

    async def execute_raw(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        return await self.holder.execute_raw(sql, params, timeout_ms=timeout_ms)


class DatabaseManager:
    """Facade kept for existing call sites.

    Delegates application-table work to :class:`AppDatabase` (borrowing the
    data pool when ``APP_DATABASE_URL`` is unset) and NL write execution to
    :class:`DataDatabase`. New code should prefer the two stores directly.
    """

    def __init__(
        self,
        settings: Settings,
        runtime_config: RuntimeConfigStore,
        app_database: AppDatabase | None = None,
        data_database: DataDatabase | None = None,
    ) -> None:
        self.settings = settings
        self.runtime_config = runtime_config
        self.app_database = app_database or AppDatabase(settings, runtime_config)
        self.data_database = data_database or DataDatabase(settings, runtime_config)
        self._lock = asyncio.Lock()

    # ---------------------------------------------------------------- stores
    @property
    def app_pool(self) -> AsyncConnectionPool:
        return self.app_database.pool

    @property
    def data_pool(self) -> AsyncConnectionPool:
        return self.data_database.pool

    @property
    def pool(self) -> AsyncConnectionPool:
        """Backwards-compatible alias: the data pool."""
        return self.data_database.pool

    @property
    def current_url(self) -> str | None:
        return self.data_database.current_url

    # --------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        await self.data_database.connect()
        await self.app_database.connect()

    async def close(self) -> None:
        await self.app_database.close()
        await self.data_database.close()

    async def reconnect(self, new_url: str) -> None:
        """Swap ONLY the data pool; application data is untouched."""
        await self.data_database.reconnect(new_url)

    async def ensure_app_schema(self) -> None:
        await self.app_database.ensure_app_schema(data_holder=self.data_database.holder)

    # ------------------------------------------------------------- execution
    async def execute_raw(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one admin NL write statement against the DATA database."""
        return await self.data_database.execute_raw(sql, params, timeout_ms=timeout_ms)

    # ------------------------------------------------- application delegates
    async def find_user(self, username: str) -> dict[str, Any] | None:
        return await self.app_database.find_user(
            username, data_holder=self.data_database.holder
        )

    async def list_users(self) -> list[dict[str, Any]]:
        return await self.app_database.list_users(data_holder=self.data_database.holder)

    async def count_users(self) -> int:
        return await self.app_database.count_users(data_holder=self.data_database.holder)

    async def count_active_admins(self) -> int:
        return await self.app_database.count_active_admins(
            data_holder=self.data_database.holder
        )

    async def insert_user(self, username: str, password_hash: str, role: str) -> dict[str, Any]:
        return await self.app_database.insert_user(
            username, password_hash, role, data_holder=self.data_database.holder
        )

    async def update_user(
        self,
        user_id: int,
        *,
        password_hash: str | None = None,
        role: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        return await self.app_database.update_user(
            user_id,
            password_hash=password_hash,
            role=role,
            is_active=is_active,
            data_holder=self.data_database.holder,
        )

    async def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        return await self.app_database.get_user_by_id(
            user_id, data_holder=self.data_database.holder
        )

    async def delete_user(self, user_id: int) -> bool:
        return await self.app_database.delete_user(
            user_id, data_holder=self.data_database.holder
        )

    async def list_hidden_columns(self) -> list[dict[str, Any]]:
        return await self.app_database.list_hidden_columns(
            data_holder=self.data_database.holder
        )

    async def insert_hidden_column(self, dataset: str, table: str, column: str) -> None:
        await self.app_database.insert_hidden_column(
            dataset, table, column, data_holder=self.data_database.holder
        )

    async def delete_hidden_column(self, dataset: str, table: str, column: str) -> bool:
        return await self.app_database.delete_hidden_column(
            dataset, table, column, data_holder=self.data_database.holder
        )
