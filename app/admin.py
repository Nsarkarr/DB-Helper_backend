from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request

from .audit import AuditLogger
from .auth import AuthContext, require_admin
from .database import DatabaseManager
from .errors import AdminConfigError, ConflictError
from .models import (
    AdminConfigResponse,
    DiscoveredSchema,
    HiddenColumnOut,
    HiddenColumnRequest,
    HiddenColumnsResponse,
    LoginRequest,
    LoginResponse,
    TestDatabaseRequest,
    TestDatabaseResponse,
    UpdateDatabaseUrlRequest,
    UpdateDatabaseUrlResponse,
    UserCreateRequest,
    UserOut,
    UserUpdateRequest,
    UsersResponse,
)
from .runtime_config import RuntimeConfigStore, mask_database_url
from .schema import SchemaManager
from .security import create_access_token, hash_password, verify_password, verify_password_dummy

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _user_out(row: dict) -> UserOut:
    return UserOut(
        id=int(row["id"]),
        username=str(row["username"]),
        role=str(row.get("role") or "user"),
        is_active=bool(row.get("is_active", True)),
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


def _hidden_out(row: dict) -> HiddenColumnOut:
    return HiddenColumnOut(
        dataset=str(row["dataset"]),
        table_name=str(row["table_name"]),
        column_name=str(row["column_name"]),
    )


def _audit(request: Request, auth: AuthContext, action: str, detail: str = "") -> None:
    audit: AuditLogger | None = getattr(request.app.state, "audit", None)
    if audit is None:
        return
    audit.record(
        request_id=getattr(request.state, "request_id", ""),
        client_id=auth.client_id or auth.username or "",
        question=f"admin:{action}" + (f" {detail}" if detail else ""),
        status="success",
        dataset="",
        guardrail_decision="not_applicable",
    )


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

def build_admin_router(
    *,
    database_manager: DatabaseManager,
    schema_manager: SchemaManager,
    runtime_config: RuntimeConfigStore,
) -> APIRouter:
    router = APIRouter(tags=["Admin"])

    # ------------------------------------------------------------------ auth
    @router.post("/v1/auth/login", response_model=LoginResponse, summary="Log in")
    async def login(body: LoginRequest, request: Request) -> LoginResponse:
        user = await database_manager.find_user(body.username)
        if user is None or not user.get("is_active", True):
            verify_password_dummy(body.password)
            from .errors import AuthenticationError

            raise AuthenticationError("Invalid username or password.")
        if not verify_password(body.password, str(user.get("password_hash") or "")):
            from .errors import AuthenticationError

            raise AuthenticationError("Invalid username or password.")
        role = str(user.get("role") or "user")
        token, expires_in = create_access_token(
            username=str(user["username"]),
            role=role,
            secret=runtime_config.jwt_secret,
            expiry_seconds=request.app.state.settings.jwt_expiry_seconds,
        )
        return LoginResponse(
            access_token=token,
            token_type="bearer",
            expires_in=expires_in,
            username=str(user["username"]),
            role=role,
        )

    # ----------------------------------------------------------------- users
    @router.get("/v1/admin/users", response_model=UsersResponse, summary="List users")
    async def list_users(auth: AuthContext = Depends(require_admin)) -> UsersResponse:
        rows = await database_manager.list_users()
        return UsersResponse(users=[_user_out(r) for r in rows])

    @router.post("/v1/admin/users", response_model=UserOut, status_code=201, summary="Create user")
    async def create_user(
        body: UserCreateRequest,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> UserOut:
        existing = await database_manager.find_user(body.username)
        if existing is not None:
            raise ConflictError(f"Username '{body.username}' already exists.")
        rows = await database_manager.insert_user(
            body.username, hash_password(body.password), body.role
        )
        _audit(request, auth, "user_create", body.username)
        created = rows[0] if rows else {"id": 0, "username": body.username, "role": body.role, "is_active": True}
        return _user_out(created)

    @router.patch("/v1/admin/users/{user_id}", response_model=UserOut, summary="Update user")
    async def update_user(
        user_id: int,
        body: UserUpdateRequest,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> UserOut:
        if body.role == "user":
            target = await _get_user_row(database_manager, user_id)
            if target is not None and str(target.get("role")) == "admin" and target.get("is_active", True):
                if await database_manager.count_active_admins() <= 1:
                    raise ConflictError("Cannot demote the last active administrator.")
        if body.is_active is False:
            target = await _get_user_row(database_manager, user_id)
            if target is not None and str(target.get("role")) == "admin" and target.get("is_active", True):
                if await database_manager.count_active_admins() <= 1:
                    raise ConflictError("Cannot deactivate the last active administrator.")
        updated = await database_manager.update_user(
            user_id,
            password_hash=hash_password(body.password) if body.password else None,
            role=body.role,
            is_active=body.is_active,
        )
        if updated is None:
            raise ConflictError("User not found.")
        _audit(request, auth, "user_update", str(user_id))
        return _user_out(updated)

    @router.delete("/v1/admin/users/{user_id}", summary="Delete user")
    async def delete_user(
        user_id: int,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> dict:
        target = await _get_user_row(database_manager, user_id)
        if target is None:
            raise ConflictError("User not found.")
        if str(target.get("role")) == "admin" and await database_manager.count_active_admins() <= 1:
            raise ConflictError("Cannot delete the last active administrator.")
        await database_manager.delete_user(user_id)
        _audit(request, auth, "user_delete", str(user_id))
        return {"status": "ok", "deleted_id": user_id}

    # ------------------------------------------------------------------- db
    @router.get("/v1/admin/config", response_model=AdminConfigResponse, summary="Admin config")
    async def get_config(
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> AdminConfigResponse:
        settings = request.app.state.settings
        app_standalone = bool(settings.app_database_url.strip())
        return AdminConfigResponse(
            database_url_masked=runtime_config.masked_database_url(),
            database_url_source="ui" if runtime_config.has_database_override else "env",
            admin_write_enabled=request_settings_admin_write(auth),
            app_database_url_masked=(
                mask_database_url(settings.app_database_url) if app_standalone else None
            ),
            app_database_source="env" if app_standalone else "shared",
        )

    @router.post("/v1/admin/database/test", response_model=TestDatabaseResponse, summary="Test DB URL")
    async def test_database(
        body: TestDatabaseRequest,
        auth: AuthContext = Depends(require_admin),
    ) -> TestDatabaseResponse:
        try:
            probe = await _probe_database_url(body.database_url)
        except Exception as exc:  # noqa: BLE001
            return TestDatabaseResponse(
                ok=False, detail=f"Could not connect: {exc.__class__.__name__}"
            )
        schemas = [
            _discovered_schema(entry, schema_manager)
            for entry in probe.get("schemas", [])
        ]
        active_ids = set(schema_manager._snapshots)
        for item in schemas:
            item.already_active = item.dataset_id in active_ids
        count = sum(s.table_count for s in schemas)
        detail = (
            f"Connected to '{probe.get('database_name')}'. "
            f"Found {len(schemas)} schema(s) with {count} table(s) — "
            "saving will auto-discover them as datasets."
        )
        return TestDatabaseResponse(
            ok=True,
            detail=detail,
            database_name=probe.get("database_name"),
            schemas=schemas,
        )

    @router.post(
        "/v1/admin/database/url",
        response_model=UpdateDatabaseUrlResponse,
        summary="Save DB URL and reconnect",
    )
    async def update_database_url(
        body: UpdateDatabaseUrlRequest,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> UpdateDatabaseUrlResponse:
        new_url = body.database_url.strip()
        # Probe first so a bad URL never becomes the persisted configuration.
        try:
            await _probe_database_url(new_url)
        except Exception as exc:  # noqa: BLE001
            raise AdminConfigError(
                f"Could not connect to the new database: {exc.__class__.__name__}"
            ) from exc
        previous = runtime_config.effective_database_url()
        runtime_config.set_database_url(new_url)
        try:
            # Only the DATA pool moves. The application database (users,
            # hidden columns) stays exactly where it is, so logins and
            # restrictions survive data-database swaps untouched.
            await database_manager.reconnect(new_url)
        except Exception as exc:  # noqa: BLE001
            # Persisted value points at an unusable database; restore the
            # previous one so a restart does not strand the service.
            if previous:
                runtime_config.set_database_url(previous)
            raise AdminConfigError(
                f"Could not reconnect to the new database: {exc.__class__.__name__}"
            ) from exc
        refreshed = []
        discovered: list[DiscoveredSchema] = []
        try:
            snapshots = await schema_manager.refresh_all()
            refreshed = sorted(snapshots)
            discovered = [
                DiscoveredSchema(
                    schema_name=snap.schema_name,
                    table_count=len(snap.tables),
                    dataset_id=snap.id,
                    already_active=True,
                )
                for snap in snapshots.values()
            ]
        except Exception:  # noqa: BLE001 - reconnect succeeded; schema WILL refresh
            logger.exception("Schema refresh after reconnect failed")
        _audit(request, auth, "database_url_update", mask_database_url(new_url))
        return UpdateDatabaseUrlResponse(
            database_url_masked=runtime_config.masked_database_url(),
            reconnected=True,
            datasets_refreshed=refreshed,
            discovered_schemas=discovered,
        )

    # ----------------------------------------------------------- hidden cols
    @router.get(
        "/v1/admin/hidden-columns",
        response_model=HiddenColumnsResponse,
        summary="List hidden (guardrail-restricted) fields",
    )
    async def list_hidden(auth: AuthContext = Depends(require_admin)) -> HiddenColumnsResponse:
        rows = await database_manager.list_hidden_columns()
        return HiddenColumnsResponse(items=[_hidden_out(r) for r in rows])

    @router.post(
        "/v1/admin/hidden-columns",
        response_model=HiddenColumnOut,
        status_code=201,
        summary="Hide a field from all queries",
    )
    async def add_hidden(
        body: HiddenColumnRequest,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> HiddenColumnOut:
        snapshot = schema_manager.get(body.dataset)
        table = snapshot.tables.get(body.table_name) or snapshot.tables.get(body.table_name.lower())
        if table is None:
            raise AdminConfigError(f"Table '{body.table_name}' is not in dataset '{body.dataset}'.")
        column = table.columns.get(body.column_name) or table.columns.get(body.column_name.lower())
        if column is None:
            raise AdminConfigError(
                f"Column '{body.column_name}' is not in table '{body.table_name}'."
            )
        await database_manager.insert_hidden_column(body.dataset, table.name, column.name)
        await schema_manager.refresh_all()
        _audit(request, auth, "hidden_column_add", f"{body.dataset}.{table.name}.{column.name}")
        return HiddenColumnOut(
            dataset=body.dataset, table_name=table.name, column_name=column.name
        )

    @router.delete(
        "/v1/admin/hidden-columns",
        summary="Unhide a field",
    )
    async def remove_hidden(
        body: HiddenColumnRequest,
        request: Request,
        auth: AuthContext = Depends(require_admin),
    ) -> dict:
        removed = await database_manager.delete_hidden_column(
            body.dataset, body.table_name, body.column_name
        )
        await schema_manager.refresh_all()
        _audit(
            request,
            auth,
            "hidden_column_remove",
            f"{body.dataset}.{body.table_name}.{body.column_name}",
        )
        return {"status": "ok", "removed": removed}

    return router


def request_settings_admin_write(auth: AuthContext) -> bool:
    return bool(auth.is_admin)


async def _get_user_row(manager: DatabaseManager, user_id: int) -> dict | None:
    # Reads go through the application database, never the data database —
    # the previous implementation queried the data pool, which is wrong now
    # that the two databases are separate.
    return await manager.get_user_by_id(user_id)


def _discovered_schema(entry: dict, schema_manager: SchemaManager) -> DiscoveredSchema:
    schema_name = str(entry["schema_name"])
    overlays = schema_manager._overlay_by_schema()
    overlay = overlays.get(schema_name.lower())
    dataset_id = schema_name
    if overlay is not None:
        for ds_id, ds in schema_manager.config.datasets.items():
            if ds is overlay:
                dataset_id = ds_id
                break
    return DiscoveredSchema(
        schema_name=schema_name,
        table_count=int(entry.get("table_count") or 0),
        dataset_id=dataset_id,
    )


async def _probe_database_url(url: str) -> dict:
    """Connect to ``url`` and discover its eligible schemas (read-only)."""
    import psycopg
    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(url, connect_timeout=5) as conn:
        cursor = await conn.execute("SELECT current_database() AS db")
        row = await cursor.fetchone()
        database_name = str(row[0]) if row else None
        async with conn.cursor(row_factory=dict_row) as schema_cursor:
            await schema_cursor.execute(
                """
                SELECT n.nspname AS schema_name,
                       count(c.oid) FILTER (WHERE c.relkind IN ('r', 'p')) AS table_count
                FROM pg_catalog.pg_namespace n
                LEFT JOIN pg_catalog.pg_class c ON c.relnamespace = n.oid
                WHERE n.nspname NOT LIKE 'pg\\_%'
                  AND n.nspname <> 'information_schema'
                  AND n.nspname <> 'ttq_app'
                GROUP BY n.nspname
                HAVING count(c.oid) FILTER (WHERE c.relkind IN ('r', 'p')) > 0
                ORDER BY n.nspname
                """
            )
            schemas = [dict(r) for r in await schema_cursor.fetchall()]
    return {"database_name": database_name, "schemas": schemas}


async def _seed_bootstrap(*, admin_manager: DatabaseManager, settings) -> None:
    try:
        if await admin_manager.count_users() == 0:
            await admin_manager.insert_user(
                settings.bootstrap_admin_username,
                hash_password(settings.bootstrap_admin_password),
                "admin",
            )
            logger.warning(
                "Seeded bootstrap administrator '%s' (change the password immediately)",
                settings.bootstrap_admin_username,
            )
    except Exception:  # noqa: BLE001 - degraded DBs must not crash startup
        logger.exception("Bootstrap user seeding failed")
