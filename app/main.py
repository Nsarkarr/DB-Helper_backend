from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .audit import AuditLogger
from .auth import AuthContext, require_auth
from .callbacks import send_callback, validate_callback_url
from .config import Settings, get_settings
from .db import Database
from .errors import ServiceError
from .evaluator import Evaluator
from .generator import SqlGenerator
from .llm import LLMClient, build_llm
from .models import (
    BlockedInfo,
    ErrorInfo,
    HealthComponent,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RefreshResponse,
    ResponseMetadata,
    SchemaResponse,
)
from .schema import SchemaManager
from .service import QueryService
from .sessions import SessionStore

logger = logging.getLogger(__name__)

API_DESCRIPTION = """
A local-LLM service that turns plain-English questions into safe, read-only
PostgreSQL queries. Every request runs through input validation, code-enforced
guardrails, a read-only database transaction, result evaluation, and a
consistent JSON response contract.

### Authentication
Send an API key as either:
- `Authorization: Bearer <key>`
- `X-API-Key: <key>`

All `/v1/*` endpoints require authentication. `/health` is public.

### Status values
| status | meaning |
| --- | --- |
| `success` | A validated result is returned. |
| `clarification_needed` | The question is ambiguous or cannot be answered from the allowlisted schema. |
| `blocked` | A guardrail rejected the request. See `blocked.rule`. |
| `error` | The request failed. See `error.code`. |
| `accepted` | A callback request was accepted (HTTP 202). |

Generated SQL is only included when `include_sql` is true.
"""


def create_app(
    settings: Settings | None = None,
    *,
    llm_override: LLMClient | None = None,
    database_override: Database | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)

    database = database_override or Database(settings)
    llm = llm_override or build_llm(settings)
    schema_manager = SchemaManager(settings, database)
    sessions = SessionStore(settings)
    audit = AuditLogger(settings)
    generator = SqlGenerator(settings, llm, schema_manager)
    evaluator = Evaluator(settings, llm)
    service = QueryService(
        settings=settings,
        database=database,
        schema_manager=schema_manager,
        llm=llm,
        generator=generator,
        evaluator=evaluator,
        sessions=sessions,
        audit=audit,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await database.connect()
        try:
            await schema_manager.refresh_all()
            logger.info(
                "Loaded %s dataset(s) with %s table(s)",
                len(schema_manager.config.datasets),
                sum(len(dataset.tables) for dataset in schema_manager._snapshots.values()),
            )
        except Exception:  # noqa: BLE001 - start degraded, retry on schedule
            logger.exception("Initial schema load failed")
        schema_manager.start_refresh_loop()
        try:
            yield
        finally:
            await schema_manager.stop_refresh_loop()
            await llm.close()
            if database._pool is not None and not database._pool.closed:
                await database.pool.close()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=API_DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        openapi_tags=[
            {"name": "Query", "description": "Ask natural-language questions."},
            {"name": "Schema", "description": "Inspect the allowlisted schema."},
            {"name": "Health", "description": "Service, database and model health."},
            {"name": "Session", "description": "Conversation context management."},
        ],
    )
    app.state.settings = settings
    app.state.database = database
    app.state.llm = llm
    app.state.schema_manager = schema_manager
    app.state.sessions = sessions
    app.state.audit = audit
    app.state.service = service

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "X-API-Key", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
            max_age=600,
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:24]}"
        request.state.request_id = request_id
        request.state.started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    # ------------------------------------------------------------------ health
    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Health check",
        description="Reports the status of the service, PostgreSQL and the local LLM.",
    )
    async def health() -> HealthResponse:
        db_ok, db_detail, db_latency = await database.health()
        llm_ok, llm_detail, llm_latency = await llm.health()
        snapshots = len(schema_manager._snapshots)
        schema_ok = snapshots > 0
        service_detail = (
            f"Schema loaded for {snapshots} dataset(s)." if schema_ok else "Schema not loaded."
        )
        overall = "ok" if db_ok and llm_ok and schema_ok else "degraded"
        if not db_ok and not llm_ok:
            overall = "down"
        return HealthResponse(
            status=overall,
            service=HealthComponent(
                status="ok" if schema_ok else "degraded", detail=service_detail
            ),
            database=HealthComponent(
                status="ok" if db_ok else "down", detail=db_detail, latency_ms=round(db_latency, 2)
            ),
            llm=HealthComponent(
                status="ok" if llm_ok else "down", detail=llm_detail, latency_ms=round(llm_latency, 2)
            ),
            model=llm.model,
            provider=llm.provider,
            version=__version__,
            timestamp=datetime.now(timezone.utc),
        )

    # ------------------------------------------------------------------- query
    @app.post(
        "/v1/query",
        response_model=QueryResponse,
        tags=["Query"],
        summary="Convert a natural-language question to SQL and execute it",
        responses={
            200: {"description": "Success or clarification response"},
            202: {"description": "Accepted for asynchronous callback delivery"},
            400: {"description": "Blocked by a guardrail or invalid question"},
            401: {"description": "Missing or invalid API key"},
            404: {"description": "Unknown dataset"},
            422: {"description": "Evaluation failed or invalid request body"},
            503: {"description": "LLM or database unavailable"},
            504: {"description": "Query timed out"},
        },
    )
    async def query(
        body: QueryRequest,
        request: Request,
        background_tasks: BackgroundTasks,
        auth: AuthContext = Depends(require_auth),
    ):
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:24]}")

        if body.callback_url:
            await validate_callback_url(body.callback_url, settings)
            if not body.session_id:
                body = body.model_copy(update={"session_id": sessions.new_id()})
            accepted = QueryResponse(
                status="accepted",
                request_id=request_id,
                session_id=body.session_id,
                question=body.question,
                answer_summary="The query was accepted and will be delivered to the callback URL.",
                metadata=ResponseMetadata(
                    request_id=request_id,
                    executed_at=datetime.now(timezone.utc),
                    total_ms=0,
                    model=llm.model,
                    provider=llm.provider,
                    dataset=body.dataset or schema_manager.config.default_dataset,
                    format=body.format,
                    callback_url=body.callback_url,
                ),
            )
            background_tasks.add_task(
                _run_callback_query, service, body, auth, request_id, settings
            )
            return JSONResponse(accepted.model_dump(mode="json"), status_code=202)

        response, http_status = await service.process(body, auth, request_id)
        return JSONResponse(response.model_dump(mode="json"), status_code=http_status)

    # ------------------------------------------------------------------ schema
    @app.get(
        "/v1/schema",
        response_model=SchemaResponse,
        tags=["Schema"],
        summary="Inspect allowlisted tables and columns",
    )
    async def get_schema(auth: AuthContext = Depends(require_auth)) -> SchemaResponse:
        if not schema_manager._snapshots:
            from .errors import SchemaUnavailableError

            raise SchemaUnavailableError(
                "Schema snapshots are not loaded",
                public_message="The schema is temporarily unavailable.",
            )
        return schema_manager.public_schema()

    @app.post(
        "/v1/schema/refresh",
        response_model=RefreshResponse,
        tags=["Schema"],
        summary="Refresh schema snapshots on demand",
    )
    async def refresh_schema(auth: AuthContext = Depends(require_auth)) -> RefreshResponse:
        snapshots = await schema_manager.refresh_all()
        return RefreshResponse(
            datasets=sorted(snapshots),
            refreshed_at=datetime.now(timezone.utc),
        )

    # ----------------------------------------------------------------- session
    @app.delete(
        "/v1/session/{session_id}",
        tags=["Session"],
        summary="Clear a conversation session",
    )
    async def clear_session(
        session_id: str, auth: AuthContext = Depends(require_auth)
    ) -> dict[str, str]:
        await sessions.clear(session_id)
        return {"status": "ok", "session_id": session_id}

    # ------------------------------------------------------------------ errors
    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:24]}")
        status = "blocked" if exc.code == "blocked" else "error"
        blocked = (
            BlockedInfo(rule=getattr(exc, "rule", "blocked"), message=exc.public_message)
            if status == "blocked"
            else None
        )
        response = QueryResponse(
            status=status,
            request_id=request_id,
            question="",
            answer_summary=exc.public_message if status == "blocked" else "",
            blocked=blocked,
            error=(
                ErrorInfo(code=exc.code, message=exc.public_message, retryable=exc.retryable)
                if status == "error"
                else None
            ),
            metadata=ResponseMetadata(
                request_id=request_id,
                executed_at=datetime.now(timezone.utc),
                total_ms=0,
                dataset=None,
                format="rows",
            ),
        )
        headers = {"WWW-Authenticate": "Bearer"} if exc.http_status == 401 else None
        return JSONResponse(
            response.model_dump(mode="json"), status_code=exc.http_status, headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:24]}")
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = first.get("msg", "Invalid request body")
        response = QueryResponse(
            status="error",
            request_id=request_id,
            question="",
            error=ErrorInfo(
                code="invalid_request",
                message=f"{location}: {message}" if location else message,
            ),
            metadata=ResponseMetadata(
                request_id=request_id,
                executed_at=datetime.now(timezone.utc),
                total_ms=0,
                format="rows",
            ),
        )
        return JSONResponse(response.model_dump(mode="json"), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:24]}")
        if exc.status_code in {307, 308}:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        response = QueryResponse(
            status="error",
            request_id=request_id,
            question="",
            error=ErrorInfo(
                code="not_found" if exc.status_code == 404 else "http_error",
                message=str(exc.detail),
            ),
            metadata=ResponseMetadata(
                request_id=request_id,
                executed_at=datetime.now(timezone.utc),
                total_ms=0,
                format="rows",
            ),
        )
        return JSONResponse(
            response.model_dump(mode="json"),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:24]}")
        logger.exception("Unhandled request error", exc_info=exc)
        response = QueryResponse(
            status="error",
            request_id=request_id,
            question="",
            error=ErrorInfo(
                code="internal_error",
                message="An unexpected error occurred.",
                retryable=False,
            ),
            metadata=ResponseMetadata(
                request_id=request_id,
                executed_at=datetime.now(timezone.utc),
                total_ms=0,
                format="rows",
            ),
        )
        return JSONResponse(response.model_dump(mode="json"), status_code=500)

    return app


async def _run_callback_query(
    service: QueryService,
    body: QueryRequest,
    auth: AuthContext,
    request_id: str,
    settings: Settings,
) -> None:
    try:
        response, _ = await service.process(body, auth, request_id)
        response.metadata.callback_url = body.callback_url
        await send_callback(
            body.callback_url or "", response.model_dump(mode="json"), settings
        )
    except Exception:  # noqa: BLE001 - background task
        logger.exception("Callback query failed")


def configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    else:
        root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


app = create_app()
