from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .audit import AuditLogger
from .auth import AuthContext
from .config import Settings
from .database import DatabaseManager
from .db import Database, ExecutionResult, serialize_value
from .display import (
    DisplayColumn,
    build_display_columns,
    shape_chart,
    shape_rows,
    shape_table,
)
from .errors import (
    GuardrailViolation,
    InvalidQuestionError,
    LLMGenerationError,
    QueryExecutionError,
    ServiceError,
    UnknownDatasetError,
)
from .evaluator import ConsistencyChecker, EvaluationOutcome, Evaluator
from .generator import GeneratedSql, SqlGenerator
from .guardrails import GuardrailContext, GuardrailDecision, Guardrails
from .llm import LLMClient
from .models import (
    BlockedInfo,
    ClarificationInfo,
    ErrorInfo,
    Evaluation,
    QueryRequest,
    QueryResponse,
    ResponseMetadata,
)
from .schema import DatasetSnapshot, SchemaManager
from .sessions import SessionStore, Turn
from .summarizer import build_summary

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    execution: ExecutionResult
    generated: GeneratedSql
    decision: GuardrailDecision
    outcome: EvaluationOutcome
    display: list[DisplayColumn]
    dropped_indexes: list[int]
    data: list[dict[str, Any]]


@dataclass
class ProcessResult:
    response: QueryResponse
    http_status: int = 200
    question: str = ""
    dataset: str = ""
    generated_sql: str = ""
    guardrail_decision: str = "not_applicable"
    guardrail_rule: str = ""
    model: str = ""
    row_count: int | None = None
    execution_ms: float | None = None
    session_id: str | None = None
    extra_audit: dict[str, Any] = field(default_factory=dict)


def normalize_question(raw: str) -> str:
    if raw is None:
        raise InvalidQuestionError("Question is missing", public_message="Please enter a question.")
    cleaned = "".join(
        char
        for char in raw
        if char in {"\n", "\t"} or unicodedata.category(char)[0] != "C"
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise InvalidQuestionError("Question is empty", public_message="Please enter a question.")
    return cleaned


class QueryService:
    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        schema_manager: SchemaManager,
        llm: LLMClient,
        generator: SqlGenerator,
        evaluator: Evaluator,
        sessions: SessionStore,
        audit: AuditLogger,
        database_manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.schema_manager = schema_manager
        self.llm = llm
        self.generator = generator
        self.evaluator = evaluator
        self.sessions = sessions
        self.audit = audit
        self.database_manager = database_manager or database.manager

    async def process(
        self, request: QueryRequest, auth: AuthContext, request_id: str
    ) -> tuple[QueryResponse, int]:
        started = time.perf_counter()
        session_id = request.session_id or self.sessions.new_id()
        question = (request.question or "").strip()[: self.settings.max_question_length + 1]
        dataset_id = request.dataset or self.schema_manager.config.default_dataset
        result: ProcessResult | None = None

        try:
            result = await self._process(
                request=request,
                auth=auth,
                request_id=request_id,
                session_id=session_id,
                started=started,
            )
        except ServiceError as exc:
            result = self._error_result(
                exc=exc,
                question=question,
                request_id=request_id,
                session_id=session_id,
                dataset=dataset_id,
                started=started,
                response_format=request.format,
            )
        except Exception as exc:  # noqa: BLE001 - never leak a stack trace
            logger.exception("Unhandled query pipeline error")
            result = self._error_result(
                exc=ServiceError(f"Unhandled error: {exc.__class__.__name__}"),
                question=question,
                request_id=request_id,
                session_id=session_id,
                dataset=dataset_id,
                started=started,
                response_format=request.format,
            )

        total_ms = (time.perf_counter() - started) * 1000
        result.response.metadata.total_ms = round(total_ms, 2)

        response = result.response
        if response.status in {"success", "clarification_needed", "blocked", "error"}:
            summary_for_history = response.answer_summary or (
                response.clarification.message if response.clarification else ""
            ) or (response.error.message if response.error else "")
            await self.sessions.add_turn(
                session_id,
                Turn(
                    question=response.question,
                    summary=summary_for_history,
                    sql=result.generated_sql,
                    columns=[column.name for column in response.columns],
                ),
            )

        self.audit.record(
            request_id=request_id,
            client_id=auth.client_id,
            session_id=session_id,
            question=result.question or response.question,
            status=response.status,
            dataset=result.dataset or dataset_id,
            guardrail_decision=result.guardrail_decision,
            guardrail_rule=result.guardrail_rule,
            generated_sql=result.generated_sql,
            row_count=result.row_count,
            execution_ms=result.execution_ms,
            total_ms=total_ms,
            model=result.model,
            error_code=response.error.code if response.error else "",
            operation=result.extra_audit.get("operation", "read"),
            actor_role=getattr(auth, "role", "user"),
        )
        return response, result.http_status

    async def _process(
        self,
        *,
        request: QueryRequest,
        auth: AuthContext,
        request_id: str,
        session_id: str,
        started: float,
    ) -> ProcessResult:
        question = normalize_question(request.question)
        if len(question) > self.settings.max_question_length:
            raise InvalidQuestionError(
                "Question exceeds maximum length",
                public_message=(
                    f"The question is too long. The maximum is "
                    f"{self.settings.max_question_length} characters."
                ),
            )

        dataset_id = request.dataset or self.schema_manager.config.default_dataset
        # Validate against the LIVE snapshots so dynamically discovered
        # datasets (from an admin-connected database) resolve without any
        # schema.json edit. Static schema.json ids are snapshots too.
        if dataset_id not in self.schema_manager._snapshots:
            raise UnknownDatasetError(
                f"Unknown dataset {request.dataset}",
                public_message="The requested dataset is not configured.",
            )
        snapshot = self.schema_manager.get(dataset_id)
        history = await self.sessions.history(request.session_id)

        row_cap = min(request.max_rows or self.settings.max_rows, self.settings.max_rows)
        context = GuardrailContext(
            schema_name=snapshot.schema_name,
            allowed_tables={name.lower() for name in snapshot.allowed_table_names},
            allowed_columns={name.lower() for name in snapshot.allowed_column_names()},
            sensitive_columns={name.lower() for name in snapshot.sensitive_columns()},
        )
        # Only a logged-in administrator (never an API key) with the feature
        # enabled may reach the write path; everyone else stays read-only
        # in both the prompt and the guardrails.
        allow_writes = bool(auth.is_admin and self.settings.admin_write_enabled)
        guardrails = Guardrails(
            context,
            row_cap,
            allow_writes=allow_writes,
            app_schema_name=self.settings.app_schema_name,
        )

        candidates: list[Candidate] = []
        feedback: str | None = None
        max_evaluation_attempts = 2 if self.settings.evaluation_retry_on_fail else 1
        generated: GeneratedSql | None = None
        decision: GuardrailDecision | None = None

        for evaluation_attempt in range(max_evaluation_attempts):
            generated = await self.generator.generate(
                question=question,
                snapshot=snapshot,
                history=history,
                feedback=feedback,
                allow_writes=allow_writes,
            )

            if generated.refusal:
                # An administrator was explicitly told writes are permitted,
                # so a refusal here means the model ignored the write
                # policy. Retry once with a pointed reminder before
                # presenting the refusal as final.
                if allow_writes and evaluation_attempt + 1 < max_evaluation_attempts:
                    feedback = (
                        "WRITES ARE PERMITTED for this administrator. Your previous "
                        "response refused or produced no write statement. For this "
                        "request, produce exactly one guarded INSERT, UPDATE, or "
                        "DELETE against one allowlisted table (with the required "
                        "WHERE clause for UPDATE/DELETE and RETURNING *), or a "
                        "SELECT if that better answers the question."
                    )
                    continue
                message = generated.refusal or (
                    "This service only answers read-only questions about the available data."
                )
                return self._blocked_result(
                    question=question,
                    message=message,
                    rule="unsupported_request",
                    request_id=request_id,
                    session_id=session_id,
                    dataset=dataset_id,
                    started=started,
                    response_format=request.format,
                    generated=generated,
                )

            if generated.clarification:
                if candidates:
                    break
                return self._clarification_result(
                    question=question,
                    message=generated.clarification,
                    missing=generated.missing,
                    request_id=request_id,
                    session_id=session_id,
                    dataset=dataset_id,
                    started=started,
                    response_format=request.format,
                    generated=generated,
                )

            if not generated.sql:
                raise LLMGenerationError("No SQL was generated")

            decision = guardrails.validate(generated.sql, generated.params)
            if not decision.allowed:
                # The model sometimes emits slightly malformed SQL (e.g. an
                # UPDATE with a misplaced clause). Give it one correction
                # round with the guardrail reason before blocking, keeping
                # the same role rules — this never weakens enforcement.
                if evaluation_attempt + 1 < max_evaluation_attempts and decision.rule in {
                    "invalid_sql",
                    "write_requires_where",
                    "write_operation",
                    "column_not_allowed",
                    "table_not_allowed",
                }:
                    feedback = (
                        f"Your previous SQL was rejected by the guardrails ({decision.rule}): "
                        f"{decision.message} Produce one corrected statement that fixes "
                        "exactly this problem, keeping the user's intent."
                    )
                    continue
                if candidates:
                    break
                result = self._blocked_result(
                    question=question,
                    message=decision.message,
                    rule=decision.rule,
                    request_id=request_id,
                    session_id=session_id,
                    dataset=dataset_id,
                    started=started,
                    response_format=request.format,
                    generated=generated,
                )
                result.guardrail_decision = "blocked"
                result.guardrail_rule = decision.rule
                return result

            # Administrator writes skip evaluation and correction-retry
            # loops: a guarded write executes exactly once, as generated,
            # and the RETURNING rows are reported back to the admin.
            if decision.operation != "read":
                return await self._write_result(
                    question=question,
                    snapshot=snapshot,
                    history=history,
                    generated=generated,
                    decision=decision,
                    guardrails=guardrails,
                    request_id=request_id,
                    session_id=session_id,
                    dataset_id=dataset_id,
                    started=started,
                    response_format=request.format,
                    include_sql=request.include_sql,
                )

            execution, generated, decision = await self._execute_with_correction(
                question=question,
                snapshot=snapshot,
                history=history,
                generated=generated,
                decision=decision,
                guardrails=guardrails,
                allow_writes=allow_writes,
            )

            display, dropped = build_display_columns(
                execution, snapshot, decision.referenced_tables, generated.sql or ""
            )
            data = shape_rows(execution, display, dropped)
            filtered_execution = _without_sensitive(execution, dropped)
            outcome = await self.evaluator.evaluate(
                question=question,
                sql=generated.sql or "",
                result=filtered_execution,
                columns=filtered_execution.columns,
                rows=filtered_execution.rows,
            )

            candidate = Candidate(
                execution=execution,
                generated=generated,
                decision=decision,
                outcome=outcome,
                display=display,
                dropped_indexes=dropped,
                data=data,
            )
            candidates.append(candidate)

            if outcome.evaluation.status != "failed":
                break
            if evaluation_attempt + 1 >= max_evaluation_attempts:
                break
            feedback = outcome.regeneration_feedback or (
                "The previous query did not appear to answer the question. "
                "Re-check the requested fields, filters, grouping, and aggregates."
            )

        if not candidates:
            raise LLMGenerationError("No usable query was generated")

        def score(candidate: Candidate) -> int:
            return {
                "passed": 3,
                "uncertain": 2,
                "failed": 1,
                "skipped": 1,
            }.get(candidate.outcome.evaluation.status, 1)

        chosen = max(enumerate(candidates), key=lambda item: (score(item[1]), item[0]))[1]
        execution = chosen.execution
        generated = chosen.generated
        decision = chosen.decision
        evaluation = chosen.outcome.evaluation
        display = chosen.display

        if self.settings.consistency_check_enabled and evaluation.status != "failed":
            evaluation = await self._apply_consistency_check(
                question=question,
                snapshot=snapshot,
                history=history,
                guardrails=guardrails,
                candidate=chosen,
                evaluation=evaluation,
            )

        if evaluation.status == "failed" and self.settings.evaluation_failure_behavior == "fail":
            response = QueryResponse(
                status="error",
                request_id=request_id,
                session_id=session_id,
                question=question,
                answer_summary="The generated result could not be verified.",
                evaluation=evaluation,
                error=ErrorInfo(
                    code="evaluation_failed",
                    message=(
                        "The result could not be verified against the question. "
                        "Try rephrasing the question."
                    ),
                    retryable=True,
                ),
                metadata=self._metadata(
                    request_id=request_id,
                    dataset=dataset_id,
                    response_format=request.format,
                    started=started,
                    generated=generated,
                    decision=decision,
                    execution=execution,
                ),
            )
            return ProcessResult(
                response=response,
                http_status=422,
                question=question,
                dataset=dataset_id,
                generated_sql=generated.sql or "",
                guardrail_decision="allowed",
                guardrail_rule="",
                model=generated.model,
                row_count=execution.raw_row_count,
                execution_ms=execution.execution_ms,
                session_id=session_id,
            )

        summary = build_summary(
            question=question,
            columns=display,
            rows=chosen.data,
            row_count=execution.raw_row_count,
            truncated=execution.truncated,
        )
        if evaluation.status != "passed":
            summary = "Unverified result. " + summary

        response = QueryResponse(
            status="success",
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer_summary=summary,
            data=chosen.data,
            columns=[column.public() for column in display],
            row_count=execution.raw_row_count,
            truncated=execution.truncated,
            evaluation=evaluation,
            sql=generated.sql if request.include_sql else None,
            chart=shape_chart(display, chosen.data) if request.format == "chart" else None,
            table=shape_table(display, chosen.data) if request.format == "table" else None,
            metadata=self._metadata(
                request_id=request_id,
                dataset=dataset_id,
                response_format=request.format,
                started=started,
                generated=generated,
                decision=decision,
                execution=execution,
            ),
        )
        return ProcessResult(
            response=response,
            http_status=200,
            question=question,
            dataset=dataset_id,
            generated_sql=generated.sql or "",
            guardrail_decision="allowed",
            guardrail_rule="",
            model=generated.model,
            row_count=execution.raw_row_count,
            execution_ms=execution.execution_ms,
            session_id=session_id,
        )

    async def _execute_with_correction(
        self,
        *,
        question: str,
        snapshot: DatasetSnapshot,
        history: list[str],
        generated: GeneratedSql,
        decision: GuardrailDecision,
        guardrails: Guardrails,
        allow_writes: bool = False,
    ) -> tuple[ExecutionResult, GeneratedSql, GuardrailDecision]:
        corrections = 0
        while True:
            try:
                execution = await self.database.execute_readonly(
                    sql=decision.wrapped_sql or "",
                    params=generated.params,
                    timeout_ms=min(self.settings.query_timeout_ms, self.settings.db_statement_timeout_ms),
                    max_rows=guardrails.max_rows,
                )
                return execution, generated, decision
            except QueryExecutionError as exc:
                if corrections >= max(0, self.settings.sql_correction_retries):
                    raise
                corrections += 1
                logger.info("Correcting SQL after database error: %s", exc)
                corrected = await self.generator.correct(
                    question=question,
                    sql=generated.sql or "",
                    error_message=str(exc),
                    snapshot=snapshot,
                    history=history,
                    allow_writes=allow_writes,
                )
                if not corrected.sql or corrected.clarification or corrected.refusal:
                    raise exc
                corrected_decision = guardrails.validate(corrected.sql, corrected.params)
                if not corrected_decision.allowed:
                    raise GuardrailViolation(corrected_decision.rule, corrected_decision.message)
                generated = corrected
                decision = corrected_decision

    async def _write_result(
        self,
        *,
        question: str,
        snapshot: DatasetSnapshot,
        history: list[str],
        generated: GeneratedSql,
        decision: GuardrailDecision,
        guardrails: Guardrails,
        request_id: str,
        session_id: str,
        dataset_id: str,
        started: float,
        response_format: str,
        include_sql: bool,
    ) -> ProcessResult:
        """Execute one guarded administrator write exactly once.

        The statement already passed :class:`Guardrails` (allowlisted table,
        no sensitive/hidden columns, explicit INSERT columns, mandatory
        WHERE for UPDATE/DELETE, bound parameters). It runs through the
        pool in autocommit as a single atomic statement; ``RETURNING *``
        rows come back as the response data.
        """
        operation = decision.operation
        table = decision.write_table or ""
        logger.info("Administrator %s on table %s", operation, table)
        try:
            rows = await self.database_manager.execute_raw(
                decision.executed_sql or "",
                generated.params,
                timeout_ms=min(
                    self.settings.query_timeout_ms,
                    self.settings.db_statement_timeout_ms,
                ),
            )
        except QueryExecutionError as exc:
            # Surface the database refusal without a correction retry — a
            # write that failed once must never be silently re-executed.
            response = QueryResponse(
                status="error",
                request_id=request_id,
                session_id=session_id,
                question=question,
                answer_summary=f"The {operation} could not be completed.",
                error=ErrorInfo(
                    code="query_failed",
                    message=str(exc.public_message),
                    retryable=False,
                ),
                metadata=self._metadata(
                    request_id=request_id,
                    dataset=dataset_id,
                    response_format=response_format,
                    started=started,
                    generated=generated,
                    decision=decision,
                ),
            )
            return ProcessResult(
                response=response,
                http_status=exc.http_status,
                question=question,
                dataset=dataset_id,
                generated_sql=generated.sql or "",
                guardrail_decision="allowed",
                model=generated.model,
                session_id=session_id,
                extra_audit={"operation": operation},
            )

        data = [
            {str(k): _serialize_write_value(v) for k, v in row.items()} for row in rows
        ]
        affected = len(data)
        if operation == "insert":
            summary = f"Inserted {affected} row into {table}."
        elif operation == "update":
            summary = f"Updated {affected} row(s) in {table}."
        else:
            summary = f"Deleted {affected} row(s) from {table}."
        display, _dropped = _write_display(snapshot, table, rows)
        response = QueryResponse(
            status="success",
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer_summary=summary,
            data=data,
            columns=[column.public() for column in display],
            row_count=affected,
            truncated=False,
            evaluation=None,
            sql=generated.sql if include_sql else None,
            metadata=self._metadata(
                request_id=request_id,
                dataset=dataset_id,
                response_format=response_format,
                started=started,
                generated=generated,
                decision=decision,
            ),
        )
        return ProcessResult(
            response=response,
            http_status=200,
            question=question,
            dataset=dataset_id,
            generated_sql=generated.sql or "",
            guardrail_decision="allowed",
            model=generated.model,
            row_count=affected,
            execution_ms=None,
            session_id=session_id,
            extra_audit={"operation": operation},
        )

    async def _apply_consistency_check(
        self,
        *,
        question: str,
        snapshot: DatasetSnapshot,
        history: list[str],
        guardrails: Guardrails,
        candidate: Candidate,
        evaluation: Evaluation,
    ) -> Evaluation:
        from .models import EvaluationCheck

        try:
            second = await self.generator.generate(
                question=question, snapshot=snapshot, history=history
            )
            if not second.sql or second.clarification or second.refusal:
                return evaluation
            second_decision = guardrails.validate(second.sql, second.params)
            if not second_decision.allowed:
                return evaluation
            second_execution = await self.database.execute_readonly(
                sql=second_decision.wrapped_sql or "",
                params=second.params,
                timeout_ms=min(self.settings.query_timeout_ms, self.settings.db_statement_timeout_ms),
                max_rows=guardrails.max_rows,
            )
            check = ConsistencyChecker.compare(candidate.execution, second_execution)
        except Exception as exc:  # noqa: BLE001 - optional check
            logger.warning("Consistency check unavailable: %s", exc)
            evaluation.checks.append(
                EvaluationCheck(
                    name="consistency",
                    status="skipped",
                    detail="The consistency check could not be completed.",
                )
            )
            return evaluation

        evaluation.checks.append(check)
        if check.status == "fail":
            evaluation.status = "uncertain"
            evaluation.confidence = "low"
            evaluation.summary = (
                "Two independently generated queries disagreed; treat this result as low confidence."
            )
        return evaluation

    # ----------------------------------------------------------------- helpers
    def _metadata(
        self,
        *,
        request_id: str,
        dataset: str,
        response_format: str,
        started: float,
        generated: GeneratedSql | None = None,
        decision: GuardrailDecision | None = None,
        execution: ExecutionResult | None = None,
    ) -> ResponseMetadata:
        return ResponseMetadata(
            request_id=request_id,
            executed_at=datetime.now(timezone.utc),
            total_ms=round((time.perf_counter() - started) * 1000, 2),
            execution_ms=round(execution.execution_ms, 2) if execution else None,
            llm_ms=round(generated.latency_ms, 2) if generated else None,
            model=generated.model if generated and generated.model else self.llm.model,
            provider=self.llm.provider,
            dataset=dataset,
            generation_attempts=generated.attempts if generated else 0,
            schema_tables=decision.referenced_tables if decision else [],
            format=response_format,  # type: ignore[arg-type]
            rows_scanned=execution.scanned_rows if execution else None,
        )

    def _clarification_result(
        self,
        *,
        question: str,
        message: str,
        missing: list[str],
        request_id: str,
        session_id: str,
        dataset: str,
        started: float,
        response_format: str,
        generated: GeneratedSql,
    ) -> ProcessResult:
        response = QueryResponse(
            status="clarification_needed",
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer_summary=message,
            clarification=ClarificationInfo(message=message, missing=missing),
            metadata=self._metadata(
                request_id=request_id,
                dataset=dataset,
                response_format=response_format,
                started=started,
                generated=generated,
            ),
        )
        return ProcessResult(
            response=response,
            http_status=200,
            question=question,
            dataset=dataset,
            generated_sql=generated.sql or "",
            guardrail_decision="not_applicable",
            model=generated.model,
            session_id=session_id,
        )

    def _blocked_result(
        self,
        *,
        question: str,
        message: str,
        rule: str,
        request_id: str,
        session_id: str,
        dataset: str,
        started: float,
        response_format: str,
        generated: GeneratedSql | None = None,
    ) -> ProcessResult:
        response = QueryResponse(
            status="blocked",
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer_summary=message,
            blocked=BlockedInfo(rule=rule, message=message),
            metadata=self._metadata(
                request_id=request_id,
                dataset=dataset,
                response_format=response_format,
                started=started,
                generated=generated,
            ),
        )
        return ProcessResult(
            response=response,
            http_status=400,
            question=question,
            dataset=dataset,
            generated_sql=generated.sql if generated and generated.sql else "",
            guardrail_decision="blocked",
            guardrail_rule=rule,
            model=generated.model if generated else "",
            session_id=session_id,
        )

    def _error_result(
        self,
        *,
        exc: ServiceError,
        question: str,
        request_id: str,
        session_id: str,
        dataset: str,
        started: float,
        response_format: str,
    ) -> ProcessResult:
        if isinstance(exc, GuardrailViolation):
            response = QueryResponse(
                status="blocked",
                request_id=request_id,
                session_id=session_id,
                question=question,
                answer_summary=exc.public_message,
                blocked=BlockedInfo(rule=exc.rule, message=exc.public_message),
                metadata=self._metadata(
                    request_id=request_id,
                    dataset=dataset,
                    response_format=response_format,
                    started=started,
                ),
            )
            return ProcessResult(
                response=response,
                http_status=400,
                question=question,
                dataset=dataset,
                guardrail_decision="blocked",
                guardrail_rule=exc.rule,
                session_id=session_id,
            )

        response = QueryResponse(
            status="error",
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer_summary="",
            error=ErrorInfo(
                code=exc.code,
                message=exc.public_message,
                retryable=exc.retryable,
            ),
            metadata=self._metadata(
                request_id=request_id,
                dataset=dataset,
                response_format=response_format,
                started=started,
            ),
        )
        return ProcessResult(
            response=response,
            http_status=exc.http_status,
            question=question,
            dataset=dataset,
            guardrail_decision="error",
            session_id=session_id,
        )


def _serialize_write_value(value: Any) -> Any:
    return serialize_value(value)


def _write_display(
    snapshot: DatasetSnapshot, table_name: str, rows: list[dict[str, Any]]
) -> tuple[list[DisplayColumn], list[int]]:
    """Build display columns for RETURNING rows of an admin write.

    Sensitive/hidden columns are dropped so a write response can never leak
    a protected field back through ``RETURNING *``.
    """
    table = snapshot.tables.get(table_name)
    if table is None:
        table = snapshot.tables.get(table_name.lower())
    if table is None:
        return [], []
    keys: list[str] = []
    for row in rows:
        for key in row:
            lowered = str(key).lower()
            if lowered not in keys and lowered not in snapshot.sensitive_columns():
                keys.append(lowered)
    display: list[DisplayColumn] = []
    for index, key in enumerate(keys):
        meta = table.columns.get(key)
        display.append(
            DisplayColumn(
                name=key,
                source_name=key,
                label=(meta.label if meta else key.replace("_", " ").title()),
                type=(meta.data_type if meta else "text"),
                format=(meta.format if meta else "text"),
                nullable=(meta.nullable if meta else True),
                sensitive=False,
                index=index,
            )
        )
    return display, []


def _without_sensitive(result: ExecutionResult, dropped_indexes: list[int]) -> ExecutionResult:
    if not dropped_indexes:
        return result
    dropped = set(dropped_indexes)
    columns = [column for index, column in enumerate(result.columns) if index not in dropped]
    rows = [
        [value for index, value in enumerate(row) if index not in dropped]
        for row in result.rows
    ]
    return ExecutionResult(
        columns=columns,
        rows=rows,
        raw_row_count=result.raw_row_count,
        scanned_rows=result.scanned_rows,
        execution_ms=result.execution_ms,
        truncated=result.truncated,
        warnings=list(result.warnings),
    )
