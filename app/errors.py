from __future__ import annotations

from typing import Any


class ServiceError(Exception):
    """Base error that maps onto the public response contract."""

    http_status: int = 500
    code: str = "internal_error"
    public_message = "An unexpected error occurred."
    retryable = False

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        public_message: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message or self.public_message)
        self.internal_message = message or self.public_message
        if code is not None:
            self.code = code
        if public_message is not None:
            self.public_message = public_message
        if http_status is not None:
            self.http_status = http_status
        if retryable is not None:
            self.retryable = retryable
        self.details = details or {}


class AuthenticationError(ServiceError):
    http_status = 401
    code = "unauthorized"
    public_message = "A valid login session or API key is required."


class ForbiddenError(ServiceError):
    http_status = 403
    code = "forbidden"
    public_message = "Administrator privileges are required for this action."


class ConflictError(ServiceError):
    http_status = 409
    code = "conflict"
    public_message = "The request conflicts with the current state."
    retryable = False


class AdminConfigError(ServiceError):
    http_status = 400
    code = "admin_config_failed"
    public_message = "The configuration change could not be applied."
    retryable = False


class InvalidQuestionError(ServiceError):
    http_status = 400
    code = "invalid_question"
    public_message = "The question is empty or too long."


class UnknownDatasetError(ServiceError):
    http_status = 404
    code = "unknown_dataset"
    public_message = "The requested dataset is not configured."


class SchemaUnavailableError(ServiceError):
    http_status = 503
    code = "schema_unavailable"
    public_message = "The schema is temporarily unavailable. Try again shortly."
    retryable = True


class LLMUnavailableError(ServiceError):
    http_status = 503
    code = "llm_unavailable"
    public_message = "The language model is unavailable. Try again shortly."
    retryable = True


class LLMGenerationError(ServiceError):
    http_status = 502
    code = "generation_failed"
    public_message = "The language model could not produce a usable query for this question."
    retryable = True


class GuardrailViolation(ServiceError):
    http_status = 400
    code = "blocked"
    retryable = False

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(message)
        self.rule = rule
        self.public_message = message


class QueryTimeoutError(ServiceError):
    http_status = 504
    code = "query_timeout"
    public_message = "The query exceeded the execution time limit."
    retryable = True


class QueryExecutionError(ServiceError):
    http_status = 400
    code = "query_failed"
    public_message = "The query could not be executed against the database."
    retryable = False


class DatabaseUnavailableError(ServiceError):
    http_status = 503
    code = "database_unavailable"
    public_message = "The database is unavailable. Try again shortly."
    retryable = True


class CallbackError(ServiceError):
    http_status = 400
    code = "callback_rejected"
    public_message = "The callback URL is not allowed."
