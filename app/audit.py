from __future__ import annotations

import json
import logging
import logging.handlers
import re
import time
from pathlib import Path
from typing import Any

from .config import Settings

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SECRET_KEY_RE = re.compile(r"(password|passwd|secret|token|api[_-]?key|ssn|card)", re.IGNORECASE)


def redact_text(value: str, limit: int = 2_000) -> str:
    text = _EMAIL_RE.sub("[redacted-email]", value)
    text = _SSN_RE.sub("[redacted-ssn]", text)
    text = _CARD_RE.sub("[redacted-number]", text)
    return text[:limit]


def redact_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    redacted: dict[str, Any] = {}
    for key, value in params.items():
        if _SECRET_KEY_RE.search(key):
            redacted[key] = "[redacted]"
        elif isinstance(value, str):
            redacted[key] = redact_text(value, 200)
        else:
            redacted[key] = value
    return redacted


class AuditLogger:
    """Append-only JSONL audit log with rotation and value redaction."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._logger: logging.Logger | None = None
        if not settings.audit_log_enabled:
            return
        path: Path = settings.audit_log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("nl2sql.audit")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        self._logger = logger

    def record(
        self,
        *,
        request_id: str,
        client_id: str,
        question: str,
        status: str,
        dataset: str,
        guardrail_decision: str,
        guardrail_rule: str = "",
        generated_sql: str = "",
        row_count: int | None = None,
        execution_ms: float | None = None,
        total_ms: float | None = None,
        model: str = "",
        error_code: str = "",
        session_id: str | None = None,
        operation: str = "read",
        actor_role: str = "",
    ) -> None:
        if not self._logger:
            return
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
            "request_id": request_id,
            "client_id": client_id,
            "session_id": session_id,
            "dataset": dataset,
            "question": redact_text(question),
            "generated_sql": redact_text(generated_sql, 8_000),
            "guardrail_decision": guardrail_decision,
            "guardrail_rule": guardrail_rule,
            "status": status,
            "row_count": row_count,
            "execution_ms": round(execution_ms, 2) if execution_ms is not None else None,
            "total_ms": round(total_ms, 2) if total_ms is not None else None,
            "model": model,
            "error_code": error_code,
            "operation": operation,
            "actor_role": actor_role,
        }
        self._logger.info(json.dumps(entry, ensure_ascii=False, default=str))
