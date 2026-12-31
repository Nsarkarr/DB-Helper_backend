from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .errors import LLMGenerationError, LLMUnavailableError
from .llm import LLMClient, clean_sql, extract_json_object
from .prompts import (
    build_retry_prompt,
    build_sql_system_prompt,
    build_sql_user_prompt,
)
from .schema import DatasetSnapshot, SchemaManager

logger = logging.getLogger(__name__)


@dataclass
class GeneratedSql:
    sql: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    clarification: str | None = None
    missing: list[str] = field(default_factory=list)
    refusal: str | None = None
    attempts: int = 0
    model: str = ""
    latency_ms: float = 0.0
    raw: str = ""


class SqlGenerator:
    def __init__(self, settings: Settings, llm: LLMClient, schema_manager: SchemaManager) -> None:
        self.settings = settings
        self.llm = llm
        self.schema_manager = schema_manager

    async def generate(
        self,
        question: str,
        snapshot: DatasetSnapshot,
        history: list[str] | None = None,
        feedback: str | None = None,
        previous_sql: str | None = None,
        allow_writes: bool = False,
    ) -> GeneratedSql:
        schema_text, selected_tables = self.schema_manager.prompt_schema(snapshot, question)
        system_prompt = build_sql_system_prompt(
            dataset=snapshot.id,
            schema_name=snapshot.schema_name,
            schema_text=schema_text,
            dataset_description=snapshot.description,
            allow_writes=allow_writes,
        )
        user_prompt = build_sql_user_prompt(question, history)
        if feedback:
            user_prompt += "\n\n" + build_retry_prompt(feedback, previous_sql or "")

        attempts_allowed = max(1, self.settings.generation_retries + 1)
        last_problem = "The model did not return a usable SQL query."
        total_latency = 0.0
        last_raw = ""
        model_name = ""

        for attempt in range(1, attempts_allowed + 1):
            try:
                result = await self.llm.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    json_mode=True,
                )
            except LLMUnavailableError:
                raise
            except LLMGenerationError as exc:
                last_problem = str(exc)
                logger.info("Generation attempt %s failed: %s", attempt, last_problem)
                continue

            total_latency += result.latency_ms
            model_name = result.model
            last_raw = result.text

            try:
                generated = self._parse_response(result.text)
            except LLMGenerationError as exc:
                last_problem = str(exc)
                logger.info("Could not parse generation attempt %s: %s", attempt, last_problem)
                user_prompt += "\n\n" + build_retry_prompt(last_problem, result.text)
                continue

            generated.attempts = attempt
            generated.model = result.model
            generated.latency_ms = total_latency
            generated.raw = result.text
            return generated

        raise LLMGenerationError(last_problem)

    def _parse_response(self, text: str) -> GeneratedSql:
        parsed: dict[str, Any] | None = None
        try:
            parsed = extract_json_object(text)
        except LLMGenerationError:
            # Some small models ignore JSON mode. Accept a bare statement as a fallback.
            sql = clean_sql(text)
            if sql.upper().startswith(("SELECT", "WITH", "INSERT", "UPDATE", "DELETE")):
                return GeneratedSql(sql=sql, explanation="Generated from plain-text output")
            raise

        clarification = parsed.get("clarification")
        if isinstance(clarification, dict):
            clarification = clarification.get("message") or clarification.get("reason")
        refusal = parsed.get("refusal") or parsed.get("blocked_reason")
        sql_value = parsed.get("sql")
        if sql_value is not None and not isinstance(sql_value, str):
            raise LLMGenerationError("The 'sql' field must be a string or null")

        sql = clean_sql(sql_value) if sql_value else None
        if not sql and not clarification and not refusal:
            raise LLMGenerationError("The response contained neither SQL nor a clarification")

        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        safe_params: dict[str, Any] = {}
        for key, value in params.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, (dict, list)):
                safe_params[key] = value
            elif isinstance(value, (str, int, float, bool)) or value is None:
                safe_params[key] = value
            else:
                safe_params[key] = str(value)

        missing = parsed.get("missing") or []
        if isinstance(missing, str):
            missing = [missing]
        if not isinstance(missing, list):
            missing = []

        return GeneratedSql(
            sql=sql,
            params=safe_params,
            explanation=str(parsed.get("explanation") or ""),
            clarification=str(clarification) if clarification else None,
            missing=[str(item) for item in missing],
            refusal=str(refusal) if refusal else None,
        )

    async def correct(
        self,
        question: str,
        sql: str,
        error_message: str,
        snapshot: DatasetSnapshot,
        history: list[str] | None = None,
        allow_writes: bool = False,
    ) -> GeneratedSql:
        feedback = (
            "The SQL was rejected by PostgreSQL with this error: "
            f"{error_message[:500]}. Produce a corrected query. "
            "Use only allowlisted tables and columns."
        )
        return await self.generate(
            question, snapshot, history=history, feedback=feedback, allow_writes=allow_writes
        )
