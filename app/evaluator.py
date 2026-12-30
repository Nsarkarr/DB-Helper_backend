from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .db import ExecutionResult, ResultColumn
from .evaluation_helpers import (
    evaluate_sanity,
    evaluate_structural,
    normalize_rows,
)
from .llm import LLMClient, extract_json_object
from .models import Confidence, Evaluation, EvaluationCheck
from .prompts import EVALUATOR_SYSTEM_PROMPT, build_evaluator_user_prompt

logger = logging.getLogger(__name__)


@dataclass
class EvaluationOutcome:
    evaluation: Evaluation
    regeneration_feedback: str = ""
    semantic_verdict: str = "skipped"
    checks: list[EvaluationCheck] = field(default_factory=list)


class Evaluator:
    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm

    async def evaluate(
        self,
        question: str,
        sql: str,
        result: ExecutionResult,
        columns: list[ResultColumn],
        rows: list[list[Any]],
    ) -> EvaluationOutcome:
        if not self.settings.evaluation_enabled:
            check = EvaluationCheck(
                name="evaluation",
                status="skipped",
                detail="Evaluation is disabled by configuration.",
            )
            return EvaluationOutcome(
                evaluation=Evaluation(
                    status="skipped",
                    confidence="low",
                    checks=[check],
                    summary="Result was returned without verification.",
                ),
                checks=[check],
            )

        checks: list[EvaluationCheck] = []
        checks.append(evaluate_structural(question, sql, columns, result.truncated))
        checks.append(evaluate_sanity(question, columns, rows, result.truncated))

        semantic_verdict = "skipped"
        if self.settings.semantic_evaluation_enabled:
            semantic_check, semantic_verdict = await self._semantic_check(
                question, sql, columns, rows, result.raw_row_count
            )
            checks.append(semantic_check)
        else:
            checks.append(
                EvaluationCheck(
                    name="semantic",
                    status="skipped",
                    detail="Semantic evaluation is disabled by configuration.",
                )
            )

        evaluation = self._combine(checks, semantic_verdict)
        failed = [check for check in checks if check.status == "fail"]
        feedback_parts = [f"{check.name}: {check.detail}" for check in failed]
        if semantic_verdict in {"fail", "uncertain"}:
            for check in checks:
                if check.name == "semantic":
                    feedback_parts.append(f"semantic: {check.detail}")
        return EvaluationOutcome(
            evaluation=evaluation,
            regeneration_feedback="\n".join(dict.fromkeys(feedback_parts)),
            semantic_verdict=semantic_verdict,
            checks=checks,
        )

    async def _semantic_check(
        self,
        question: str,
        sql: str,
        columns: list[ResultColumn],
        rows: list[list[Any]],
        row_count: int,
    ) -> tuple[EvaluationCheck, str]:
        column_names = [column.name for column in columns]
        types = [column.type_name for column in columns]
        prompt = build_evaluator_user_prompt(
            question, sql, column_names, types, rows, row_count
        )
        try:
            result = await self.llm.chat(
                [
                    {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                json_mode=True,
                temperature=0.0,
                max_tokens=300,
            )
        except Exception as exc:  # noqa: BLE001 - evaluation must not fail the request
            logger.warning("Semantic evaluation unavailable: %s", exc)
            return (
                EvaluationCheck(
                    name="semantic",
                    status="skipped",
                    detail="The evaluator model was unavailable; the result is unverified.",
                ),
                "skipped",
            )

        try:
            data = extract_json_object(result.text)
            verdict = str(data.get("verdict", "uncertain")).lower()
            reason = str(data.get("reason", "")).strip()[:500]
            evaluator_confidence = str(data.get("confidence", "")).lower()
        except Exception:  # noqa: BLE001
            return (
                EvaluationCheck(
                    name="semantic",
                    status="skipped",
                    detail="The evaluator returned an unreadable verdict; the result is unverified.",
                ),
                "skipped",
            )

        if verdict not in {"pass", "fail", "uncertain"}:
            verdict = "uncertain"
        status = {"pass": "pass", "fail": "fail", "uncertain": "warn"}[verdict]
        detail = reason or {
            "pass": "The evaluator judged that the query answers the question.",
            "fail": "The evaluator judged that the query does not answer the question.",
            "uncertain": "The evaluator could not decide whether the query answers the question.",
        }[verdict]
        if evaluator_confidence in {"high", "medium", "low"}:
            detail = f"{detail} (evaluator confidence: {evaluator_confidence})"
        return EvaluationCheck(name="semantic", status=status, detail=detail), verdict

    def _combine(self, checks: list[EvaluationCheck], semantic_verdict: str) -> Evaluation:
        statuses = {check.name: check.status for check in checks}
        if any(status == "fail" for status in statuses.values()):
            status = "failed"
        elif semantic_verdict == "pass" and statuses.get("structural") == "pass" and statuses.get(
            "sanity"
        ) == "pass":
            status = "passed"
        elif semantic_verdict == "skipped":
            status = "uncertain"
        else:
            status = "uncertain"

        if status == "passed":
            confidence: Confidence = "high"
        elif status == "failed":
            confidence = "low"
        elif semantic_verdict == "uncertain":
            confidence = "low" if "fail" in statuses.values() else "medium"
        else:
            confidence = "medium"

        if status == "passed":
            summary = "The structural, semantic, and sanity checks passed."
        elif status == "failed":
            failed_names = [name for name, value in statuses.items() if value == "fail"]
            summary = "Evaluation failed: " + ", ".join(failed_names) + "."
        elif semantic_verdict == "skipped":
            summary = "The result is unverified because semantic evaluation was unavailable or disabled."
        else:
            summary = "The result is partially verified; at least one check was inconclusive."

        return Evaluation(status=status, confidence=confidence, checks=checks, summary=summary)


class ConsistencyChecker:
    """Optional v1 helper: compare two independently generated result sets."""

    @staticmethod
    def compare(first: ExecutionResult, second: ExecutionResult) -> EvaluationCheck:
        first_rows = normalize_rows(first)
        second_rows = normalize_rows(second)
        if first_rows == second_rows:
            return EvaluationCheck(
                name="consistency",
                status="pass",
                detail="Two independently generated queries returned the same normalized rows.",
            )
        if len(first_rows) != len(second_rows):
            return EvaluationCheck(
                name="consistency",
                status="fail",
                detail=(
                    f"The two queries disagreed on row count ({len(first_rows)} vs {len(second_rows)})."
                ),
            )
        return EvaluationCheck(
            name="consistency",
            status="fail",
            detail="The two queries returned different values.",
        )


def _safe_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9_]+", text.lower()) if len(token) > 2}
