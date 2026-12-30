from __future__ import annotations

import re
from typing import Any

from .db import ExecutionResult, ResultColumn
from .models import EvaluationCheck

_COUNT_WORDS = re.compile(r"\b(how many|count|number of|total number)\b", re.IGNORECASE)
_SUM_WORDS = re.compile(r"\b(total|sum|revenue|sales amount|amount)\b", re.IGNORECASE)
_AVG_WORDS = re.compile(r"\b(average|avg|mean)\b", re.IGNORECASE)
_GROUP_WORDS = re.compile(r"\b(per|each|for every|grouped by|breakdown)\b", re.IGNORECASE)
_TOP_WORDS = re.compile(r"\b(top|highest|largest|lowest|smallest|most|least|best|worst)\b", re.IGNORECASE)
_DISTINCT_WORDS = re.compile(r"\b(distinct|unique)\b", re.IGNORECASE)
_DATE_WORDS = re.compile(
    r"\b(last|this|previous|current)\s+(day|week|month|quarter|year)\b"
    r"|\b(yesterday|today|monthly|daily|weekly|yearly|since|between|before|after)\b",
    re.IGNORECASE,
)
_TIME_SQL = re.compile(
    r"(current_date|current_timestamp|now\s*\(|interval|date_trunc|extract\s*\(|"
    r"make_date|to_date|::date|::timestamp)",
    re.IGNORECASE,
)

_COUNT_COLUMN = re.compile(r"(count|num_|_count|quantity|qty|row_count)", re.IGNORECASE)
_PERCENT_COLUMN = re.compile(r"(percent|pct|percentage|rate|ratio)", re.IGNORECASE)
_NUMERIC_TYPES = {
    "int2",
    "int4",
    "int8",
    "integer",
    "bigint",
    "smallint",
    "numeric",
    "decimal",
    "float4",
    "float8",
    "real",
    "double precision",
    "money",
}


def _is_numeric(type_name: str) -> bool:
    return type_name.lower() in _NUMERIC_TYPES or type_name.lower().startswith(("numeric", "decimal"))


def evaluate_structural(
    question: str,
    sql: str,
    columns: list[ResultColumn],
    truncated: bool,
) -> EvaluationCheck:
    if not columns:
        return EvaluationCheck(
            name="structural",
            status="fail",
            detail="The query returned no columns.",
        )

    lowered_sql = sql.lower()
    notes: list[str] = []
    failed = False

    if _COUNT_WORDS.search(question):
        if "count(" not in lowered_sql:
            notes.append("the question asks how many, but the query does not use COUNT")
        elif not any(_is_numeric(column.type_name) for column in columns):
            notes.append("the question asks how many, but the result has no numeric column")

    if _SUM_WORDS.search(question) and "sum(" not in lowered_sql:
        notes.append("the question implies a total, but the query has no SUM aggregate")

    if _AVG_WORDS.search(question) and "avg(" not in lowered_sql:
        notes.append("the question asks for an average, but the query has no AVG aggregate")

    if _GROUP_WORDS.search(question) and any(
        function in lowered_sql for function in ("count(", "sum(", "avg(", "min(", "max(")
    ):
        if "group by" not in lowered_sql:
            notes.append("the question asks for a breakdown, but the query has no GROUP BY")
            failed = True

    if _TOP_WORDS.search(question):
        if "order by" not in lowered_sql:
            notes.append("the question asks for a top/bottom result, but the query has no ORDER BY")
        if "limit" not in lowered_sql:
            notes.append("the question asks for a top-N result, but the query has no LIMIT")

    if _DATE_WORDS.search(question) and not _TIME_SQL.search(lowered_sql):
        notes.append("the question mentions a time range, but the query has no date filter")

    if _DISTINCT_WORDS.search(question) and "distinct" not in lowered_sql:
        notes.append("the question asks for unique values, but the query does not use DISTINCT")

    if failed:
        return EvaluationCheck(
            name="structural",
            status="fail",
            detail="Structural mismatch: " + "; ".join(notes) + ".",
        )
    if notes:
        return EvaluationCheck(
            name="structural",
            status="warn",
            detail="Possible structural mismatch: " + "; ".join(notes) + ".",
        )
    detail = "The requested fields, aggregates, grouping, and filters appear consistent."
    if truncated:
        detail += " The result was truncated by the server row cap."
    return EvaluationCheck(name="structural", status="pass", detail=detail)


def evaluate_sanity(
    question: str,
    columns: list[ResultColumn],
    rows: list[list[Any]],
    truncated: bool,
) -> EvaluationCheck:
    if not rows:
        return EvaluationCheck(
            name="sanity",
            status="warn",
            detail="The query returned no rows; confirm that this is expected for the question.",
        )

    notes: list[str] = []
    failures: list[str] = []

    column_index = {index: column for index, column in enumerate(columns)}

    all_null = True
    for row in rows:
        if any(value is not None for value in row):
            all_null = False
            break
    if all_null:
        notes.append("every returned value is null")

    for index, column in column_index.items():
        if not _is_numeric(column.type_name):
            continue
        values = [row[index] for row in rows if index < len(row) and isinstance(row[index], (int, float))]
        if not values:
            continue
        if _COUNT_COLUMN.search(column.name) and any(value < 0 for value in values):
            failures.append(f"negative value in count-like column '{column.name}'")
        if _PERCENT_COLUMN.search(column.name) and any(value < 0 or value > 100 for value in values):
            notes.append(f"percentage-like column '{column.name}' falls outside 0-100")

    if _COUNT_WORDS.search(question):
        numeric_columns = [column for column in columns if _is_numeric(column.type_name)]
        if len(numeric_columns) == 1:
            index = columns.index(numeric_columns[0])
            values = [
                row[index] for row in rows if index < len(row) and isinstance(row[index], (int, float))
            ]
            if any(value < 0 for value in values):
                failures.append("a count returned a negative number")
            if any(float(value) != int(value) for value in values):
                notes.append("a count-like result is not a whole number")

    if failures:
        return EvaluationCheck(
            name="sanity",
            status="fail",
            detail="Implausible result: " + "; ".join(failures) + ".",
        )
    if notes:
        return EvaluationCheck(
            name="sanity",
            status="warn",
            detail="The result may be implausible: " + "; ".join(notes) + ".",
        )
    detail = "No implausible values were detected."
    if truncated:
        detail += " Results were truncated at the configured row limit."
    return EvaluationCheck(name="sanity", status="pass", detail=detail)


def normalize_rows(result: ExecutionResult) -> list[tuple[Any, ...]]:
    """Normalize rows for order-insensitive consistency comparison."""
    normalized: list[tuple[Any, ...]] = []
    for row in result.rows:
        row_values: list[Any] = []
        for value in row:
            if isinstance(value, float):
                row_values.append(round(value, 6))
            elif isinstance(value, bool):
                row_values.append(value)
            else:
                row_values.append(str(value) if value is not None else None)
        normalized.append(tuple(row_values))
    normalized.sort(key=lambda item: tuple("" if value is None else str(value) for value in item))
    return normalized
