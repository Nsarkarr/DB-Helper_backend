from __future__ import annotations

from datetime import date, datetime
from typing import Any

from .display import DisplayColumn, format_value

_NUMERIC_FORMATS = {"number", "currency", "percentage"}


def _label(value: Any, format_name: str) -> str:
    """Render category labels readably, especially date and datetime keys."""
    if value is None:
        return "—"
    if format_name in {"date", "datetime"}:
        text = str(value).strip()
        parsed: date | datetime | None = None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.strptime(text[:10], "%Y-%m-%d")
            except ValueError:
                parsed = None
        if parsed is not None:
            if parsed.day == 1:
                return parsed.strftime("%b %Y")
            return parsed.strftime("%b %d, %Y")
    return _short(str(value))



def build_summary(
    *,
    question: str,
    columns: list[DisplayColumn],
    rows: list[dict[str, Any]],
    row_count: int,
    truncated: bool,
) -> str:
    """Build a deterministic summary using only returned data.

    Deliberately rule-based: an LLM summary could add claims that are not in
    the result, which FR-8.6 forbids.
    """
    if row_count == 0 or not rows:
        return "No matching data was found."

    if len(rows) == 1:
        values: list[str] = []
        for column in columns:
            value = rows[0].get(column.name)
            if value is None:
                continue
            values.append(f"{column.label} is {_short(format_value(value, column.format))}")
            if len(values) >= 4:
                break
        if not values:
            return "One row was returned, but all selected fields are null."
        prefix = "One row was returned: " if len(columns) > 1 else ""
        return prefix + "; ".join(values) + "."

    category = next((column for column in columns if column.format not in _NUMERIC_FORMATS), None)
    numeric = next((column for column in columns if column.format in _NUMERIC_FORMATS), None)

    if category and numeric:
        pairs: list[tuple[Any, float, str]] = []
        for row in rows:
            label = row.get(category.name)
            value = row.get(numeric.name)
            if label is None or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            pairs.append((label, float(value), format_value(value, numeric.format)))
        if pairs:
            highest = max(pairs, key=lambda item: item[1])
            lowest = min(pairs, key=lambda item: item[1])
            if highest[1] == lowest[1]:
                return (
                    f"Returned {_rows(row_count)}. {numeric.label} is {highest[2]} "
                    f"for every {category.label.lower()} shown."
                )
            summary = (
                f"Returned {_rows(row_count)}. The highest {numeric.label.lower()} is "
                f"{highest[2]} for {_label(highest[0], category.format)}, and the lowest is "
                f"{lowest[2]} for {_label(lowest[0], category.format)}."
            )
            if truncated:
                summary += f" Results are limited to the first {_rows(row_count)}."
            return summary

    if numeric:
        values = [
            float(row[numeric.name])
            for row in rows
            if isinstance(row.get(numeric.name), (int, float)) and not isinstance(row.get(numeric.name), bool)
        ]
        if values:
            fmt = lambda value: format_value(value, numeric.format)  # noqa: E731
            summary = (
                f"Returned {_rows(row_count)}. {numeric.label} ranges from "
                f"{fmt(min(values))} to {fmt(max(values))}."
            )
            if truncated:
                summary += f" Results are limited to the first {_rows(row_count)}."
            return summary

    summary = f"Returned {_rows(row_count)} across {len(columns)} fields."
    if truncated:
        summary += f" Results are limited to the first {_rows(row_count)}."
    return summary


def _rows(number: int) -> str:
    return f"{number} row" if number == 1 else f"{number} rows"


def _short(value: str, limit: int = 70) -> str:
    text = value.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"
