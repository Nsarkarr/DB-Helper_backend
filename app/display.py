from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .db import ExecutionResult, ResultColumn
from .models import ChartData, ChartPoint, ChartSeries, ColumnInfo, TableData
from .schema import ColumnMeta, DatasetSnapshot

_TYPE_FORMATS = {
    "date": "date",
    "timestamp": "datetime",
    "timestamptz": "datetime",
    "time": "time",
    "timetz": "time",
    "bool": "boolean",
    "boolean": "boolean",
    "int2": "number",
    "int4": "number",
    "int8": "number",
    "integer": "number",
    "bigint": "number",
    "smallint": "number",
    "numeric": "number",
    "decimal": "number",
    "float4": "number",
    "float8": "number",
    "real": "number",
    "double precision": "number",
    "money": "currency",
}
_NUMERIC_FORMATS = {"number", "currency", "percentage"}
_CURRENCY_ALIAS = re.compile(
    r"(revenue|sales|amount|price|cost|spen[dt]|profit|income|salary|budget|order_value|deal_value)",
    re.IGNORECASE,
)


@dataclass
class DisplayColumn:
    name: str
    source_name: str
    label: str
    type: str
    format: str
    nullable: bool
    sensitive: bool = False
    index: int = 0

    def public(self) -> ColumnInfo:
        return ColumnInfo(
            name=self.name,
            label=self.label,
            type=self.type,
            format=self.format,
            nullable=self.nullable,
        )


def _humanize(value: str) -> str:
    text = re.sub(r"[_\-]+", " ", value).strip()
    return text.title() if text else value


def _infer_format(type_name: str) -> str:
    lowered = type_name.lower()
    for type_key, format_name in _TYPE_FORMATS.items():
        if lowered.startswith(type_key):
            return format_name
    if lowered.endswith("[]"):
        return "text"
    return "text"


def _lookup_meta(
    snapshot: DatasetSnapshot, name: str, referenced_tables: list[str]
) -> ColumnMeta | None:
    for table_name in referenced_tables:
        table = snapshot.tables.get(table_name)
        if table and name in table.columns:
            return table.columns[name]
    for table in snapshot.tables.values():
        if name in table.columns:
            return table.columns[name]
    return None


def build_display_columns(
    result: ExecutionResult,
    snapshot: DatasetSnapshot,
    referenced_tables: list[str],
    sql: str,
) -> tuple[list[DisplayColumn], list[int]]:
    sensitive_names = snapshot.sensitive_columns()
    has_star = bool(re.search(r"(^|[\s,(])select\s+(distinct\s+)?\*|\w+\.\*", sql, re.IGNORECASE))
    used_names: set[str] = set()
    display: list[DisplayColumn] = []
    dropped_source_indexes: list[int] = []

    for index, column in enumerate(result.columns):
        source_name = column.name
        is_sensitive = source_name.lower() in sensitive_names and has_star
        if is_sensitive:
            dropped_source_indexes.append(index)
            continue
        name = source_name
        suffix = 2
        while name in used_names:
            name = f"{source_name}_{suffix}"
            suffix += 1
        used_names.add(name)

        meta = _lookup_meta(snapshot, source_name, referenced_tables)
        if meta:
            label = meta.label or _humanize(source_name)
            fmt = meta.format or _infer_format(column.type_name)
            nullable = meta.nullable
        else:
            label = _humanize(source_name)
            fmt = _infer_format(column.type_name)
            if fmt == "number" and _CURRENCY_ALIAS.search(source_name):
                fmt = "currency"
            nullable = True

        display.append(
            DisplayColumn(
                name=name,
                source_name=source_name,
                label=label,
                type=column.type_name,
                format=fmt,
                nullable=nullable,
                index=index,
            )
        )
    return display, dropped_source_indexes


def shape_rows(
    result: ExecutionResult,
    display: list[DisplayColumn],
    dropped_indexes: list[int],
) -> list[dict[str, Any]]:
    dropped = set(dropped_indexes)
    rows: list[dict[str, Any]] = []
    for row in result.rows:
        item: dict[str, Any] = {}
        for column in display:
            if column.index in dropped:
                continue
            item[column.name] = row[column.index] if column.index < len(row) else None
        rows.append(item)
    return rows


def shape_table(display: list[DisplayColumn], rows: list[dict[str, Any]]) -> TableData:
    return TableData(
        columns=[column.name for column in display],
        rows=[[row.get(column.name) for column in display] for row in rows],
    )


def shape_chart(display: list[DisplayColumn], rows: list[dict[str, Any]]) -> ChartData | None:
    category = next((column for column in display if column.format not in _NUMERIC_FORMATS), None)
    numeric = next((column for column in display if column.format in _NUMERIC_FORMATS), None)
    if not category or not numeric:
        return None

    buckets: dict[str, float] = {}
    for row in rows:
        label = row.get(category.name)
        value = row.get(numeric.name)
        if label is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        key = str(label)
        buckets[key] = buckets.get(key, 0.0) + float(value)
    if not buckets:
        return None

    points = [
        ChartPoint(label=label, value=value)
        for label, value in sorted(buckets.items(), key=lambda item: item[1], reverse=True)[:20]
    ]
    return ChartData(
        type="bar",
        x=category.label,
        y=numeric.label,
        series=[ChartSeries(name=numeric.label, data=points)],
    )


def format_value(value: Any, format_name: str) -> str:
    if value is None:
        return "null"
    if format_name == "currency":
        try:
            return f"${float(value):,.2f}"
        except (TypeError, ValueError):
            return str(value)
    if format_name == "percentage":
        try:
            number = float(value)
            return f"{number:.1f}%"
        except (TypeError, ValueError):
            return str(value)
    if format_name == "number":
        try:
            number = float(value)
            if number.is_integer():
                return f"{int(number):,}"
            return f"{number:,.2f}"
        except (TypeError, ValueError):
            return str(value)
    if format_name == "boolean":
        return "Yes" if value else "No"
    return str(value)
