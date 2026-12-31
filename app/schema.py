from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .config import Settings
from .db import Database
from .errors import SchemaUnavailableError
from .models import DatasetSchema, SchemaColumn, SchemaResponse, SchemaTable

logger = logging.getLogger(__name__)

DEFAULT_SENSITIVE_PATTERNS = (
    "ssn",
    "social_security",
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credit_card",
    "card_number",
    "cvv",
    "private_key",
)

TYPE_FORMAT_MAP = {
    "date": "date",
    "timestamp": "datetime",
    "timestamp with time zone": "datetime",
    "timestamp without time zone": "datetime",
    "time": "time",
    "time without time zone": "time",
    "boolean": "boolean",
    "smallint": "number",
    "integer": "number",
    "bigint": "number",
    "decimal": "number",
    "numeric": "number",
    "real": "number",
    "double precision": "number",
    "money": "currency",
}


class ColumnConfig(BaseModel):
    description: str = ""
    label: str | None = None
    sensitive: bool = False
    sample_values: list[str] = Field(default_factory=list)
    format: str | None = None


class TableConfig(BaseModel):
    description: str = ""
    label: str | None = None
    columns: dict[str, ColumnConfig] = Field(default_factory=dict)


class DatasetConfig(BaseModel):
    description: str = ""
    schema_name: str = Field(default="public", alias="schema")
    allowed_tables: list[str] = Field(default_factory=list)
    tables: dict[str, TableConfig] = Field(default_factory=dict)


class SchemaConfig(BaseModel):
    default_dataset: str = "default"
    datasets: dict[str, DatasetConfig] = Field(default_factory=dict)


@dataclass
class ColumnMeta:
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    foreign_key: str | None = None
    description: str = ""
    sensitive: bool = False
    sample_values: list[str] = field(default_factory=list)
    format: str = "text"
    label: str = ""

    def to_public(self) -> SchemaColumn:
        return SchemaColumn(
            name=self.name,
            type=self.data_type,
            nullable=self.nullable,
            primary_key=self.primary_key,
            foreign_key=self.foreign_key,
            description=self.description,
            sensitive=self.sensitive,
            sample_values=[] if self.sensitive else self.sample_values,
            format=self.format,
            label=self.label,
        )


@dataclass
class TableMeta:
    name: str
    description: str = ""
    label: str = ""
    row_estimate: int | None = None
    columns: dict[str, ColumnMeta] = field(default_factory=dict)

    def to_public(self) -> SchemaTable:
        return SchemaTable(
            name=self.name,
            description=self.description,
            row_estimate=self.row_estimate,
            columns=[column.to_public() for column in self.columns.values()],
        )


@dataclass
class DatasetSnapshot:
    id: str
    description: str
    schema_name: str
    tables: dict[str, TableMeta] = field(default_factory=dict)
    refreshed_at: datetime | None = None
    config: DatasetConfig | None = None

    @property
    def allowed_table_names(self) -> set[str]:
        return set(self.tables)

    def allowed_column_names(self) -> set[str]:
        return {name for table in self.tables.values() for name in table.columns}

    def sensitive_columns(self) -> set[str]:
        return {
            name
            for table in self.tables.values()
            for name, column in table.columns.items()
            if column.sensitive
        }

    def column_meta(self, table: str, column: str) -> ColumnMeta | None:
        meta = self.tables.get(table)
        if not meta:
            return None
        return meta.columns.get(column)


def _humanize(value: str) -> str:
    return re.sub(r"[_\-]+", " ", value).strip().title()


def _infer_format(data_type: str) -> str:
    normalized = data_type.lower()
    for type_name, format_name in TYPE_FORMAT_MAP.items():
        if normalized.startswith(type_name):
            return format_name
    return "text"


def _is_sensitive_by_default(name: str) -> bool:
    lowered = name.lower()
    return any(pattern in lowered for pattern in DEFAULT_SENSITIVE_PATTERNS)


class SchemaManager:
    """Loads the admin config and introspects PostgreSQL on a schedule."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        hidden_columns: dict[str, set[tuple[str, str]]] | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.config = SchemaConfig()
        self._snapshots: dict[str, DatasetSnapshot] = {}
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        # Admin-managed per-dataset table -> hidden column restrictions,
        # keyed {(dataset, table)} -> {column}. Loaded from the database on
        # every refresh so a reconnected database re-applies its own rules.
        self._hidden_columns: dict[str, set[tuple[str, str]]] = hidden_columns or {}

    # ------------------------------------------------------------------ loading
    def load_config(self) -> SchemaConfig:
        """Load the optional schema.json overlay.

        In dynamic mode (default) the overlay is best-effort: a missing or
        invalid file must not prevent auto-discovery from the connected
        data database. In static mode it is required, as before.
        """
        path: Path = self.settings.schema_config_file
        if not path.exists():
            if self.settings.dynamic_datasets:
                self.config = SchemaConfig(datasets={})
                return self.config
            raise SchemaUnavailableError(
                f"Schema config file not found: {path}",
                public_message="No schema configuration has been provided.",
            )
        try:
            raw = path.read_text(encoding="utf-8")
            config = SchemaConfig.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001 - surfaced as a config error
            if self.settings.dynamic_datasets:
                logger.warning(
                    "Schema overlay %s is invalid; auto-discovery continues without it (%s)",
                    path, exc,
                )
                self.config = SchemaConfig(datasets={})
                return self.config
            raise SchemaUnavailableError(
                f"Invalid schema config: {exc}",
                public_message="The schema configuration is invalid.",
            ) from exc
        if config.default_dataset not in config.datasets and config.datasets:
            config.default_dataset = next(iter(config.datasets))
        self.config = config
        return config

    def _overlay_by_schema(self) -> dict[str, DatasetConfig]:
        """Index schema.json datasets by their Postgres schema name."""
        index: dict[str, DatasetConfig] = {}
        for dataset in self.config.datasets.values():
            index.setdefault(dataset.schema_name.lower(), dataset)
        return index

    def set_hidden_columns(self, mapping: dict[str, set[tuple[str, str]]]) -> None:
        self._hidden_columns = mapping

    async def refresh_all(self) -> dict[str, DatasetSnapshot]:
        config = self.load_config()
        # Re-read admin field restrictions from the APPLICATION database so
        # they survive restarts and follow data-database reconnects. A
        # failure to read them keeps the previously loaded set.
        try:
            rows = await self.database.list_hidden_columns()
            refreshed: dict[str, set[tuple[str, str]]] = {}
            for row in rows:
                key = f"{row['dataset']}:{str(row['table_name']).lower()}"
                refreshed.setdefault(key, set()).add(str(row["column_name"]).lower())
            self._hidden_columns = refreshed
        except Exception:  # noqa: BLE001 - keep last known restrictions
            logger.exception("Could not load hidden-column restrictions")
        new_snapshots: dict[str, DatasetSnapshot] = {}
        if self.settings.dynamic_datasets:
            await self._refresh_dynamic(new_snapshots)
        else:
            for dataset_id, dataset_config in config.datasets.items():
                try:
                    snapshot = await self._introspect(dataset_id, dataset_config)
                except Exception:
                    logger.exception("Failed to refresh schema for dataset %s", dataset_id)
                    if dataset_id in self._snapshots:
                        new_snapshots[dataset_id] = self._snapshots[dataset_id]
                    continue
                new_snapshots[dataset_id] = snapshot
        if not new_snapshots:
            raise SchemaUnavailableError(
                "No dataset could be introspected",
                public_message="The database schema could not be loaded.",
            )
        async with self._lock:
            self._snapshots = new_snapshots
            if self.settings.dynamic_datasets:
                self._sync_default_dataset()
        return new_snapshots

    async def _refresh_dynamic(self, new_snapshots: dict[str, DatasetSnapshot]) -> None:
        """Auto-discover one dataset per eligible schema in the data DB.

        schema.json entries are reused purely as overlays (matched by
        Postgres schema name): their description/labels/sensitivity enrich
        the snapshot, and their id becomes the dataset id — so `smart_city`
        keeps its nice name. Schemas with no overlay get a generated
        DatasetConfig (id = schema name, humanized description).
        """
        listed = await self.database.list_schemas()
        overlays = self._overlay_by_schema()
        old = self._snapshots

        for entry in listed:
            schema_name = str(entry["schema_name"])
            overlay = overlays.get(schema_name.lower())
            if overlay is not None:
                dataset_id = next(
                    (
                        ds_id
                        for ds_id, ds in self.config.datasets.items()
                        if ds is overlay
                    ),
                    schema_name,
                )
                dataset_config = overlay
            else:
                dataset_id = schema_name
                dataset_config = DatasetConfig(
                    description=f"Auto-discovered schema {schema_name} from the connected database.",
                    schema=schema_name,
                )
                # DatasetConfig expects the alias on validation; construct
                # via the field name directly for generated entries.
                dataset_config.schema_name = schema_name
            try:
                snapshot = await self._introspect(dataset_id, dataset_config)
            except Exception:
                logger.exception(
                    "Failed to introspect schema %s for dataset %s", schema_name, dataset_id
                )
                if dataset_id in old:
                    new_snapshots[dataset_id] = old[dataset_id]
                continue
            new_snapshots[dataset_id] = snapshot

    def _sync_default_dataset(self) -> None:
        """Keep config.default_dataset pointing at a live snapshot."""
        if self.config.default_dataset in self._snapshots:
            return
        if self._snapshots:
            self.config.default_dataset = next(iter(self._snapshots))

    async def _introspect(self, dataset_id: str, config: DatasetConfig) -> DatasetSnapshot:
        rows = await self.database.introspect_schema(config.schema_name)
        tables: dict[str, TableMeta] = {}

        allowed = {name.lower() for name in config.allowed_tables if config.allowed_tables}
        allow_all = "*" in config.allowed_tables or not config.allowed_tables

        for row in rows:
            table_name = str(row["table_name"])
            if not allow_all and table_name.lower() not in allowed:
                continue

            table_config = config.tables.get(table_name) or config.tables.get(table_name.lower())
            table_meta = tables.get(table_name)
            if table_meta is None:
                table_meta = TableMeta(
                    name=table_name,
                    description=table_config.description if table_config else "",
                    label=(table_config.label if table_config and table_config.label else _humanize(table_name)),
                    row_estimate=int(row["row_estimate"]) if row["row_estimate"] is not None else None,
                )
                tables[table_name] = table_meta

            column_name = str(row["column_name"])
            column_config: ColumnConfig | None = None
            if table_config:
                column_config = table_config.columns.get(column_name) or table_config.columns.get(
                    column_name.lower()
                )
            data_type = str(row["data_type"])
            sensitive = bool(column_config.sensitive) if column_config else False
            sensitive = sensitive or _is_sensitive_by_default(column_name)
            hidden_key = f"{dataset_id}:{table_name.lower()}"
            if column_name.lower() in self._hidden_columns.get(hidden_key, set()):
                sensitive = True
            fmt = (
                column_config.format
                if column_config and column_config.format
                else _infer_format(data_type)
            )
            label = (
                column_config.label
                if column_config and column_config.label
                else _humanize(column_name)
            )
            description = column_config.description if column_config else ""
            comment = str(row["comment"] or "")
            if not description and comment:
                description = comment
            samples = column_config.sample_values if column_config else []

            table_meta.columns[column_name] = ColumnMeta(
                name=column_name,
                data_type=data_type,
                nullable=bool(row["nullable"]),
                primary_key=bool(row["is_primary_key"]),
                foreign_key=str(row["foreign_key"]) if row["foreign_key"] else None,
                description=description,
                sensitive=sensitive,
                sample_values=[str(value) for value in samples],
                format=fmt,
                label=label,
            )

        # Remove configured tables that do not exist so the prompt stays honest.
        missing = allowed - {name.lower() for name in tables}
        if missing and not allow_all:
            logger.warning("Allowlisted tables missing from schema %s: %s", config.schema_name, sorted(missing))

        return DatasetSnapshot(
            id=dataset_id,
            description=config.description,
            schema_name=config.schema_name,
            tables=tables,
            refreshed_at=datetime.now(timezone.utc),
            config=config,
        )

    # ------------------------------------------------------------------ access
    def get(self, dataset_id: str | None = None) -> DatasetSnapshot:
        key = dataset_id or self.config.default_dataset
        snapshot = self._snapshots.get(key)
        if snapshot is None:
            raise SchemaUnavailableError(
                f"Dataset not loaded: {key}", public_message="The requested dataset is not available."
            )
        return snapshot

    def has(self, dataset_id: str) -> bool:
        return dataset_id in self._snapshots

    def public_schema(self) -> SchemaResponse:
        datasets = [
            DatasetSchema(
                id=snapshot.id,
                description=snapshot.description,
                schema_name=snapshot.schema_name,
                tables=[table.to_public() for table in snapshot.tables.values()],
                refreshed_at=snapshot.refreshed_at,
            )
            for snapshot in self._snapshots.values()
        ]
        return SchemaResponse(default_dataset=self.config.default_dataset, datasets=datasets)

    def start_refresh_loop(self) -> None:
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._refresh_loop(), name="schema-refresh")

    async def stop_refresh_loop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _refresh_loop(self) -> None:
        interval = max(15, self.settings.db_schema_refresh_seconds)
        while True:
            try:
                await asyncio.sleep(interval)
                await self.refresh_all()
                logger.info("Schema snapshot refreshed")
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - loop must survive
                logger.exception("Scheduled schema refresh failed")

    # -------------------------------------------------------------- prompt prep
    def select_tables(
        self, snapshot: DatasetSnapshot, question: str, limit: int | None = None
    ) -> list[TableMeta]:
        limit = limit or self.settings.schema_max_tables_in_prompt
        if len(snapshot.tables) <= limit:
            return list(snapshot.tables.values())

        question_tokens = _tokens(question)
        scores: dict[str, float] = {}
        for name, table in snapshot.tables.items():
            score = 0.0
            table_words = _tokens(name.replace("_", " "))
            if table_words and table_words.issubset(question_tokens):
                score += 6
            score += len(table_words & question_tokens) * 2
            if table.description:
                score += len(_tokens(table.description) & question_tokens) * 0.5
            for column in table.columns.values():
                if column.sensitive:
                    continue
                if column.name.lower() in question.lower():
                    score += 1.5
                if column.description:
                    score += len(_tokens(column.description) & question_tokens) * 0.25
                for sample in column.sample_values:
                    if sample.lower() and sample.lower() in question.lower():
                        score += 0.75
            scores[name] = score

        ranked = sorted(
            snapshot.tables.values(),
            key=lambda table: scores.get(table.name, 0.0),
            reverse=True,
        )
        selected = ranked[:limit]

        # Add direct FK neighbours of the strongest tables for join context.
        selected_names = {table.name for table in selected}
        if len(selected) < limit:
            for table in list(selected):
                for column in table.columns.values():
                    if not column.foreign_key:
                        continue
                    target = column.foreign_key.split(".")[0]
                    neighbour = next(
                        (t for t in snapshot.tables.values() if t.name == target),
                        None,
                    )
                    if neighbour and neighbour.name not in selected_names:
                        selected.append(neighbour)
                        selected_names.add(neighbour.name)
                        if len(selected) >= limit:
                            break
                if len(selected) >= limit:
                    break
        return selected

    def prompt_schema(self, snapshot: DatasetSnapshot, question: str) -> tuple[str, list[TableMeta]]:
        tables = self.select_tables(snapshot, question)
        lines: list[str] = []
        for table in tables:
            description = f" -- {table.description}" if table.description else ""
            lines.append(f'TABLE "{snapshot.schema_name}"."{table.name}"{description}')
            for column in table.columns.values():
                if column.sensitive:
                    continue
                flags: list[str] = []
                if column.primary_key:
                    flags.append("PK")
                if column.foreign_key:
                    flags.append(f"FK -> {column.foreign_key}")
                flag_text = f" [{', '.join(flags)}]" if flags else ""
                description_text = f" -- {column.description}" if column.description else ""
                samples = ""
                if self.settings.schema_include_sample_values and column.sample_values:
                    samples = " -- sample values: " + ", ".join(column.sample_values[:8])
                lines.append(
                    f'  "{column.name}" {column.data_type}{flag_text}{description_text}{samples}'
                )

        relationships: list[str] = []
        for table in tables:
            for column in table.columns.values():
                if column.foreign_key:
                    relationships.append(f"{table.name}.{column.name} -> {column.foreign_key}")
        if relationships:
            lines.append("")
            lines.append("RELATIONSHIPS (join on exactly these pairs):")
            lines.extend(f"  {relationship}" for relationship in dict.fromkeys(relationships))
        return "\n".join(lines), tables


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "last",
    "me",
    "of",
    "on",
    "or",
    "per",
    "show",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "which",
    "who",
    "with",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    }
