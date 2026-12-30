from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

QueryStatus = Literal["success", "clarification_needed", "blocked", "error", "accepted"]
ResponseFormat = Literal["rows", "table", "chart"]
Confidence = Literal["high", "medium", "low"]
EvaluationStatus = Literal["passed", "failed", "uncertain", "skipped"]


class QueryRequest(BaseModel):
    """Body for ``POST /v1/query``."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="Natural-language question (plain English).")
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation ID. Reuse it for follow-up questions.",
    )
    dataset: str | None = Field(
        default=None,
        max_length=64,
        description="Optional schema/dataset identifier for multi-dataset deployments.",
    )
    include_sql: bool = Field(
        default=False,
        description="Include the generated SQL in the response (for client debugging).",
    )
    format: ResponseFormat = Field(default="rows", description="Preferred result shape.")
    max_rows: int | None = Field(
        default=None,
        ge=1,
        le=100_000,
        description="Optional lower row cap. The server maximum still applies.",
    )
    parameters: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional named values for ':name' placeholders in the generated SQL. "
            "Values are always bound, never concatenated."
        ),
    )
    callback_url: str | None = Field(
        default=None,
        description="Optional webhook URL for asynchronous delivery of the result.",
    )

    @field_validator("callback_url")
    @classmethod
    def _validate_callback(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("callback_url must be an absolute http(s) URL")
        return value


class ColumnInfo(BaseModel):
    name: str
    label: str
    type: str
    format: str = "text"
    nullable: bool = True


class EvaluationCheck(BaseModel):
    name: str
    status: Literal["pass", "fail", "warn", "skipped"]
    detail: str


class Evaluation(BaseModel):
    status: EvaluationStatus
    confidence: Confidence
    checks: list[EvaluationCheck] = Field(default_factory=list)
    summary: str = ""


class BlockedInfo(BaseModel):
    rule: str
    message: str


class ClarificationInfo(BaseModel):
    message: str
    missing: list[str] = Field(default_factory=list)


class ErrorInfo(BaseModel):
    code: str
    message: str
    retryable: bool = False


class ResponseMetadata(BaseModel):
    request_id: str
    executed_at: datetime
    total_ms: float
    execution_ms: float | None = None
    llm_ms: float | None = None
    model: str | None = None
    provider: str | None = None
    dataset: str | None = None
    generation_attempts: int = 0
    schema_tables: list[str] = Field(default_factory=list)
    format: ResponseFormat = "rows"
    rows_scanned: int | None = None
    callback_url: str | None = None


class ChartPoint(BaseModel):
    label: str
    value: float


class ChartSeries(BaseModel):
    name: str
    data: list[ChartPoint]


class ChartData(BaseModel):
    type: Literal["bar"] = "bar"
    x: str
    y: str
    series: list[ChartSeries] = Field(default_factory=list)


class TableData(BaseModel):
    columns: list[str]
    rows: list[list[Any]]


class QueryResponse(BaseModel):
    """One consistent envelope for success, clarification, block and error."""

    model_config = ConfigDict(extra="forbid")

    status: QueryStatus
    request_id: str
    session_id: str | None = None
    question: str
    answer_summary: str = ""
    data: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[ColumnInfo] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    evaluation: Evaluation | None = None
    sql: str | None = None
    clarification: ClarificationInfo | None = None
    blocked: BlockedInfo | None = None
    error: ErrorInfo | None = None
    chart: ChartData | None = None
    table: TableData | None = None
    metadata: ResponseMetadata


class HealthComponent(BaseModel):
    status: Literal["ok", "degraded", "down"]
    detail: str = ""
    latency_ms: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    service: HealthComponent
    database: HealthComponent
    llm: HealthComponent
    model: str | None = None
    provider: str | None = None
    version: str
    timestamp: datetime


class SchemaColumn(BaseModel):
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False
    foreign_key: str | None = None
    description: str = ""
    sensitive: bool = False
    sample_values: list[str] = Field(default_factory=list)
    format: str = "text"
    label: str


class SchemaTable(BaseModel):
    name: str
    description: str = ""
    row_estimate: int | None = None
    columns: list[SchemaColumn] = Field(default_factory=list)


class DatasetSchema(BaseModel):
    id: str
    description: str = ""
    schema_name: str
    tables: list[SchemaTable] = Field(default_factory=list)
    refreshed_at: datetime | None = None


class SchemaResponse(BaseModel):
    default_dataset: str
    datasets: list[DatasetSchema]


class RefreshResponse(BaseModel):
    status: Literal["ok"] = "ok"
    datasets: list[str]
    refreshed_at: datetime
