from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent


def _resolve(path_value: str, default_base: Path = BACKEND_DIR) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(path_value)))
    if not path.is_absolute():
        path = default_base / path
    return path.resolve()


class Settings(BaseSettings):
    """Runtime configuration.

    Every value can be overridden with environment variables or a ``.env`` file.
    See ``.env.example`` for the full documented list.
    """

    model_config = SettingsConfigDict(
        env_file=(PROJECT_DIR / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ service
    app_name: str = "Natural Language to SQL Query Service"
    environment: Literal["development", "test", "production"] = "development"
    api_keys: str = "dev-key-change-me"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"
    request_timeout_seconds: int = 120

    # ----------------------------------------------------------------- database
    # Data database: the user data the LLM queries (introspection, reads,
    # admin writes). The admin UI can override this at runtime — see
    # RuntimeConfigStore. This is the ONLY database the UI configures.
    database_url: str = "postgresql://ttq_readonly:ttq_readonly@localhost:5432/ttq_demo"
    # Application database: Querywise's own tables (users, hidden-column
    # restrictions). Fixed at deployment time via .env; never editable in
    # the UI. When empty, the data database is used as a single-DB fallback.
    app_database_url: str = ""
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10
    db_connect_timeout_seconds: int = 5
    db_schema_refresh_seconds: int = 300
    db_statement_timeout_ms: int = 10_000

    # ------------------------------------------------------------------- schema
    schema_config_path: str = "config/schema.json"
    schema_max_tables_in_prompt: int = 12
    schema_include_sample_values: bool = True
    # When true (default), datasets are auto-discovered from the connected
    # DATA database: one dataset per eligible schema, created live after an
    # admin connects a new database. schema.json then only supplies optional
    # labels/descriptions/sensitivity overlays matched by schema+table name.
    dynamic_datasets: bool = True

    # ------------------------------------------------------- auth / admin UI
    # Runtime config persisted by the admin UI (database URL override, JWT
    # secret). Relative to the backend/ directory unless absolute.
    app_config_path: str = "config/app_config.json"
    # JWT signing secret. Leave empty to use (and persist) a generated one in
    # the runtime config file above.
    jwt_secret: str = ""
    jwt_expiry_seconds: int = 28_800
    # First-run bootstrap account, seeded into the connected database only
    # when its user table is empty. Change the password after first login.
    bootstrap_admin_username: str = "admin"
    bootstrap_admin_password: str = "admin123"
    # Schema that holds the application tables (users). Never exposed to NL.
    app_schema_name: str = "ttq_app"
    # Allow administrators to ask write questions in the chat. Normal users
    # and API keys are always read-only regardless of this setting.
    admin_write_enabled: bool = True

    # ---------------------------------------------------------------------- llm
    llm_provider: Literal["ollama", "openai", "mock"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 900
    llm_timeout_seconds: int = 90
    llm_api_key: str = ""
    llm_disable_thinking: bool = True
    llm_health_timeout_seconds: int = 3

    # ------------------------------------------------------------------ prompts
    max_question_length: int = 1_000
    generation_retries: int = 2
    sql_correction_retries: int = 1
    max_rows: int = 500
    query_timeout_ms: int = 10_000

    # --------------------------------------------------------------- evaluation
    evaluation_enabled: bool = True
    semantic_evaluation_enabled: bool = True
    consistency_check_enabled: bool = False
    evaluation_failure_behavior: Literal["best_effort", "fail"] = "best_effort"
    evaluation_retry_on_fail: bool = True

    # ----------------------------------------------------------------- sessions
    session_ttl_seconds: int = 3_600
    session_max_turns: int = 6

    # -------------------------------------------------------------------- audit
    audit_log_enabled: bool = True
    audit_log_path: str = "logs/audit.jsonl"

    # ---------------------------------------------------------------- callbacks
    callbacks_enabled: bool = True
    allow_private_callbacks: bool = False
    callback_timeout_seconds: int = 15
    callback_signing_secret: str = ""

    # ----------------------------------------------------------------- inferred
    @field_validator("llm_temperature")
    @classmethod
    def _temperature_range(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("llm_temperature must be between 0 and 2")
        return value

    @property
    def api_key_map(self) -> dict[str, str]:
        """Parse ``key`` or ``key:client-name`` comma separated values."""
        mapping: dict[str, str] = {}
        for raw in self.api_keys.split(","):
            entry = raw.strip()
            if not entry:
                continue
            if ":" in entry:
                key, name = entry.split(":", 1)
                mapping[key.strip()] = name.strip() or "client"
            else:
                mapping[entry] = "client"
        return mapping

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def schema_config_file(self) -> Path:
        return _resolve(self.schema_config_path)

    @property
    def app_config_file(self) -> Path:
        return _resolve(self.app_config_path)

    @property
    def audit_log_file(self) -> Path:
        return _resolve(self.audit_log_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
