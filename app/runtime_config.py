from __future__ import annotations

import json
import logging
import secrets
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .config import Settings

logger = logging.getLogger(__name__)


def mask_database_url(url: str) -> str:
    """Replace the password in a database URL with ``****`` for display."""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "****"
    if not parts.password:
        return url
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    userinfo = f"{parts.username or ''}:****"
    netloc = f"{userinfo}@{host}" if host else userinfo
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class RuntimeConfigStore:
    """Admin-managed runtime configuration persisted next to ``schema.json``.

    Holds the database URL override and the JWT signing secret so an
    administrator can reconfigure the service from the UI without touching
    ``.env``. The file is gitignored and contains a password, so the API only
    ever returns the masked URL.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._path: Path = settings.app_config_file
        self._data: dict = {}
        self._load()
        if not self.jwt_secret:
            self._data["jwt_secret"] = secrets.token_hex(32)
            self._save()

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        try:
            if self._path.exists():
                raw = self._path.read_text(encoding="utf-8")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    self._data = parsed
        except Exception:  # noqa: BLE001 - fall back to env configuration
            logger.exception("Could not read runtime config %s; using defaults", self._path)
            self._data = {}

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            tmp.replace(self._path)
        except Exception:  # noqa: BLE001
            logger.exception("Could not persist runtime config to %s", self._path)

    # --------------------------------------------------------------- database
    @property
    def has_database_override(self) -> bool:
        return bool(self._data.get("database_url"))

    def effective_database_url(self) -> str:
        return str(self._data.get("database_url") or self._settings.database_url)

    def masked_database_url(self) -> str:
        return mask_database_url(self.effective_database_url())

    def set_database_url(self, url: str) -> None:
        self._data["database_url"] = url.strip()
        self._save()

    # ------------------------------------------------------------------- jwt
    @property
    def jwt_secret(self) -> str:
        if self._settings.jwt_secret:
            return self._settings.jwt_secret
        return str(self._data.get("jwt_secret") or "")
