from __future__ import annotations

import ipaddress
import logging
import socket
from urllib.parse import urlparse

import httpx

from .config import Settings
from .errors import CallbackError

logger = logging.getLogger(__name__)


async def validate_callback_url(url: str, settings: Settings) -> None:
    if not settings.callbacks_enabled:
        raise CallbackError("Callbacks are disabled", public_message="Callbacks are not enabled.")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise CallbackError("Invalid callback URL", public_message="The callback URL is invalid.")
    hostname = parsed.hostname.strip().lower()
    if settings.allow_private_callbacks:
        return
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise CallbackError(
            "Private callback target rejected",
            public_message="The callback URL must point to a public address.",
        )
    try:
        addresses = {
            info[4][0]
            for info in await _resolve(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        }
    except OSError as exc:
        raise CallbackError(
            "Callback hostname could not be resolved",
            public_message="The callback URL could not be resolved.",
        ) from exc
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if not ip.is_global:
            raise CallbackError(
                "Private callback target rejected",
                public_message="The callback URL must point to a public address.",
            )


async def _resolve(hostname: str, port: int) -> list[tuple]:
    import asyncio

    return await asyncio.to_thread(
        socket.getaddrinfo, hostname, port, type=socket.SOCK_STREAM
    )


async def send_callback(url: str, payload: dict, settings: Settings) -> bool:
    import hashlib
    import hmac
    import json

    body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "nl2sql-service/1.0",
        "X-TTQ-Event": "query.completed",
    }
    request_id = str(payload.get("request_id", ""))
    if request_id:
        headers["X-TTQ-Request-Id"] = request_id
    if settings.callback_signing_secret:
        signature = hmac.new(
            settings.callback_signing_secret.encode("utf-8"), body, hashlib.sha256
        ).hexdigest()
        headers["X-TTQ-Signature"] = f"sha256={signature}"
    try:
        async with httpx.AsyncClient(timeout=settings.callback_timeout_seconds) as client:
            response = await client.post(url, content=body, headers=headers)
        if response.status_code >= 400:
            logger.warning("Callback %s returned HTTP %s", url, response.status_code)
            return False
        return True
    except httpx.HTTPError as exc:
        logger.warning("Callback delivery failed: %s", exc)
        return False
