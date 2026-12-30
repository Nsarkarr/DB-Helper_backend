from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .errors import AuthenticationError

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthContext:
    client_id: str
    api_key: str


def _extract_token(request: Request, credentials: HTTPAuthorizationCredentials | None) -> str | None:
    if credentials and credentials.scheme.lower() == "bearer":
        return credentials.credentials
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    return None


def authenticate(
    request: Request,
    settings: Settings,
    credentials: HTTPAuthorizationCredentials | None = None,
) -> AuthContext:
    token = _extract_token(request, credentials)
    if not token:
        raise AuthenticationError()
    for key, client_id in settings.api_key_map.items():
        if hmac.compare_digest(token, key):
            return AuthContext(client_id=client_id, api_key=token)
    raise AuthenticationError()


async def require_auth(request: Request) -> AuthContext:
    settings: Settings = request.app.state.settings
    # HTTPBearer is intentionally re-used so OpenAPI advertises the security scheme.
    credentials = await _bearer(request)
    return authenticate(request, settings, credentials)
