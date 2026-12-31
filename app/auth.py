from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .errors import AuthenticationError, ForbiddenError
from .security import decode_access_token

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthContext:
    client_id: str
    api_key: str = ""
    username: str | None = None
    role: str = "user"  # "admin" | "user" (API keys are always "user")
    via: str = "api_key"  # "api_key" | "jwt"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin" and self.via == "jwt"


def _extract_token(request: Request, credentials: HTTPAuthorizationCredentials | None) -> str | None:
    if credentials and credentials.scheme.lower() == "bearer":
        return credentials.credentials
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    return None


def _jwt_secret(request: Request) -> str:
    store = getattr(request.app.state, "runtime_config", None)
    if store is not None:
        return store.jwt_secret
    return request.app.state.settings.jwt_secret


def authenticate(
    request: Request,
    settings: Settings,
    credentials: HTTPAuthorizationCredentials | None = None,
) -> AuthContext:
    token = _extract_token(request, credentials)
    if not token:
        raise AuthenticationError()

    # 1) Login session token (JWT issued by /v1/auth/login).
    secret = _jwt_secret(request)
    if secret:
        payload = decode_access_token(token, secret)
        if payload is not None:
            username = str(payload.get("sub") or "")
            role = str(payload.get("role") or "user")
            if role not in {"admin", "user"}:
                role = "user"
            return AuthContext(
                client_id=username,
                api_key="",
                username=username,
                role=role,
                via="jwt",
            )

    # 2) Legacy API key — always a read-only "user" identity.
    for key, client_id in settings.api_key_map.items():
        if hmac.compare_digest(token, key):
            return AuthContext(client_id=client_id, api_key=token, role="user", via="api_key")
    raise AuthenticationError()


async def require_auth(request: Request) -> AuthContext:
    settings: Settings = request.app.state.settings
    # HTTPBearer is intentionally re-used so OpenAPI advertises the security scheme.
    credentials = await _bearer(request)
    return authenticate(request, settings, credentials)


async def require_admin(request: Request) -> AuthContext:
    auth = await require_auth(request)
    if not auth.is_admin:
        raise ForbiddenError()
    return auth
