"""Optional Bearer JWT gate for product API routes (chat, voice, feedback).

**Protected path prefixes** (when ``API_REQUIRE_JWT`` is true): ``/api/chat``, ``/api/voice``, ``/api/feedback``.
**Session profile** (when ``API_JWT_SECRET`` is set): ``GET /api/auth/me``, ``POST /api/auth/logout``.
**Never gated**: other ``/api/auth/*``, ``/health``, ``/``, ``/info``, OpenAPI URLs, ``OPTIONS`` (CORS preflight).

**Request state** (set after successful decode): ``request.state.api_user_id``, ``api_persona``, ``api_username`` —
read by chat routes to override query/body identity.

**QA**
- **401** JSON ``detail``: missing/invalid Bearer, or expired/invalid signature.
- **503** JSON ``detail``: enforcement on but ``API_JWT_SECRET`` empty.

**Related**: ``backend.security.api_jwt`` (mint/verify), ``backend.routers.auth`` (token issuance on verify-otp).
"""

from __future__ import annotations

import logging
from typing import Awaitable, Callable

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from jwt.exceptions import InvalidTokenError
from starlette.middleware.base import BaseHTTPMiddleware

from backend.security.api_jwt import decode_access_token
from backend.security.auth_cookies import auth_cookie_name
from backend.security.token_revocation import is_token_version_valid
from backend.security.user_profile import attach_user_profile_to_request
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

_PROTECTED_PREFIXES = ("/api/chat", "/api/voice", "/api/feedback")
_AUTH_SESSION_PATHS = frozenset({"/api/auth/me", "/api/auth/logout"})


def _public_path(path: str) -> bool:
    if path in ("/", "/health", "/info", "/docs", "/redoc", "/openapi.json"):
        return True
    if path.startswith("/openapi") or path.startswith("/static"):
        return True
    if path.startswith("/api/auth") and path not in _AUTH_SESSION_PATHS:
        return True
    return False


def _needs_protection(path: str) -> bool:
    if path in _AUTH_SESSION_PATHS:
        return True
    return any(path == p or path.startswith(p + "/") for p in _PROTECTED_PREFIXES)


def _extract_bearer(request: Request) -> str | None:
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    cookie_name = auth_cookie_name()
    cookie_token = (request.cookies.get(cookie_name) or "").strip()
    return cookie_token or None


def _attach_identity_from_payload(request: Request, payload: dict) -> JSONResponse | None:
    user_id = str(payload.get("sub", ""))
    if not user_id:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Invalid or expired access token"},
        )
    if (
        (getattr(settings, "API_JWT_PUBLIC_KEY_PEM", "") or "").strip()
        or (getattr(settings, "API_JWT_SECRET", "") or "").strip()
    ):
        tv = payload.get("tv")
        if not is_token_version_valid(user_id, int(tv) if tv is not None else None):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Access token has been revoked"},
            )
    request.state.api_user_id = user_id
    tv = payload.get("tv")
    if tv is not None:
        try:
            request.state.api_token_version = int(tv)
        except (TypeError, ValueError):
            pass
    attach_user_profile_to_request(request, user_id)
    return None


class ApiJwtAuthMiddleware(BaseHTTPMiddleware):
    """When ``API_REQUIRE_JWT`` is true, require a valid Bearer JWT on chat/voice/feedback."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not getattr(settings, "API_REQUIRE_JWT", False):
            self._attach_optional_jwt_state(request)
            return await call_next(request)

        path = request.url.path
        if request.method == "OPTIONS" or _public_path(path) or not _needs_protection(path):
            return await call_next(request)

        alg = (getattr(settings, "API_JWT_ALGORITHM", "") or "RS256").strip().upper()
        if alg in ("RS256", "ES256"):
            pub = (getattr(settings, "API_JWT_PUBLIC_KEY_PEM", "") or "").strip()
            if not pub:
                logger.error("API_REQUIRE_JWT is enabled but API_JWT_PUBLIC_KEY_PEM is empty")
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "API authentication is not configured"},
                )
        else:
            secret = (getattr(settings, "API_JWT_SECRET", "") or "").strip()
            if not secret:
                logger.error("API_REQUIRE_JWT is enabled but API_JWT_SECRET is empty")
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "API authentication is not configured"},
                )

        token = _extract_bearer(request)
        if not token:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Missing or invalid Authorization bearer token"},
            )
        try:
            payload = decode_access_token(token)
        except InvalidTokenError:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or expired access token"},
            )

        denied = _attach_identity_from_payload(request, payload)
        if denied is not None:
            return denied
        return await call_next(request)

    def _attach_optional_jwt_state(self, request: Request) -> None:
        """If a Bearer token is present and valid, attach identity (prefer JWT over query params)."""
        path = request.url.path
        if request.method == "OPTIONS" or _public_path(path):
            return
        if not _needs_protection(path) and path not in _AUTH_SESSION_PATHS:
            return
        alg = (getattr(settings, "API_JWT_ALGORITHM", "") or "RS256").strip().upper()
        if alg in ("RS256", "ES256"):
            if not (getattr(settings, "API_JWT_PUBLIC_KEY_PEM", "") or "").strip():
                return
        else:
            if not (getattr(settings, "API_JWT_SECRET", "") or "").strip():
                return
        token = _extract_bearer(request)
        if not token:
            return
        try:
            payload = decode_access_token(token)
        except InvalidTokenError:
            return
        _attach_identity_from_payload(request, payload)
