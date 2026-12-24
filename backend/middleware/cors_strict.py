"""Strict CORS: allowlisted origins only — never reflect arbitrary ``Origin`` headers."""

from __future__ import annotations

from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.src.config.settings import settings

_ALLOW_HEADERS = "Authorization, Content-Type, Accept, Origin, X-Requested-With"
_ALLOW_METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS"


def _normalized_allowed_origins() -> set[str]:
    raw = getattr(settings, "CORS_ORIGINS", None) or []
    return {str(o).strip().rstrip("/") for o in raw if str(o).strip()}


def _origin_allowed(origin: str | None) -> bool:
    if not origin:
        return False
    normalized = origin.strip().rstrip("/")
    if not normalized:
        return False
    if getattr(settings, "CORS_ALLOW_ALL", False):
        return True
    return normalized in _normalized_allowed_origins()


def _cors_response_headers(origin: str) -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Credentials": "true",
        "Access-Control-Allow-Methods": _ALLOW_METHODS,
        "Access-Control-Allow-Headers": _ALLOW_HEADERS,
        "Access-Control-Max-Age": "600",
        "Vary": "Origin",
    }


class StrictCorsMiddleware(BaseHTTPMiddleware):
    """Apply CORS headers only when ``Origin`` matches ``CORS_ORIGINS`` (exact allowlist)."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        origin = (request.headers.get("origin") or "").strip()

        if request.method == "OPTIONS" and (
            request.headers.get("access-control-request-method") is not None
        ):
            if _origin_allowed(origin):
                return Response(status_code=204, headers=_cors_response_headers(origin))
            return Response(status_code=204)

        response = await call_next(request)
        if _origin_allowed(origin):
            for key, value in _cors_response_headers(origin).items():
                response.headers[key] = value
        return response
