"""Global security response headers (CSP, HSTS, cache control, clickjacking)."""

from __future__ import annotations

from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.src.config.settings import settings

# VAPT 5.9 — single canonical values; middleware strips prior copies to avoid duplicates.
_SECURITY_HEADER_NAMES = frozenset(
    {
        "strict-transport-security",
        "content-security-policy",
        "x-frame-options",
        "x-content-type-options",
        "referrer-policy",
        "permissions-policy",
        "cache-control",
        "pragma",
    }
)

_API_CACHE_CONTROL = "no-store, no-cache, must-revalidate"

# Canonical value for nginx/ingress when SECURITY_EDGE_OWNS_TRANSPORT_HEADERS=true (VAPT 5.9).
CANONICAL_HSTS_VALUE = "max-age=31536000; includeSubDomains; preload"


def _is_api_path(path: str) -> bool:
    return path.startswith("/api/") or path in ("/openapi.json", "/docs", "/redoc")


def _hardened_csp() -> str:
    frame = (getattr(settings, "SECURITY_FRAME_ANCESTORS", "") or "none").strip() or "none"
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        f"frame-ancestors '{frame}'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )


def _edge_owns_transport_headers() -> bool:
    return bool(getattr(settings, "SECURITY_EDGE_OWNS_TRANSPORT_HEADERS", False))


def _hsts_value() -> str | None:
    if _edge_owns_transport_headers():
        return None
    if not getattr(settings, "SECURITY_HSTS_ENABLED", True):
        return None
    max_age = int(getattr(settings, "SECURITY_HSTS_MAX_AGE", 31536000) or 31536000)
    parts = [f"max-age={max_age}"]
    if getattr(settings, "SECURITY_HSTS_INCLUDE_SUBDOMAINS", True):
        parts.append("includeSubDomains")
    if getattr(settings, "SECURITY_HSTS_PRELOAD", True):
        parts.append("preload")
    return "; ".join(parts)


def _security_header_values(path: str) -> dict[str, str]:
    headers = {
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": _hardened_csp(),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    }
    hsts = _hsts_value()
    if hsts:
        headers["Strict-Transport-Security"] = hsts
    if _is_api_path(path) and getattr(settings, "SECURITY_API_NO_STORE", True):
        headers["Cache-Control"] = _API_CACHE_CONTROL
    return headers


def _strip_existing_security_headers(response: Response) -> None:
    for name in list(response.headers.keys()):
        if name.lower() in _SECURITY_HEADER_NAMES:
            del response.headers[name]


def _apply_security_headers(response: Response, path: str) -> None:
    _strip_existing_security_headers(response)
    for key, value in _security_header_values(path).items():
        response.headers[key] = value


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach security headers on every API response."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        if getattr(settings, "SECURITY_HEADERS_ENABLED", True):
            _apply_security_headers(response, request.url.path)
        return response
