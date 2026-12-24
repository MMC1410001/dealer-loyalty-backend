"""Strip identifying/compression headers from API responses (banner grabbing, BREACH mitigation)."""

from __future__ import annotations

from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.src.config.settings import settings

_STRIP_HEADERS = frozenset(
    {
        "server",
        "x-powered-by",
        "x-aspnet-version",
        "x-aspnetmvc-version",
    }
)


class ResponseHardeningMiddleware(BaseHTTPMiddleware):
    """Remove server banners and optional compression on sensitive responses."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        for name in list(response.headers.keys()):
            if name.lower() in _STRIP_HEADERS:
                del response.headers[name]
        if getattr(settings, "DISABLE_API_RESPONSE_COMPRESSION", True):
            for enc in ("content-encoding", "content-length"):
                if enc in response.headers:
                    del response.headers[enc]
        return response
