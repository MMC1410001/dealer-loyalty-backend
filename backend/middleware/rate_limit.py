"""Per-IP sliding-window rate limiting (in-process).

**Behavior**
- Only active when ``ENABLE_RATE_LIMIT`` is true in settings.
- Skips ``/``, ``/health``, ``/info``, OpenAPI and static paths so probes and docs stay usable.
- Keyed by resolved client IP (``X-Forwarded-For`` first hop, then ``X-Real-IP``, then socket).

**QA**: **429** with JSON body `error` / `message` when the window is exceeded. Limits are not shared across
multiple worker processes unless you add Redis (see class docstring).
"""

import logging
import threading
import time
from collections import defaultdict, deque
from typing import Awaitable, Callable, Deque, Dict

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)


def _path_rate_limit(path: str) -> tuple[int | None, int]:
    """Return (limit, window_seconds) for sensitive auth paths, else (None, 60)."""
    if path == "/api/auth/verify-otp":
        limit = int(getattr(settings, "OTP_VERIFY_IP_RATE_LIMIT", 10) or 10)
        window = int(getattr(settings, "OTP_VERIFY_IP_RATE_WINDOW_SECONDS", 300) or 300)
        return limit, window
    if path == "/api/auth/request-otp":
        limit = int(getattr(settings, "OTP_REQUEST_IP_RATE_LIMIT", 15) or 15)
        window = int(getattr(settings, "OTP_REQUEST_IP_RATE_WINDOW_SECONDS", 300) or 300)
        return limit, window
    return None, 60


def client_ip_from_request(request: Request) -> str:
    """Resolve client IP behind reverse proxies/load balancers."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    x_real_ip = request.headers.get("x-real-ip", "").strip()
    if x_real_ip:
        return x_real_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class _InMemorySlidingWindowLimiter:
    """Per-process rate limit (not shared across workers). Use Redis for multi-worker production."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        self._limit = limit
        self._window = float(window_seconds)
        self._by_key: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_rate_limited(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            q = self._by_key[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._limit:
                return True
            q.append(now)
            return False


_path_limiters: dict[str, _InMemorySlidingWindowLimiter] = {}


def _get_path_limiter(path: str, limit: int, window: int) -> _InMemorySlidingWindowLimiter:
    key = f"{path}:{limit}:{window}"
    if key not in _path_limiters:
        _path_limiters[key] = _InMemorySlidingWindowLimiter(limit, window)
    return _path_limiters[key]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Starlette middleware: optional global request cap per IP per rolling window.

    **Env**: ``ENABLE_RATE_LIMIT``, ``DEFAULT_RATE_LIMIT`` (requests per ``window`` seconds, default 60s window).

    **Limitation**: Uses in-memory storage — each Uvicorn/gunicorn worker has its own counters.
    """

    def __init__(
        self,
        app,
        limit: int | None = None,
        window: int = 60,
    ):
        super().__init__(app)
        self.limit = limit if limit is not None else settings.DEFAULT_RATE_LIMIT
        self.window = window
        self._memory_limiter = _InMemorySlidingWindowLimiter(self.limit, self.window)

    def _should_skip(self, request: Request) -> bool:
        p = request.url.path
        if p in ("/", "/health", "/info", "/docs", "/redoc", "/openapi.json"):
            return True
        if p.startswith("/openapi") or p.startswith("/static"):
            return True
        return False

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not settings.ENABLE_RATE_LIMIT or self._should_skip(request):
            return await call_next(request)

        client_ip = client_ip_from_request(request)
        path = request.url.path
        path_limit, path_window = _path_rate_limit(path)
        if path_limit is not None:
            key = f"rate_limit:{path}:{client_ip}"
            limiter = _get_path_limiter(path, path_limit, path_window)
            if limiter.is_rate_limited(key):
                logger.warning("Path rate limit exceeded for %s IP: %s", path, client_ip)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "error": "Too Many Requests",
                        "message": (
                            f"Rate limit of {path_limit} requests per {path_window}s exceeded."
                        ),
                    },
                )
            return await call_next(request)

        key = f"rate_limit:{client_ip}"
        try:
            if self._memory_limiter.is_rate_limited(key):
                logger.warning("Rate limit exceeded for IP: %s", client_ip)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "error": "Too Many Requests",
                        "message": (
                            f"Rate limit of {self.limit} requests per {self.window}s exceeded."
                        ),
                    },
                )
        except Exception as e:
            logger.error("Error in rate limiting middleware: %s", e)
            return await call_next(request)

        return await call_next(request)
