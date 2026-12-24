# backend/app/executors.py
"""
Shared thread pools for concurrency-safe load handling.

- request_executor: runs blocking process_query so the async event loop is not starved.
- parallel_executor: used for parallel work inside a request (session load, resolve+intent, per-product retrieval).
Bounded workers prevent thread explosion under 100+ concurrent users.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Cap concurrent blocking requests (process_query / stream workers). Override via CHAT_REQUEST_POOL_MAX_WORKERS.
_REQUEST_POOL_SIZE = _env_int(
    "CHAT_REQUEST_POOL_MAX_WORKERS",
    min(150, max(48, (os.cpu_count() or 4) * 5)),
)
_REQUEST_POOL_SIZE = max(8, min(150, _REQUEST_POOL_SIZE))

# Parallel work inside each request (session load, per-product retrieval, WARRANTY dual RAG). Override: CHAT_PARALLEL_POOL_MAX_WORKERS.
_PARALLEL_POOL_SIZE = _env_int(
    "CHAT_PARALLEL_POOL_MAX_WORKERS",
    min(96, max(24, (os.cpu_count() or 4) * 3)),
)
_PARALLEL_POOL_SIZE = max(4, min(150, _PARALLEL_POOL_SIZE))

_request_executor: Optional[ThreadPoolExecutor] = None
_parallel_executor: Optional[ThreadPoolExecutor] = None
_lock = threading.Lock()


def get_request_executor() -> ThreadPoolExecutor:
    """Executor for running full process_query (blocking). Use in async endpoint via run_in_executor."""
    global _request_executor
    if _request_executor is None:
        with _lock:
            if _request_executor is None:
                _request_executor = ThreadPoolExecutor(
                    max_workers=_REQUEST_POOL_SIZE,
                    thread_name_prefix="chat_req_",
                )
    return _request_executor


def get_parallel_executor() -> ThreadPoolExecutor:
    """Executor for parallel work inside a request (session load, resolve+intent, retrieval)."""
    global _parallel_executor
    if _parallel_executor is None:
        with _lock:
            if _parallel_executor is None:
                _parallel_executor = ThreadPoolExecutor(
                    max_workers=_PARALLEL_POOL_SIZE,
                    thread_name_prefix="chat_par_",
                )
    return _parallel_executor


def shutdown_executors(*, wait: bool = True) -> None:
    """Shutdown shared executors (e.g. on app shutdown)."""
    global _request_executor, _parallel_executor
    with _lock:
        if _request_executor is not None:
            _request_executor.shutdown(wait=wait)
            _request_executor = None
        if _parallel_executor is not None:
            _parallel_executor.shutdown(wait=wait)
            _parallel_executor = None
