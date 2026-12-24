# backend/src/generation/llm_throughput.py
"""Process-wide limit on concurrent LLM calls (invoke/stream/direct Google).

Under heavy k6 load, unbounded concurrent provider calls queue at the vendor and
inflate p95/p99 latency. A semaphore bounds in-process concurrency so extra load
waits locally instead of amplifying tail latency (and helps avoid connection
resets when combined with infra timeouts).

Configure with ``LLM_MAX_CONCURRENT_REQUESTS`` (see ``settings``).
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_sem: threading.Semaphore | None = None
_sem_capacity: int | None = None


def _read_capacity() -> int:
    try:
        from backend.src.config.settings import settings

        n = int(getattr(settings, "LLM_MAX_CONCURRENT_REQUESTS", 48) or 48)
    except Exception:
        n = 48
    return max(1, min(256, n))


def _get_sem() -> threading.Semaphore:
    global _sem, _sem_capacity
    cap = _read_capacity()
    if _sem is None or _sem_capacity != cap:
        with _lock:
            if _sem is None or _sem_capacity != cap:
                _sem = threading.Semaphore(cap)
                _sem_capacity = cap
                logger.info("LLM global concurrency semaphore initialized (max_concurrent=%s)", cap)
    return _sem


@contextmanager
def llm_global_slot() -> Iterator[None]:
    """Hold one LLM concurrency slot for the wrapped block (must surround entire invoke + finalize)."""
    sem = _get_sem()
    sem.acquire()
    try:
        yield
    finally:
        sem.release()
