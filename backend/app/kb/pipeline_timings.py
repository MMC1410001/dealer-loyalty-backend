# backend/app/kb/pipeline_timings.py
"""Per-request pipeline timings stored in thread-local state.

Safe for :class:`concurrent.futures.ThreadPoolExecutor` chat workers: each
``process_query`` runs to completion on one thread before the next task reuses it.

Tracks:
- Wall time spent inside Qdrant ``query_points`` (summed if multiple calls).
- Wall time spent inside SQLite ``execute`` / ``executemany`` / ``executescript``
  on the KB JSON index connection.
- Streaming time-to-first-chunk (ms from the same ``perf_counter`` origin as
  ``total_time_ms``) when the first non-empty model delta is emitted.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

_tls = threading.local()


def reset_pipeline_timings(request_start_perf: float) -> None:
    """Call once at the start of a chat request (same instant as ``total_time_ms`` clock)."""
    _tls.request_start = float(request_start_perf)
    _tls.qdrant_ms = 0
    _tls.sqlite_ms = 0
    _tls.stream_ttfc_ms: Optional[int] = None


def record_qdrant_query_ms(ms: int) -> None:
    """Add Qdrant client ``query_points`` wall time (milliseconds)."""
    if ms <= 0:
        return
    _tls.qdrant_ms = int(getattr(_tls, "qdrant_ms", 0)) + int(ms)


def record_sqlite_query_ms(ms: int) -> None:
    """Add SQLite statement wall time for KB index queries (milliseconds)."""
    if ms <= 0:
        return
    _tls.sqlite_ms = int(getattr(_tls, "sqlite_ms", 0)) + int(ms)


def mark_stream_first_non_empty_chunk() -> None:
    """Record time-to-first-chunk once, when the first non-empty streamed text arrives."""
    if getattr(_tls, "stream_ttfc_ms", None) is not None:
        return
    t0 = getattr(_tls, "request_start", None)
    if t0 is None:
        return
    _tls.stream_ttfc_ms = int((time.perf_counter() - t0) * 1000)


def pipeline_timings_for_response() -> Dict[str, Any]:
    """Fields to merge into chat API responses (read-only; does not clear TLS)."""
    return {
        "qdrant_vector_query_time_ms": int(getattr(_tls, "qdrant_ms", 0) or 0),
        "sqlite_index_query_time_ms": int(getattr(_tls, "sqlite_ms", 0) or 0),
        "stream_time_to_first_chunk_ms": getattr(_tls, "stream_ttfc_ms", None),
    }
