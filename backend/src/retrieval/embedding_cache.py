# backend/src/retrieval/embedding_cache.py
"""Thread-safe TTL + LRU cache for query embeddings.

Under concurrent load, identical or repeated queries avoid duplicate provider calls.
Cache key is exact stripped query text + model id (no normalization) so semantics stay identical.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

_lock = threading.Lock()
_cache: "OrderedDict[str, Tuple[float, tuple]]" = OrderedDict()


def _cache_params() -> Tuple[bool, int, float]:
    try:
        from backend.src.config.settings import settings

        enabled = getattr(settings, "EMBEDDING_QUERY_CACHE_ENABLED", True)
        max_entries = int(getattr(settings, "EMBEDDING_QUERY_CACHE_MAX_ENTRIES", 4096))
        ttl = float(getattr(settings, "EMBEDDING_QUERY_CACHE_TTL_SECONDS", 300.0))
        return enabled, max(16, min(50_000, max_entries)), max(30.0, min(86400.0, ttl))
    except Exception:
        return True, 4096, 300.0


def cached_embed_query(
    embeddings: Any,
    query: str,
    *,
    model_key: str,
    truncate_to: Optional[int] = None,
) -> List[float]:
    """Return embedding vector for ``query``, using in-process cache when enabled."""
    enabled, max_entries, ttl_sec = _cache_params()
    if not enabled:
        vec = embeddings.embed_query(query)
        if truncate_to is not None and len(vec) > truncate_to:
            vec = vec[:truncate_to]
        return list(vec)

    key = f"{model_key}\0{query.strip()}"
    now = time.monotonic()

    with _lock:
        ent = _cache.get(key)
        if ent is not None:
            ts, tup = ent
            if now - ts <= ttl_sec:
                _cache.move_to_end(key)
                return list(tup)
            del _cache[key]

    vec = embeddings.embed_query(query)
    if truncate_to is not None and len(vec) > truncate_to:
        vec = vec[:truncate_to]
    tup = tuple(float(x) for x in vec)

    with _lock:
        _cache[key] = (now, tup)
        _cache.move_to_end(key)
        while len(_cache) > max_entries:
            _cache.popitem(last=False)

    return list(tup)
