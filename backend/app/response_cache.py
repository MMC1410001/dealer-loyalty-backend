"""In-process TTL cache for identical router+composer answers (ACMESALES repeat queries).

Keyed by persona, normalized query fingerprint, resolved product ids, and intents.
Not shared across processes — for single-instance or sticky-session deployments.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple


class ResponseTTLCache:
    def __init__(self, max_entries: int = 256, ttl_seconds: float = 120.0) -> None:
        self._max = max(16, int(max_entries))
        self._ttl = float(ttl_seconds)
        self._data: OrderedDict[str, Tuple[float, Dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not key:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            exp, payload = item
            if exp < now:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return dict(payload)

    def set(self, key: str, payload: Dict[str, Any]) -> None:
        if not key or not payload:
            return
        now = time.monotonic()
        exp = now + self._ttl
        with self._lock:
            self._data[key] = (exp, dict(payload))
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


_cache_singleton: Optional[ResponseTTLCache] = None
_cache_lock = threading.Lock()
_cache_params: Optional[Tuple[int, float]] = None


def get_response_cache() -> ResponseTTLCache:
    """Singleton; max entries and TTL read from settings on first use."""
    global _cache_singleton, _cache_params
    try:
        from backend.src.config.settings import settings as s

        max_e = int(getattr(s, "RESPONSE_CACHE_MAX_ENTRIES", 256))
        ttl = float(getattr(s, "RESPONSE_CACHE_TTL_SECONDS", 120.0))
    except Exception:
        max_e, ttl = 256, 120.0
    params = (max_e, ttl)
    with _cache_lock:
        if _cache_singleton is None or _cache_params != params:
            _cache_singleton = ResponseTTLCache(max_entries=max_e, ttl_seconds=ttl)
            _cache_params = params
        return _cache_singleton


def build_router_response_cache_key(
    persona: str,
    effective_query: str,
    intents: List[str],
    resolved_product_ids: List[str],
    resolved_flags: Dict[str, Any],
) -> Optional[str]:
    """Return None if this turn must not be cached (follow-up / special flows).

    Only single-intent PRICING / REWARDS / SHADES_BASES — same scope as composer LLM short-circuit.
    """
    if resolved_flags.get("generic_paint_quantity_example") or resolved_flags.get(
        "paint_quantity_product_switch_followup"
    ):
        return None
    q = " ".join((effective_query or "").lower().split())[:800]
    if not q or len(q) < 4:
        return None
    if len(intents) != 1:
        return None
    if intents[0] not in ("PRICING", "REWARDS", "SHADES_BASES"):
        return None
    pids = sorted({str(p).strip() for p in (resolved_product_ids or []) if str(p).strip()})
    raw = json.dumps(
        {
            "persona": (persona or "dealer").lower(),
            "q": q,
            "intents": sorted(intents or []),
            "pids": pids,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
