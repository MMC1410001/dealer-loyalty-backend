"""Detect whether a warranty question needs full schedule tables vs a short summary."""

from __future__ import annotations

# User explicitly asked for claim schedules / parameters — not a simple "what is the warranty" ask.
_WARRANTY_DETAIL_PHRASES = (
    "replacement cost",
    "replacement schedule",
    "replacement coverage",
    "warranty scope",
    "claim procedure",
    "claims procedure",
    "how to claim",
    "warranty exclusion",
    "exclusions",
    "warranty parameter",
    "parameter table",
    "chalking",
    "flaking",
    "peeling",
    "shade fading",
    "fungal growth",
    "defect table",
    "schedule table",
    "topcoat system",
    "year of the claim",
    "percentage of replacement",
)

# RAG excerpt markers for year-by-year % replacement tables (not headline warranty period).
_RAG_SCHEDULE_MARKERS = (
    "replacement cost schedule",
    "replacement cost coverage",
    "percentage of replacement cost",
    "year of the claim",
    "warranty parameter",
    "chalking",
    "flaking",
    "peeling",
    "e50 topcoat",
    "e70 topcoat",
    "e90 topcoat",
)


def warranty_query_wants_schedule_detail(query: str) -> bool:
    """True when the user asked for schedules, claim %, parameters, or exclusions."""
    ql = (query or "").lower()
    return any(p in ql for p in _WARRANTY_DETAIL_PHRASES)


def warranty_query_summary_only(query: str, *, explicit_warranty: bool) -> bool:
    """True for simple 'give X warranty' / 'warranty for Y' without schedule detail."""
    return bool(explicit_warranty) and not warranty_query_wants_schedule_detail(query)


def rag_warranty_chunk_is_schedule_table(text: str) -> bool:
    """True when a warranty RAG chunk is mainly replacement-cost / parameter tables."""
    t = (text or "").lower()
    if not t.strip():
        return False
    hits = sum(1 for m in _RAG_SCHEDULE_MARKERS if m in t)
    if hits >= 2:
        return True
    if "replacement cost" in t and ("topcoat" in t or "0-1" in t or "11-12" in t):
        return True
    return False
