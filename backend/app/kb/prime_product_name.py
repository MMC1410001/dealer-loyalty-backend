"""
Prime line short **product names** (I50, E50, D20, I15, N52, …).

These are marketing/catalog product identifiers — not pack-size SKUs from price lists.
Used to pair RAG chunks with the product the user asked about (e.g. avoid E50 context for an I50 question).
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Set

# Leading letter of Prime short product names before digits (I6, D20, I50, …)
_LETTERS = "diebncst"

PRIME_SHORT_NAME_PATTERN = re.compile(
    rf"(?i)\b(?:prime\s+)?([{_LETTERS}])(?:[\s-]+)?(\d{{1,3}})\b"
)

# Interior Prime codes typed as digits + letter SKU, e.g. "10+e50" → I10 + E50
_DIGIT_PLUS_LETTER_CODE = re.compile(
    rf"(?i)\b(10|20|30|40|50|60|70|80|90)\s*\+\s*([{_LETTERS}])(\d{{1,3}})\b"
)


def expand_prime_digit_plus_codes(text: str) -> str:
    """Normalize `10+e50`-style shorthands so short-name extraction and catalog see `I10 e50`."""
    if not (text or "").strip():
        return text or ""

    def _repl(m: re.Match) -> str:
        return f"I{m.group(1)} {m.group(2).lower()}{m.group(3)}"

    return _DIGIT_PLUS_LETTER_CODE.sub(_repl, text)

# Glued PDF / filename tokens: pis-i50-v4, d20-pis, i6-
_COMPACT_NAME_PATTERN = re.compile(rf"(?i)(?<![a-z0-9])([{_LETTERS}])(\d{{1,3}})(?![a-z0-9])")


def compact_product_token(letter: str, digits: str) -> str:
    """Normalized token for matching (e.g. i50, d20)."""
    return f"{letter.lower()}{digits}"


def extract_prime_short_names_from_text(text: str) -> Set[str]:
    """Tokens like i50, e50 from query or metadata text."""
    if not text:
        return set()
    text = expand_prime_digit_plus_codes(text)
    out: Set[str] = set()
    for m in PRIME_SHORT_NAME_PATTERN.finditer(text):
        out.add(compact_product_token(m.group(1), m.group(2)))
    for m in _COMPACT_NAME_PATTERN.finditer(text):
        out.add(compact_product_token(m.group(1), m.group(2)))
    return out


def extract_prime_short_names_from_product_name(name: str) -> Set[str]:
    if not name:
        return set()
    return extract_prime_short_names_from_text(name.replace("_", " ").replace("-", " "))


# Scan enough body text to catch product names in-page when filename / Qdrant product_name is wrong.
_CHUNK_BODY_SIGNAL_MAX_CHARS = 3200


def _chunk_body_sample_for_signals(chunk: Any) -> str:
    raw = (getattr(chunk, "text", None) or "").strip()
    if not raw:
        return ""
    if len(raw) > _CHUNK_BODY_SIGNAL_MAX_CHARS:
        raw = raw[:_CHUNK_BODY_SIGNAL_MAX_CHARS]
    try:
        from backend.src.generation.pdf_text_spacing import normalize_pdf_extract_spacing

        raw = normalize_pdf_extract_spacing(raw)
    except Exception:
        pass
    return raw


def chunk_signals_prime_short_names(chunk: Any) -> Set[str]:
    """
    Short product names for this chunk: metadata (path, product fields) **and** a prefix of body text.

    Ingestion often attaches the wrong file or product label to a slice (e.g. PDF internal name
    vs. real PIS product). Matching only metadata drops or deprioritizes valid I50 content —
    body text must participate in the same way as metadata.
    """
    parts: List[str] = []
    fn = getattr(chunk, "file_name", None) or ""
    pn = getattr(chunk, "product_name", None) or ""
    parts.append(fn)
    parts.append(pn)
    payload = getattr(chunk, "payload", None) or {}
    if isinstance(payload, dict):
        parts.append(str(payload.get("product_name") or ""))
        parts.append(str(payload.get("product_id") or ""))
        parts.append(str(payload.get("baseproduct_id") or ""))
    meta_blob = " ".join(parts)
    out = extract_prime_short_names_from_text(meta_blob) if meta_blob.strip() else set()
    body = _chunk_body_sample_for_signals(chunk)
    if body.strip():
        out |= extract_prime_short_names_from_text(body)
    return out


def allowed_prime_short_names_for_context(query: str, resolved_products: Optional[List[Any]]) -> Set[str]:
    """Union of short-name tokens from the query and resolved catalog product names."""
    names = extract_prime_short_names_from_text(query or "")
    for p in resolved_products or []:
        pname = getattr(p, "product_name", None) or ""
        if isinstance(p, dict):
            pname = p.get("product_name") or ""
        names |= extract_prime_short_names_from_product_name(str(pname))
    return names


def filter_rag_chunks_by_prime_product_name(
    chunks: List[Any],
    query: str,
    resolved_products: Optional[List[Any]],
) -> List[Any]:
    """
    Drop PIS/brochure/warranty chunks whose metadata clearly refers to a different
    short product name than the user asked for (when we have explicit name tokens).
    """
    if not chunks:
        return chunks
    allowed = allowed_prime_short_names_for_context(query, resolved_products)
    if not allowed:
        return chunks
    doc_types = {"pis", "brochure", "warranty"}
    out: List[Any] = []
    for c in chunks:
        dt = (getattr(c, "document_type", None) or "").lower()
        if dt not in doc_types:
            out.append(c)
            continue
        sig = chunk_signals_prime_short_names(c)
        if not sig:
            out.append(c)
            continue
        if sig & allowed:
            out.append(c)
        # Metadata points at another product (e.g. E50 excerpt for I50-only question) — drop chunk.
    if not out:
        import logging

        logging.getLogger(__name__).warning(
            "prime_product_name filter removed all chunks (allowed=%s); keeping originals",
            sorted(allowed),
        )
        return chunks
    return out


# Backward-compatible names (older code said "sku"; these are product name tokens)
compact_sku = compact_product_token
extract_prime_skus_from_text = extract_prime_short_names_from_text
extract_prime_skus_from_product_name = extract_prime_short_names_from_product_name
chunk_prime_sku_signals = chunk_signals_prime_short_names
allowed_prime_skus_for_context = allowed_prime_short_names_for_context
filter_rag_chunks_by_prime_sku = filter_rag_chunks_by_prime_product_name
