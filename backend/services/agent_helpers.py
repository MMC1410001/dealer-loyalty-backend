import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def _last_products_to_display_names(last_products: List[Any], catalog: Any) -> List[str]:
    """Resolve last_products (baseproduct_id or 'id|name') to displayable product names."""
    if not last_products or not catalog:
        return []
    by_id = getattr(catalog, "_by_id", {})
    names: List[str] = []
    for product in last_products:
        token = str(product).strip()
        if "|" in token:
            names.append(token.split("|", 1)[1].strip() or token.split("|", 1)[0])
            continue
        entry = by_id.get(token)
        if entry:
            names.append(entry.get("baseProductName") or entry.get("product_name") or token)
            continue
        matched_name = None
        token_upper = token.upper()
        for _, candidate in by_id.items():
            candidate_name = (
                candidate.get("baseProductName")
                or candidate.get("product_name")
                or ""
            ).strip().upper()
            if candidate_name and (
                token_upper == candidate_name
                or token_upper in candidate_name
                or candidate_name in token_upper
            ):
                matched_name = (
                    candidate.get("baseProductName")
                    or candidate.get("product_name")
                    or token
                )
                break
        names.append(matched_name or token)
    # Dedupe by normalized display name so memory doesn't repeat the same SKU repeatedly.
    seen_norm: set[str] = set()
    out: List[str] = []
    for n in names:
        key = " ".join((n or "").strip().upper().split())
        if not key or key in seen_norm:
            continue
        seen_norm.add(key)
        out.append(n)
    return out


def _recent_products_display_names(
    last_products: List[Any], catalog: Any, *, n: int = 1
) -> List[str]:
    """Display names for the *n* most recently discussed products (last in list wins)."""
    from backend.app.memory import pair_product_tokens, recent_product_tokens

    if n <= 0:
        return []
    tokens = pair_product_tokens(last_products) if n == 2 else recent_product_tokens(last_products, n)
    return _last_products_to_display_names(tokens, catalog)


def focus_resolved_product_for_query(
    query: str,
    resolved_list: List[Any],
    catalog: Any,
) -> Any:
    """Pick the SKU the user asked about when resolution returns category bleed."""
    if not resolved_list:
        return None
    if len(resolved_list) == 1:
        return resolved_list[0]
    try:
        from backend.app.kb.json_store import resolved_products_align_with_query
        from backend.app.kb.product_catalog import (
            _explicit_product_phrase_from_query,
            _fuzzy_norm,
        )

        for qtry in (query or "", _fuzzy_norm(query or "")):
            if not qtry.strip():
                continue
            direct = catalog.resolve_products(qtry, None) or []
            if len(direct) == 1:
                return direct[0]
        phrase = _explicit_product_phrase_from_query(query or "")
        for candidate in (phrase, _fuzzy_norm(phrase) if phrase else ""):
            if not candidate:
                continue
            hits = catalog.resolve_products(candidate, None) or []
            if hits:
                return hits[0]
        aligned = [
            p for p in resolved_list
            if resolved_products_align_with_query([p], query or "")
        ]
        if len(aligned) == 1:
            return aligned[0]
        q_tokens = {
            t for t in re.sub(r"[^a-z0-9]+", " ", (query or "").lower()).split()
            if len(t) >= 4 and t not in {"what", "which", "bases", "base", "shades", "shade", "available", "offer"}
        }
        if q_tokens:
            best: Any = None
            best_score = 0
            for p in resolved_list:
                pname = (
                    getattr(p, "product_name", None)
                    or (p.get("product_name") if isinstance(p, dict) else None)
                    or ""
                ).lower()
                score = sum(1 for t in q_tokens if t in pname)
                if score > best_score:
                    best_score = score
                    best = p
            if best and best_score >= 2:
                return best
    except Exception:
        pass
    return resolved_list[0]


def _load_product_image_mapping() -> Dict[str, str]:
    """Load optional product image mapping from catalog directory."""
    mapping_path = (
        Path(__file__).resolve().parent.parent
        / "kb"
        / "product_catalog"
        / "product_image_mapping.json"
    )
    if not mapping_path.exists():
        return {}
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        logger.info(
            "Loaded %d product image mappings from %s",
            len(mapping),
            mapping_path,
        )
        return mapping
    except Exception as e:
        logger.error("Error loading product image mapping: %s", e)
        return {}
