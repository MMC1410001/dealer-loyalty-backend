"""Collection Shade Master KB — per-product JSON shards (not runtime Excel).

Direct shades: collection_name contains Acme/Acme (excluding Colour Craft).
Color Craft shades: competitor palettes matchable with Acme Paints bases + colorants.

Data layout (built by backend/scripts/build_collection_shade_master.py):
  data/improved/json_files/collection_shade_master/manifest.json
  data/improved/json_files/collection_shade_master/products/{product_code}.json
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DATASET_ID = "collection_shade_master"


def collection_shade_data_dir() -> Path:
    """Root directory for manifest + per-product shard files."""
    override = (os.getenv("COLLECTION_SHADE_MASTER_DIR") or "").strip()
    if override:
        p = Path(override)
        if p.is_absolute():
            return p
        return Path(__file__).resolve().parent.parent.parent / p
    return (
        Path(__file__).resolve().parent.parent.parent
        / "data"
        / "improved"
        / "json_files"
        / DATASET_ID
    )


def collection_shade_manifest_path() -> Path:
    return collection_shade_data_dir() / "manifest.json"


def collection_shade_product_shard_path(product_code: str) -> Path:
    return collection_shade_data_dir() / "products" / f"{str(product_code).strip()}.json"

_COLORANT_KEYWORDS = (
    "colorant",
    "colorants",
    "colour formula",
    "color formula",
    "colour mixing",
    "color mixing",
    "tint formula",
    "tint machine",
    "tinting machine",
    "pigment recipe",
    "dispenser",
    "how many colorants",
    "which colorants",
    "mixing formula",
    "paint formula",
)

# Variant tokens that distinguish product lines (Ever Wash ≠ Ever Wash Shine, etc.)
_PRODUCT_VARIANT_TOKENS = frozenset({
    "shine", "matt", "matte", "gloss", "satin", "soft", "alpha", "neo", "wash",
    "clear", "fresh", "bright", "flex", "stay", "metallic", "pearl", "hammered",
})

# Optional "Calista" prefix — Calista Neo Star and Neo Star are the same product.
_PRODUCT_NAME_PREFIX_TOKENS = frozenset({"acme", "acme", "calista", "style", "prime", "one", "alldry", "allwood"})

_SHADE_NAME_PATTERNS = (
    re.compile(r'["\']([^"\']{2,80})["\']'),
    re.compile(
        r"\b(?:what|which)\s+base\b[^?.]{0,120}?\b(?:create|make|get|prepare|mix|tint)\s+(?:the\s+)?(.+?)\s+colou?r\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:create|make|get|prepare|mix|tint)\s+(?:the\s+)?(?:shade\s+)?(.+?)\s+shade\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:create|make|get|prepare|mix|tint)\s+(?:the\s+)?(.+?)\s+colou?r\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bshade\s+(?:called\s+|named\s+)?(.+?)(?:\s+for\b|\s+on\b|\s+with\b|\s+in\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+will\s+i\s+get\s+(?:the\s+)?(.+?)\s+shade\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+(?:can|do|would)\s+i\s+get\s+(?:the\s+)?(.+?)\s+shade\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+to\s+(?:create|make|get|prepare|mix|tint)\s+(?:the\s+)?(.+?)(?:\s+shade\b|\s+colou?r\b|\s+for\b|\s+on\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcolou?r\s+(?:called\s+|named\s+)?(.+?)(?:\s+for\b|\s+on\b|\s+with\b|$)",
        re.IGNORECASE,
    ),
)

_LIST_KEYWORDS = (
    "list",
    "show",
    "all shades",
    "all bases",
    "all colours",
    "all colors",
    "shade list",
    "base list",
    "show shades",
    "show bases",
    "enumerate",
    "collection names",
    "which collections",
    "what collections",
    "all collection",
    "direct shades",
    "direct colours",
    "direct colors",
    "give shades",
    "give direct",
    "tell me the shades",
    "tell me all shades",
)


def _norm_shade_name(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().upper())


# Common shade-name spelling variants (user query → canonical token).
_SHADE_TOKEN_ALIASES: Dict[str, str] = {
    "chand": "chaand",
    "chandh": "chaand",
    "chaaand": "chaand",
    "koya": "khoya",
    "khoya": "khoya",
}


def _canonical_shade_tokens(name: str) -> List[str]:
    tokens = _norm_shade_name(name).split()
    out: List[str] = []
    for t in tokens:
        low = t.lower()
        canon = _SHADE_TOKEN_ALIASES.get(low, low)
        out.append(canon.upper())
    return out


def _shade_tokens_match(query_token: str, shade_token: str) -> bool:
    if query_token == shade_token:
        return True
    if len(query_token) >= 4 and len(shade_token) >= 4:
        return query_token in shade_token or shade_token in query_token
    return False


def _shade_name_search_keys(name: str) -> List[str]:
    norm = _norm_shade_name(name)
    if not norm:
        return []
    keys = [norm]
    canonical = " ".join(_canonical_shade_tokens(norm))
    if canonical and canonical not in keys:
        keys.append(canonical)
    return keys


def shade_names_match_query(query_name: str, shade_name: str) -> bool:
    """True when shade_name matches query_name (incl. common spelling variants)."""
    if not query_name or not shade_name:
        return False
    q_keys = _shade_name_search_keys(query_name)
    s_keys = _shade_name_search_keys(shade_name)
    for qk in q_keys:
        for sk in s_keys:
            if qk == sk or qk in sk or sk in qk:
                return True
    q_tokens = _canonical_shade_tokens(query_name)
    s_tokens = _canonical_shade_tokens(shade_name)
    if q_tokens and len(q_tokens) >= 2:
        if all(
            any(_shade_tokens_match(qt, st) for st in s_tokens)
            for qt in q_tokens
        ):
            return True
    return False


def _shade_name_match_score(query_name: str, shade_name: str) -> float:
    """0–1 token overlap score for fuzzy shade ranking."""
    q_tokens = _canonical_shade_tokens(query_name)
    s_tokens = _canonical_shade_tokens(shade_name)
    if not q_tokens or not s_tokens:
        return 0.0
    if shade_names_match_query(query_name, shade_name):
        return 1.0
    hits = sum(1 for qt in q_tokens if any(_shade_tokens_match(qt, st) for st in s_tokens))
    return hits / len(q_tokens)


def _product_name_tokens(name: str) -> List[str]:
    raw = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
    if not raw:
        return []
    return [t for t in raw.split() if t and t not in _PRODUCT_NAME_PREFIX_TOKENS]


def product_names_match_for_shades(query_name: str, catalog_name: str) -> bool:
    """Strict product match: Ever Wash ≠ Ever Wash Shine; Neo Star == Calista Neo Star."""
    a_tokens = _product_name_tokens(query_name)
    b_tokens = _product_name_tokens(catalog_name)
    if not a_tokens or not b_tokens:
        return False
    a_set, b_set = set(a_tokens), set(b_tokens)
    if a_set == b_set:
        return True
    shorter, longer = (a_set, b_set) if len(a_set) <= len(b_set) else (b_set, a_set)
    if not shorter.issubset(longer):
        return False
    extra = longer - shorter
    if extra & _PRODUCT_VARIANT_TOKENS:
        return False
    return True


def _clean_shade_name_candidate(candidate: str) -> Optional[str]:
    candidate = (candidate or "").strip(" .,;:-")
    if not candidate or len(candidate) < 2:
        return None
    low = candidate.lower()
    if any(w in low for w in ("available", "product", "base", "bases", "collection", "colour craft", "color craft")):
        return None
    if re.fullmatch(r"(?:this|that|the|a|an|any|all|some|it)\s*(?:shade|colou?r)?", low):
        return None
    # Drop trailing anaphora / filler words
    candidate = re.sub(r"\s+(?:for|on|with|in|it|them)\s*$", "", candidate, flags=re.I).strip()
    if not candidate or len(candidate) < 2:
        return None
    return candidate


def extract_shade_name_from_query(query: str) -> Optional[str]:
    """Extract a specific shade name when the user asks about one shade by name."""
    q = (query or "").strip()
    if not q:
        return None
    for pat in _SHADE_NAME_PATTERNS:
        m = pat.search(q)
        if not m:
            continue
        candidate = _clean_shade_name_candidate(m.group(1) or "")
        if candidate:
            return candidate
    return None


def query_asks_shade_base_requirement(query: str) -> bool:
    """True when user wants which base is needed to make a named shade/color."""
    q = (query or "").lower()
    if not any(w in q for w in ("base", "bases")):
        return False
    if extract_shade_name_from_query(query):
        return True
    if any(w in q for w in ("create", "make", "prepare", "mix", "tint")) and any(
        w in q for w in ("color", "colour", "shade")
    ):
        return True
    return False


def query_mentions_specific_shade(query: str) -> bool:
    return extract_shade_name_from_query(query) is not None


def is_colorant_formulation_query(query: str) -> bool:
    """True if the query is about colorant mixing/formulation (redirect to tinting team)."""
    if query_mentions_specific_shade(query):
        return False
    if query_asks_shade_base_requirement(query):
        return False
    q = (query or "").lower()
    if any(kw in q for kw in _COLORANT_KEYWORDS):
        return True
    if any(w in q for w in ("create", "make", "prepare", "mix")) and any(
        w in q for w in ("shade", "shades", "colour", "color")
    ):
        return True
    return False


def _query_contains_phrase(query: str, phrase: str) -> bool:
    q = (query or "").lower()
    p = (phrase or "").lower().strip()
    if not q or not p:
        return False
    if " " in p:
        return p in q
    return bool(re.search(rf"\b{re.escape(p)}\b", q))


def user_asks_for_shade_list(query: str) -> bool:
    """True when the user explicitly wants a full shade listing (tables)."""
    q = (query or "").lower()
    if re.search(r"\bhow\s+many\b", q):
        return False
    # Bases-only questions use PIS supplement facts, not CSM shade tables.
    asks_bases = _query_contains_phrase(q, "base") or _query_contains_phrase(q, "bases")
    asks_shades = any(
        _query_contains_phrase(q, w) for w in ("shade", "shades", "colour", "color", "collection", "collections")
    )
    if asks_bases and not asks_shades:
        return False
    if any(_query_contains_phrase(q, kw) for kw in _LIST_KEYWORDS):
        return True
    if any(
        kw in q
        for kw in ("list all", "show all", "full list", "enumerate", "every shade", "all of the shades")
    ):
        return True
    return False


def user_asks_for_shade_overview(query: str) -> bool:
    """True when the user wants grouped shade availability (not count-only, not full dump)."""
    q = (query or "").lower()
    if user_asks_for_shade_list(q) or re.search(r"\bhow\s+many\b", q):
        return False
    if query_mentions_specific_shade(query):
        return False
    if any(_query_contains_phrase(q, w) for w in ("shade", "shades", "colour", "color")) and any(
        _query_contains_phrase(q, w) for w in ("available", "offer", "have", "which", "what")
    ):
        return True
    if _query_contains_phrase(q, "which shades") or _query_contains_phrase(q, "what shades"):
        return True
    return False


def is_acme_paints_collection(collection_name: str) -> bool:
    cn = (collection_name or "").lower()
    if "colour craft" in cn or "color craft" in cn:
        return False
    return "acme" in cn or "acme" in cn


def normalize_shade_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one shade row from Excel/JSON into canonical dict."""
    collection_name = str(raw.get("collection_name") or "").strip()
    rec = {
        "product_code": str(raw.get("product_code") or "").strip(),
        "product_name": str(raw.get("product_name") or "").strip(),
        "collection_name": collection_name,
        "shade_name": str(raw.get("shade_name") or "").strip(),
        "shade_code": str(raw.get("shade_code") or "").strip(),
        "base_code": str(raw.get("base_code") or "").strip(),
        "base_name": str(raw.get("base_name") or "").strip(),
        "paint_company": str(raw.get("paint_company") or "").strip(),
        "is_direct": bool(raw.get("is_direct")) if "is_direct" in raw else is_acme_paints_collection(collection_name),
    }
    return rec


def _new_collection_bucket(collection_name: str, *, paint_company: str = "") -> Dict[str, Any]:
    bucket: Dict[str, Any] = {
        "collection_name": collection_name,
        "shade_count": 0,
        "base_codes": [],
        "base_names": [],
        "shades": [],
    }
    if paint_company:
        bucket["paint_company"] = paint_company
    return bucket


def _append_shade_to_collection(bucket: Dict[str, Any], row: Dict[str, Any]) -> None:
    bucket["shade_count"] += 1
    base_code = row.get("base_code")
    if base_code and base_code not in bucket["base_codes"]:
        bucket["base_codes"].append(base_code)
    base_name = row.get("base_name")
    if base_name and base_name not in bucket["base_names"]:
        bucket["base_names"].append(base_name)
    bucket["shades"].append(row)


def _group_shades_by_collection(
    rows: List[Dict[str, Any]],
    *,
    include_paint_company: bool,
) -> Dict[str, Dict[str, Any]]:
    collections: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        collection_name = row["collection_name"]
        if collection_name not in collections:
            paint_company = row.get("paint_company", "") if include_paint_company else ""
            collections[collection_name] = _new_collection_bucket(
                collection_name,
                paint_company=paint_company,
            )
        _append_shade_to_collection(collections[collection_name], row)
    return collections


def build_shade_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build direct / Color Craft summary from normalized shade rows."""
    if not rows:
        return {"found": False}

    direct = [r for r in rows if r.get("is_direct")]
    color_craft = [r for r in rows if not r.get("is_direct")]

    cc_collections = _group_shades_by_collection(color_craft, include_paint_company=True)
    direct_collections = _group_shades_by_collection(direct, include_paint_company=False)
    cc_companies = list(dict.fromkeys(r["paint_company"] for r in color_craft if r["paint_company"]))

    return {
        "found": True,
        "product_code": rows[0]["product_code"],
        "product_name": rows[0]["product_name"],
        "total_shade_count": len(rows),
        "direct_shade_count": len(direct),
        "color_craft_shade_count": len(color_craft),
        "direct_collections": direct_collections,
        "color_craft_collections": cc_collections,
        "color_craft_companies": cc_companies,
        "direct_shades": direct,
        "color_craft_shades": color_craft,
    }


def extract_collection_filter_from_query(query: str) -> Optional[str]:
    """Extract competitor collection filter (e.g. dulux) from the user query."""
    q = (query or "").lower()
    cues = (
        "dulux",
        "berger",
        "nerolac",
        "kansai",
        "rival paints",
        "asian",
        "jsw",
        "nippon",
    )
    for cue in cues:
        if cue not in q:
            continue
        if any(
            tok in q
            for tok in (
                "collection",
                "palette",
                "colour craft",
                "color craft",
                f"from {cue}",
                f"{cue} collection",
                f"{cue} shades",
                f"{cue} colour",
                f"{cue} color",
            )
        ):
            return cue
    return None


def _collection_matches_filter(collection_name: str, collection_filter: str) -> bool:
    return collection_filter.lower() in (collection_name or "").lower()


def filter_shade_summary_by_collection(
    summary: Dict[str, Any],
    collection_filter: str,
) -> Dict[str, Any]:
    """Restrict a shade summary to one competitor collection."""
    if not summary.get("found") or not collection_filter:
        return summary
    direct = [
        r for r in (summary.get("direct_shades") or [])
        if _collection_matches_filter(r.get("collection_name", ""), collection_filter)
    ]
    cc = [
        r for r in (summary.get("color_craft_shades") or [])
        if _collection_matches_filter(r.get("collection_name", ""), collection_filter)
    ]
    if not direct and not cc:
        return {**summary, "collection_filter": collection_filter, "collection_filter_miss": True}
    out = build_shade_summary(direct + cc)
    out["collection_filter"] = collection_filter
    return out


def format_base_codes_list(
    base_names: Optional[List[str]] = None,
    base_codes: Optional[List[str]] = None,
) -> str:
    """Comma-separated base labels for display — preserves full codes like EC 6."""
    items = list(base_names or []) or list(base_codes or [])
    labels: List[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            labels.append(s)
    return ", ".join(labels)


def get_shade_summary(
    product_code: Optional[str] = None,
    product_name: Optional[str] = None,
) -> Dict[str, Any]:
    from backend.app.kb.json_store import get_json_store

    rows = get_json_store().get_collection_shade_master_rows(
        baseproduct_id=product_code,
        product_name=product_name,
    )
    normalized = [normalize_shade_row(r if "product_code" in r else (r.get("row_json") or r)) for r in rows]
    return build_shade_summary(normalized)


def merge_shade_summaries(summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge shade summaries from multiple product IDs for the same catalog product."""
    found = [s for s in summaries if s.get("found")]
    if not found:
        return {"found": False}
    if len(found) == 1:
        return found[0]

    all_rows: List[Dict[str, Any]] = []
    for s in found:
        all_rows.extend(s.get("direct_shades") or [])
        all_rows.extend(s.get("color_craft_shades") or [])
    if not all_rows:
        return found[0]

    seen: set[tuple] = set()
    deduped: List[Dict[str, Any]] = []
    for row in all_rows:
        key = (
            row.get("collection_name", ""),
            row.get("shade_name", ""),
            row.get("shade_code", ""),
            row.get("base_code", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    merged = build_shade_summary(deduped)
    merged["product_codes"] = list(
        dict.fromkeys(
            str(s.get("product_code") or "")
            for s in found
            if s.get("product_code")
        )
    )
    return merged


def get_merged_shade_summary(
    *,
    product_codes: Optional[List[str]] = None,
    product_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and merge Collection Shade Master data across all product IDs."""
    codes = [str(c).strip() for c in (product_codes or []) if str(c).strip()]
    summaries: List[Dict[str, Any]] = []
    for code in codes:
        summary = get_shade_summary(product_code=code, product_name=product_name)
        if summary.get("found"):
            summaries.append(summary)
    if summaries:
        return merge_shade_summaries(summaries)
    if product_name:
        return get_shade_summary(product_name=product_name)
    return {"found": False}


def lookup_shades_by_name(
    shade_name: str,
    *,
    product_codes: Optional[List[str]] = None,
    product_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find shade rows matching a shade name for one or more product IDs."""
    from backend.app.kb.json_store import get_json_store

    return get_json_store().search_collection_shade_master_rows(
        shade_name=shade_name,
        baseproduct_ids=product_codes,
        product_name=product_name,
    )


def build_shade_lookup_result(
    shade_name: str,
    rows: List[Dict[str, Any]],
    *,
    collection_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Format shade-name lookup for composer."""
    if collection_filter:
        rows = [
            r for r in rows
            if _collection_matches_filter(
                (r.get("collection_name") if isinstance(r, dict) else "")
                or ((r.get("row_json") or {}).get("collection_name") if isinstance(r.get("row_json"), dict) else ""),
                collection_filter,
            )
        ]
    if not rows:
        return {"found": False, "shade_name": shade_name, "collection_filter": collection_filter}
    normalized = [
        normalize_shade_row(r if "shade_name" in r else (r.get("row_json") or r))
        for r in rows
    ]
    by_collection: Dict[str, List[Dict[str, Any]]] = {}
    bases: Dict[str, str] = {}
    for row in normalized:
        coll = row.get("collection_name") or "Unknown"
        by_collection.setdefault(coll, []).append(row)
        bc = row.get("base_code") or ""
        bn = row.get("base_name") or ""
        if bc or bn:
            bases[bc or bn] = bn or bc
    return {
        "found": True,
        "shade_name": shade_name,
        "product_name": normalized[0].get("product_name", ""),
        "product_code": normalized[0].get("product_code", ""),
        "match_count": len(normalized),
        "rows": normalized[:20],
        "collections": list(by_collection.keys()),
        "bases": list(bases.values()) or list(bases.keys()),
        "by_collection": by_collection,
    }


def warm_collection_shade_index() -> None:
    """Startup ping — verify manifest + shards exist (no full data load)."""
    try:
        from backend.app.kb.json_store import get_json_store

        stats = get_json_store().collection_shade_master_stats()
        products = stats.get("product_count") or 0
        rows = stats.get("row_count") or 0
        if products:
            logger.info(
                "Collection Shade Master ready (%d products, %d rows, layout=%s)",
                products,
                rows,
                stats.get("layout") or "products",
            )
        else:
            logger.warning(
                "Collection Shade Master empty — run backend/scripts/build_collection_shade_master.py"
            )
    except Exception as exc:
        logger.warning("Collection Shade Master warm-up failed: %s", exc)
