# backend/app/kb/product_catalog.py
"""
Product catalog runtime: load product_catalog.json and alias_map.json,
resolve product mentions in text to ResolvedProduct list.
Supports multiple products per query and fallback to last_products from state.

Catalog hierarchy (for retrieval and querying): subbrand → category → subcategory → base product.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from difflib import get_close_matches
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Canonical strings referenced many times in fuzzy corrections / criteria (Sonar S1192).
_FUZZY_EVER_CLEAR = "ever clear"
_CRITERIA_LABEL_ALL_PRODUCTS = "all products"

# Canonical phrases referenced many times (Sonar S1192).
_PHRASE_PRIME_RANGE = "prime range"
_PHRASE_NEO_STAR = "neo star"
_PHRASE_ECONOMY_EMULSION = "economy emulsion"
_PHRASE_ONE_PURE = "one pure"
_PHRASE_POWER_BRIGHT = "power bright"
_PHRASE_COLOR_SMART = "color smart"
_PHRASE_INTERIOR_EMULSION = "interior emulsion"
_PHRASE_INTERIOR_EMULSIONS = "interior emulsions"
_PHRASE_STYLE_ECONOMY = "style economy"
_PHRASE_TELL_ME_ABOUT_PRIME = "tell me about prime"


def _resolve_path(env_key: str, default_subpath: str) -> Path:
    # root = backend/ (directory containing app/)
    root = Path(__file__).resolve().parent.parent.parent
    raw = os.getenv(env_key, "").strip()
    if raw:
        p = Path(raw)
        if p.is_absolute():
            return p
        # Env values like "backend/kb/..." are relative to repo root; others to backend/
        if raw.replace("\\", "/").startswith("backend/"):
            return (root.parent / raw).resolve()
        return (root / p).resolve()
    return (root / default_subpath).resolve()


@dataclass
class ResolvedProduct:
    baseproduct_id: str
    product_name: str
    subbrand: Optional[str]
    category: Optional[str]
    subcategory: Optional[str]
    confidence: float
    matched_alias: Optional[str]


def _entry_field(entry: Dict[str, Any], *keys: str) -> str:
    for k in keys:
        v = entry.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s and s.lower() != "nan":
            return s
    return ""


def _infer_substrate(entry: Dict[str, Any]) -> str:
    explicit = _entry_field(
        entry,
        "substrate",
        "p_substrate",
        "substrateName",
        "p_substratename",
        "applicationSurface",
        "surface",
    )
    if explicit:
        return explicit
    blob = " ".join(
        [
            _entry_field(entry, "categoryName"),
            _entry_field(entry, "p_subcategoryname"),
            _entry_field(entry, "baseProductName", "product_name"),
        ]
    ).lower()
    if "exterior" in blob:
        return "Exterior walls"
    if "interior" in blob:
        return "Interior surfaces"
    if "metal" in blob or "enamel" in blob:
        return "Metal surfaces"
    if "wood" in blob:
        return "Wood surfaces"
    if "waterproof" in blob or "terrace" in blob:
        return "Waterproofing surfaces"
    return ""


def _infer_product_group(entry: Dict[str, Any]) -> str:
    explicit = _entry_field(
        entry,
        "productGrp",
        "product_group",
        "productGroup",
        "p_productgrp",
        "p_productgroup",
        "groupName",
    )
    if explicit:
        return explicit
    blob = " ".join(
        [
            _entry_field(entry, "categoryName"),
            _entry_field(entry, "p_subcategoryname"),
            _entry_field(entry, "baseProductName", "product_name"),
        ]
    ).lower()
    if "primer" in blob:
        return "Primer"
    if "enamel" in blob:
        return "Enamel"
    if "waterproof" in blob:
        return "Waterproofing"
    if "putty" in blob:
        return "Putty"
    if "top coat" in blob or "topcoat" in blob:
        return "Topcoat"
    if "interior" in blob or "exterior" in blob or "emulsion" in blob or "paint" in blob:
        return "Topcoat"
    return ""


def _norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"[\(\)\[\]\{\}\.,:;|/\\\-]+", " ", s)
    s = re.sub(r"\s{1,64}", " ", s).strip()
    return s


def _compact_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


_ALLDRY_TOTAL_2K_ID = "971001"
_ALLDRY_TOTAL_2K_FLEX_ID = "971002"


def _strip_comparison_segment_prefix(part: str) -> str:
    """Drop leading compare/diff phrasing so ``compare 2k`` resolves like ``2k``."""
    p = re.sub(r"\s+", " ", (part or "").lower().strip())
    changed = True
    while changed and p:
        changed = False
        for prefix in (
            "compare",
            "comparison of",
            "difference between",
            "diff between",
            "between",
            "acme paints",
            "acme",
            "acme",
            "alldry",
        ):
            if p.startswith(prefix + " "):
                p = p[len(prefix) + 1 :].strip()
                changed = True
                break
    return p


def _resolve_alldry_total_2k_segment(part: str) -> Optional[str]:
    """Map shorthand comparison segments to Total 2K / Total 2K Flex (not liquid/powder SKUs).

    Bare ``2k`` must not use substring alias matching (it wrongly hits ``total 2k flex powder``).
    """
    if not part:
        return None
    p = _strip_comparison_segment_prefix(part)
    p = re.sub(r"\s+", " ", p.strip())
    p_compact = re.sub(r"\s+", "", p)
    flex_exact = frozenset(
        {
            "2k flex",
            "2kflex",
            "total 2k flex",
            "alldry total 2k flex",
            "alldry 2k flex",
            "opus 2k flex",
            "acme paints 2k flex",
            "acme 2k flex",
        }
    )
    if p in flex_exact or p_compact in ("2kflex",):
        return _ALLDRY_TOTAL_2K_FLEX_ID
    if re.search(r"\b(?:liquid|powder)\b", p):
        return None
    if re.search(r"\b2\s*k\s*flex\b", p) or re.search(r"\btotal\s+2\s*k\s*flex\b", p):
        return _ALLDRY_TOTAL_2K_FLEX_ID
    if "flex" in p:
        return None
    base_exact = frozenset(
        {
            "2k",
            "total 2k",
            "alldry total 2k",
            "alldry 2k",
            "opus 2k",
            "acme paints 2k",
            "acme 2k",
            "t2k",
        }
    )
    if p in base_exact or p_compact in ("2k", "t2k"):
        return _ALLDRY_TOTAL_2K_ID
    if re.fullmatch(r"(?:alldry\s+|total\s+|acme\s+|acme(?:\s+acme)?\s+)?2\s*k", p):
        return _ALLDRY_TOTAL_2K_ID
    return None


_ALIAS_VARIANT_EXTRA_TOKENS = frozenset({
    "shine",
    "matt",
    "matt finish",
    "gloss",
    "satin",
    "soft",
    "alpha",
    "neo",
    "wash",
    "clear",
    "fresh",
    "bright",
    "flex",
    "stay",
    "metallic",
    "marble",
    "texture",
    "duracoat",
    "effects",
})


def _alias_extra_tokens_if_query_subset(alias_norm: str, text_norm: str) -> List[str]:
    """Tokens present in alias but not in user text when user text is a substring of alias."""
    if not alias_norm or not text_norm or text_norm not in alias_norm:
        return []
    extra = alias_norm.replace(text_norm, "", 1).strip()
    if not extra:
        return []
    return [t for t in re.split(r"\s+", extra) if t]


def _filter_resolved_products_by_query_tokens(
    results: List[ResolvedProduct],
    text_norm: str,
) -> List[ResolvedProduct]:
    """Drop variant SKUs the user did not name (Color Smart vs Shine vs Alpha Color Smart)."""
    if not results:
        return results
    q = (text_norm or "").lower()
    filtered = list(results)
    if "color smart" in q or "colour smart" in q:
        if "alpha" in q:
            alpha_rows = [r for r in filtered if "ALPHA" in (r.product_name or "").upper()]
            if alpha_rows:
                return alpha_rows[:10]
        else:
            no_alpha = [r for r in filtered if "ALPHA" not in (r.product_name or "").upper()]
            if no_alpha:
                filtered = no_alpha
        if "shine" not in q:
            no_shine = [r for r in filtered if "SHINE" not in (r.product_name or "").upper()]
            if no_shine:
                filtered = no_shine
    return filtered


def _alias_matches_text(alias_norm: str, text_norm: str) -> bool:
    """Alias match with compact SKU support (e.g. 'bv70' <-> 'bv 70')."""
    if not alias_norm or not text_norm:
        return False
    if alias_norm == text_norm:
        return True
    if alias_norm in text_norm:
        return True
    if text_norm in alias_norm:
        extra_tokens = _alias_extra_tokens_if_query_subset(alias_norm, text_norm)
        if extra_tokens:
            # Superset aliases (e.g. "one dream effect metallic") must not match a narrower query.
            if not all(
                re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text_norm)
                for t in extra_tokens
            ):
                return False
            if any(t in _ALIAS_VARIANT_EXTRA_TOKENS for t in extra_tokens):
                return False
        return True
    a_comp = _compact_alnum(alias_norm)
    t_comp = _compact_alnum(text_norm)
    # Compact check mainly for short SKU-like aliases with letters+digits.
    if (
        a_comp
        and t_comp
        and len(a_comp) <= 12
        and any(ch.isdigit() for ch in a_comp)
        and any(ch.isalpha() for ch in a_comp)
    ):
        return a_comp in t_comp or t_comp in a_comp
    return False


# Common misspellings / fuzzy corrections for product, category, subbrand names
FUZZY_CORRECTIONS = {
    "all dry wall fix 4": "alldry wallfix 4", "all dry wallfix 4": "alldry wallfix 4",
    "calsta": "calista", "calsta ": "calista ", "calstia": "calista",
    "callista": "calista", "callista ": "calista ", "kallista": "calista", "kallista ": "calista ",
    "kalista": "calista", "kalista ": "calista ",
    "ever cler": _FUZZY_EVER_CLEAR,
    "everclear": _FUZZY_EVER_CLEAR,
    "eevrclear": _FUZZY_EVER_CLEAR,
    "eevr clear": _FUZZY_EVER_CLEAR,
    "ever cler matt": f"{_FUZZY_EVER_CLEAR} matt",
    "everwash": "ever wash",
    "everstay": "ever stay",
    "interor": "interior", "interir": "interior", "interiour": "interior",
    "exteror": "exterior", "exterir": "exterior",
    "prim": "prime", "prme": "prime", "prim range": _PHRASE_PRIME_RANGE,
    "alldry": "alldry", "all dry": "alldry", "al dry": "alldry",
    "allwood": "allwood", "all wood": "allwood",
    "elganc": "elegance", "elegance": "elegance", "elagance": "elegance",
    "neostar": _PHRASE_NEO_STAR, "neo star": _PHRASE_NEO_STAR, "neostar shine": f"{_PHRASE_NEO_STAR} shine",
    "economy": "economy", "economy emulsion": _PHRASE_ECONOMY_EMULSION,
    "emulsion": "emulsion", "emulsions": "emulsions",
    "waterproofng": "waterproofing", "water proofing": "waterproofing",
    "enamel": "enamel", "enamels": "enamels",
    "sparkle": "sparkle", "sparkel": "sparkle", "sparkl": "sparkle",
    "sparke": "sparkle", "sparke ": "sparkle ", "sparkle gloss": "sparkle gloss",
    "style": "style", "stlye": "style",
    # Acme Paints One (Italian finishes) common misspellings
    "marmarino": "marmorino",
    # Allwood naming variations (alias_map uses "softtouch" as one token)
    "soft touch": "softtouch",
    "one ": "one ", "one pure": _PHRASE_ONE_PURE, "pure elegance": "pure elegance",
    "power bright": _PHRASE_POWER_BRIGHT, "powerbright": _PHRASE_POWER_BRIGHT,
    "color smart": _PHRASE_COLOR_SMART, "colour smart": _PHRASE_COLOR_SMART,
    "wall an roof": "wall n roof", "wall an roof 10": "wall n roof 10",
    "wall an roof 12": "wall n roof 12", "wall an roof 14": "wall n roof 14", "wall an roof 7": "wall n roof 7",
    "timeless armorino": "timeless marmorino", "one timeless armorino": "one timeless marmorino",
    "dream effect metallic": "dream effects metallic",
    "one dream effect metallic": "one dream effects metallic",
    "dream effect ": "dream effects ",
    "one dream effect": "one dream effects",
}

# Intent/query words that must NOT resolve to a product when they appear as standalone words in alias word-by-word match
ALIAS_WORD_BLOCKLIST = frozenset({
    "shades", "bases", "base", "colour", "color", "tint", "tinting",
    "reward", "rewards", "price", "pricing", "warranty", "coverage", "drying", "time",
    "compare", "comparison", "scheme", "program", "summary", "heroes", "dealers",
    "for", "and", "the", "about", "what", "how", "does", "work", "all", "tell", "me",
    "moq", "one",
})


def _is_paint_quantity_or_area_query(q_lower: str) -> bool:
    """User wants liters/coverage for a surface area, not a price list for every interior SKU."""
    q = (q_lower or "").strip()
    if not q:
        return False
    signals = (
        "sq ft", "sqft", "sq.ft", "sq. ft", "square feet", "square foot",
        "how much paint", "paint do i need", "paint i need", "paint needed", "paint required",
        "liters for", "litres for", "litre for", "liter for", "ltr for",
        "litres required", "liters required", "litres will be required", "liters will be required",
        "litre required", "liter required", "ltr required", "ltrs required", "ltrs of",
        "how many litres", "how many liters", "how much ltr", "how much litre", "how much liter",
        "coverage for", "wall area", "interior walls", "interior wall",
        "to paint ", "paint a ", "paint the ", "will require how much",
    )
    if any(s in q for s in signals):
        return True
    how_vol = re.search(r"\bhow\s+(?:much|many)\s+(\w+)\b", q)
    if how_vol:
        unit = how_vol.group(1)
        if unit in ("ltr", "ltrs") or unit.startswith(("litre", "liter")):
            return True
    if re.search(r"\b\d{1,4}\s*(?:x|by)\s*\d{1,4}\b", q) and any(
        w in q for w in ("paint", "pu", "melamine", "coat", "ltr", "litre", "liter", "table", "wall", "sq")
    ):
        return True
    if any(w in q for w in ("dining table", "table top", "furniture")) and any(
        w in q for w in ("paint", "pu", "melamine", "ltr", "litre", "liter", "coat")
    ):
        return True
    return False


# Public alias for router / tests
is_paint_quantity_or_area_query = _is_paint_quantity_or_area_query


def _query_mentions_category_keyword(kw: str, q_lower: str) -> bool:
    """True if keyword is present as a real word/phrase, not a substring (e.g. 'primer' inside 'competitors')."""
    kw_l = (kw or "").lower().strip()
    if not kw_l:
        return False
    if " " in kw_l:
        return kw_l in q_lower
    # Short tokens must be whole words — avoids 'primer' ⊂ 'competitors', 'enamel' ⊂ uncommon but keep safe
    if len(kw_l) <= 6:
        probe = (q_lower or "")[:8192]
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(kw_l)}(?![a-z0-9])", probe))
    return kw_l in q_lower


def _explicit_subbrand_family_query(text_norm: str) -> bool:
    """User means a whole subbrand line (e.g. One products), not an implicit follow-up on last SKU."""
    q = text_norm.lower()[:4096]
    subs = r"(one|prime|style|calista|alldry|allwood)"
    _sp = r"\s{1,64}"
    if re.search(rf"\b{subs}{_sp}(subbrand{_sp})?(products?|range|line)\b", q):
        return True
    if re.search(rf"\b(competitors?|competition|equivalents?){_sp}(of|for){_sp}{subs}\b", q):
        return True
    if re.search(rf"\b(of|for){_sp}{subs}{_sp}products?\b", q):
        return True
    return False


def _query_has_specific_product_line(text_norm: str) -> bool:
    """Question names a product line beyond a subbrand token (Italian PU, Melamine, Neo Star, etc.)."""
    try:
        from backend.app.kb.json_store import query_has_specific_product_line

        return query_has_specific_product_line(text_norm)
    except Exception:
        q = (text_norm or "").lower()
        return any(
            cue in q
            for cue in (
                "italian pu",
                "melamine",
                "pu interior",
                "neo star",
                "ever wash",
                "true look",
                "pure elegance",
            )
        )


def _explicit_product_phrase_from_query(text: str) -> str:
    """Product name embedded in 'for X' / MOQ-style questions (not whole subbrand)."""
    try:
        from backend.app.kb.mcq_resolver import _expand_compact_product_hint, _product_phrase_from_query

        return _expand_compact_product_hint(_product_phrase_from_query(text or ""))
    except Exception:
        return ""


def _fuzzy_norm(text: str) -> str:
    """Apply fuzzy corrections so misspellings still match category/subbrand/alias."""
    t = _norm(text)
    for wrong, right in FUZZY_CORRECTIONS.items():
        if wrong in t:
            t = t.replace(wrong, right)
    return t



def _apply_hinglish_product_phrase_fixes(text: str) -> str:
    """Normalize common STT/Hinglish phrases so alias resolution hits (avoids last_products carryover)."""
    if not (text and text.strip()):
        return text
    t = text
    # "elegance ke bare" without leading "pure " / competitor brand (avoid double-expansion & wrong SKUs)
    t = re.sub(
        r"(?i)(?<!pure\s)(?<!royale\s)(?<!silk\s)(?<!glamour\s)\belegance\b\s{1,64}ke\s{1,64}bare",
        "one pure elegance ke bare",
        t,
        count=1,
    )
    return t


def _pick_retail_category(matching: List[str], kw: str, q_lower: str) -> str:
    """Prefer plain Interior/Exterior over longer catalog names (e.g. institutional) when the query is retail."""
    if not matching:
        return ""
    k = (kw or "").lower()
    if k == "interior" and "institutional" not in q_lower:
        exact = [c for c in matching if c.strip().lower() == "interior"]
        if exact:
            return exact[0]
        retail = [c for c in matching if "institutional" not in c.lower()]
        return retail[0] if retail else matching[0]
    if k == "exterior" and "institutional" not in q_lower:
        exact = [c for c in matching if c.strip().lower() == "exterior"]
        if exact:
            return exact[0]
        retail = [c for c in matching if "institutional" not in c.lower()]
        return retail[0] if retail else matching[0]
    return matching[0]


class ProductCatalog:
    def __init__(
        self,
        catalog_path: Optional[Path] = None,
        alias_map_path: Optional[Path] = None,
    ):
        self._catalog_path = catalog_path or _resolve_path("KB_PRODUCT_CATALOG", "kb/product_catalog/product_catalog.json")
        self._alias_path = alias_map_path or _resolve_path("KB_ALIAS_MAP", "kb/product_catalog/alias_map.json")
        self._catalog: List[Dict[str, Any]] = []
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._alias_map: Dict[str, List[str]] = {}
        self._load()

    def _load(self) -> None:
        import json
        if self._catalog_path.exists():
            self._catalog = json.loads(self._catalog_path.read_text(encoding="utf-8"))
            self._by_id = {str(p["baseproduct_id"]): p for p in self._catalog}
            logger.info("Product catalog: loaded %d products from %s", len(self._catalog), self._catalog_path)
        else:
            logger.warning(
                "Product catalog: file not found at %s (resolved_products will be empty on dev if this path is missing in the image)",
                self._catalog_path,
            )
        if self._alias_path.exists():
            self._alias_map = json.loads(self._alias_path.read_text(encoding="utf-8"))
            logger.info("Product catalog: loaded %d aliases from %s", len(self._alias_map), self._alias_path)
        else:
            logger.warning(
                "Product catalog: alias map not found at %s (product resolution will fail)",
                self._alias_path,
            )

    def _similarity_profile(self, entry: Dict[str, Any]) -> Dict[str, str]:
        return {
            "subbrand": _entry_field(entry, "subBrandName"),
            "category": _entry_field(entry, "categoryName"),
            "subcategory": _entry_field(entry, "p_subcategoryname"),
            "substrate": _infer_substrate(entry),
            "product_group": _infer_product_group(entry),
        }

    def get_similar_products_from_master(
        self,
        anchor_product_ids: List[str],
        prefer_other_subbrand: bool = False,
        prefer_other_category: bool = False,
        prefer_other_subcategory: bool = False,
        max_results_per_anchor: int = 8,
    ) -> List[Dict[str, Any]]:
        """Find rough internal equivalents from product master using product_group/substrate + hierarchy."""
        out: List[Dict[str, Any]] = []
        anchor_ids = [str(x).strip() for x in (anchor_product_ids or []) if str(x).strip()]
        if not anchor_ids:
            return out
        for aid in anchor_ids[:6]:
            anchor = self._by_id.get(aid)
            if not anchor:
                continue
            ap = self._similarity_profile(anchor)
            candidates: List[Dict[str, Any]] = []
            for pid, entry in self._by_id.items():
                if pid == aid:
                    continue
                cp = self._similarity_profile(entry)
                score = 0
                reasons: List[str] = []
                if ap["product_group"] and cp["product_group"] and ap["product_group"].lower() == cp["product_group"].lower():
                    score += 4
                    reasons.append(f"same product group ({ap['product_group']})")
                if ap["substrate"] and cp["substrate"] and ap["substrate"].lower() == cp["substrate"].lower():
                    score += 4
                    reasons.append(f"same substrate ({ap['substrate']})")
                if ap["category"] and cp["category"] and ap["category"].lower() == cp["category"].lower():
                    score += 2
                    reasons.append(f"same category ({ap['category']})")
                if ap["subcategory"] and cp["subcategory"] and ap["subcategory"].lower() == cp["subcategory"].lower():
                    score += 2
                    reasons.append(f"same subcategory ({ap['subcategory']})")
                if score <= 0:
                    continue
                if prefer_other_subbrand and ap["subbrand"] and cp["subbrand"] and ap["subbrand"].lower() == cp["subbrand"].lower():
                    continue
                if prefer_other_category and ap["category"] and cp["category"] and ap["category"].lower() == cp["category"].lower():
                    continue
                if prefer_other_subcategory and ap["subcategory"] and cp["subcategory"] and ap["subcategory"].lower() == cp["subcategory"].lower():
                    continue
                candidates.append(
                    {
                        "baseproduct_id": str(pid),
                        "product_name": _entry_field(entry, "baseProductName", "product_name"),
                        "subbrand": cp["subbrand"],
                        "category": cp["category"],
                        "subcategory": cp["subcategory"],
                        "substrate": cp["substrate"],
                        "product_group": cp["product_group"],
                        "score": score,
                        "reasons": reasons[:3],
                    }
                )
            if not candidates:
                continue
            candidates.sort(key=lambda x: (-int(x.get("score", 0)), x.get("product_name", "")))
            out.append(
                {
                    "anchor": {
                        "baseproduct_id": str(aid),
                        "product_name": _entry_field(anchor, "baseProductName", "product_name"),
                        "subbrand": ap["subbrand"],
                        "category": ap["category"],
                        "subcategory": ap["subcategory"],
                        "substrate": ap["substrate"],
                        "product_group": ap["product_group"],
                    },
                    "candidates": candidates[: max(1, min(20, int(max_results_per_anchor or 8)))],
                }
            )
        return out

    def resolve_products(
        self,
        text: str,
        state: Optional[Any] = None,
    ) -> List[ResolvedProduct]:
        """
        Resolve product mentions in text to list of ResolvedProduct.
        If no product explicitly mentioned, fall back to last_products from state.
        """
        results: List[ResolvedProduct] = []
        seen_ids: set = set()
        text = _apply_hinglish_product_phrase_fixes(text)
        try:
            from backend.app.kb.prime_product_name import expand_prime_digit_plus_codes

            text = expand_prime_digit_plus_codes(text)
        except Exception:
            pass
        # Try exact norm first so "all dry wall fix 4" matches alias before fuzzy turns "all dry" into "alldry"
        text_norm = _norm(text)
        # Second pass with fuzzy for misspellings (e.g. "calsta neo star") only if we need it for alias/category
        text_norm_fuzzy = _fuzzy_norm(text)

        # Greetings / general non-product queries: don't resolve any product (avoids weird context carryover)
        if text_norm.strip() in ("thank you", "thanks", "hello", "hi", "who are you", "bye", "goodbye"):
            return results

        # Prefer longest alias match first (used below for comparison pass and main alias loop)
        alias_items = sorted(self._alias_map.items(), key=lambda x: -(len(x[0])))

        # Prime interior SKUs: "i6", "i 50", "dilution of i10 i30 and i50" — any I+digits that exist in alias_map.
        _prime_i_nums_raw = re.findall(
            r"(?i)\b(?:prime\s{1,12})?i\s{0,4}-?\s{0,4}(\d{1,3})\b", text_norm
        )
        _prime_i_nums = [n for n in _prime_i_nums_raw if self._alias_map.get(f"i{n}")]
        if len(_prime_i_nums) >= 2:
            uniq_nums: List[str] = []
            for num in _prime_i_nums:
                if num not in uniq_nums:
                    uniq_nums.append(num)
            if len(uniq_nums) >= 2:
                seg_seen: set = set()
                seg_res: List[ResolvedProduct] = []
                for num in uniq_nums:
                    key = f"i{num}"
                    ids = self._alias_map.get(key)
                    if not ids:
                        continue
                    for pid in ids:
                        if pid in seg_seen:
                            continue
                        seg_seen.add(pid)
                        entry = self._by_id.get(pid)
                        if entry:
                            seg_res.append(ResolvedProduct(
                                baseproduct_id=pid,
                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                subbrand=entry.get("subBrandName"),
                                category=entry.get("categoryName"),
                                subcategory=entry.get("p_subcategoryname"),
                                confidence=0.91,
                                matched_alias=key,
                            ))
                if len(seg_res) >= 2:
                    return seg_res
        elif len(_prime_i_nums) == 1:
            num = _prime_i_nums[0]
            key = f"i{num}"
            ids = self._alias_map.get(key)
            if ids:
                seg_seen: set = set()
                seg_res: List[ResolvedProduct] = []
                for pid in ids:
                    if pid in seg_seen:
                        continue
                    seg_seen.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        seg_res.append(ResolvedProduct(
                            baseproduct_id=pid,
                            product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                            subbrand=entry.get("subBrandName"),
                            category=entry.get("categoryName"),
                            subcategory=entry.get("p_subcategoryname"),
                            confidence=0.92,
                            matched_alias=key,
                        ))
                if seg_res:
                    return seg_res

        # AllDry Wall N Roof compact codes: wnr12, wnr 12, wnr-12
        _WNR_NUMBER_TO_IDS = {
            "10": ["936007", "936003"],
            "12": ["936008", "936004"],
            "14": ["936012"],
            "7": ["936009"],
        }
        _wnr_nums = re.findall(r"(?i)\bwnr\s{0,4}-?\s{0,4}(\d{1,2})\b", text_norm)
        if not _wnr_nums:
            _wnr_nums = re.findall(r"(?i)wnr(\d{1,2})", _compact_alnum(text_norm))
        if _wnr_nums:
            num = _wnr_nums[0]
            ids = _WNR_NUMBER_TO_IDS.get(num) or self._alias_map.get(f"wnr{num}") or self._alias_map.get(f"wnr {num}")
            if ids:
                seg_seen: set = set()
                seg_res = []
                for pid in ids:
                    if pid in seg_seen:
                        continue
                    seg_seen.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        seg_res.append(
                            ResolvedProduct(
                                baseproduct_id=pid,
                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                subbrand=entry.get("subBrandName"),
                                category=entry.get("categoryName"),
                                subcategory=entry.get("p_subcategoryname"),
                                confidence=0.93,
                                matched_alias=f"wnr{num}",
                            )
                        )
                if seg_res:
                    return seg_res

        # Prime exterior SKUs: "e10 e30 e15" — common in voice/hinglish; resolve via alias_map keys.
        _prime_e_nums_raw = re.findall(
            r"(?i)\b(?:prime\s{1,12})?e\s{0,4}-?\s{0,4}(\d{1,3})\b", text_norm
        )
        _prime_e_nums = [n for n in _prime_e_nums_raw if self._alias_map.get(f"e{n}")]
        if len(_prime_e_nums) >= 2:
            uniq_nums: List[str] = []
            for num in _prime_e_nums:
                if num not in uniq_nums:
                    uniq_nums.append(num)
            if len(uniq_nums) >= 2:
                seg_seen: set = set()
                seg_res: List[ResolvedProduct] = []
                for num in uniq_nums:
                    key = f"e{num}"
                    ids = self._alias_map.get(key)
                    if not ids:
                        continue
                    for pid in ids:
                        if pid in seg_seen:
                            continue
                        seg_seen.add(pid)
                        entry = self._by_id.get(pid)
                        if entry:
                            seg_res.append(
                                ResolvedProduct(
                                    baseproduct_id=pid,
                                    product_name=entry.get("baseProductName")
                                    or entry.get("product_name", ""),
                                    subbrand=entry.get("subBrandName"),
                                    category=entry.get("categoryName"),
                                    subcategory=entry.get("p_subcategoryname"),
                                    confidence=0.91,
                                    matched_alias=key,
                                )
                            )
                if len(seg_res) >= 2:
                    return seg_res
        elif len(_prime_e_nums) == 1:
            num = _prime_e_nums[0]
            key = f"e{num}"
            ids = self._alias_map.get(key)
            if ids:
                seg_seen: set = set()
                seg_res: List[ResolvedProduct] = []
                for pid in ids:
                    if pid in seg_seen:
                        continue
                    seg_seen.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        seg_res.append(
                            ResolvedProduct(
                                baseproduct_id=pid,
                                product_name=entry.get("baseProductName")
                                or entry.get("product_name", ""),
                                subbrand=entry.get("subBrandName"),
                                category=entry.get("categoryName"),
                                subcategory=entry.get("p_subcategoryname"),
                                confidence=0.92,
                                matched_alias=key,
                            )
                        )
                if seg_res:
                    return seg_res

        # Wall N Roof bare-number segments: "10 and 12" or "wall n roof 10 and 12" -> resolve "12" to WNR 12
        WNR_NUMBER_TO_IDS = {"10": ["936007", "936003"], "12": ["936008", "936004"], "14": ["936012"], "7": ["936009"]}

        def _run_comparison_pass(text: str) -> Optional[List[ResolvedProduct]]:
            # "E30 or E70" / "B70 or B30" (two short tokens; avoid "interior or exterior")
            if " or " in text:
                o_parts = [p.strip() for p in text.lower().split(" or ") if p.strip()]
                if len(o_parts) == 2:
                    a, b = o_parts[0], o_parts[1]
                    def _short_product_name_fragment(s: str) -> bool:
                        s = s.strip()
                        if len(s) > 24 or len(s) < 2:
                            return False
                        # Single token like e30, b70, wnr 10; or two short tokens max
                        words = s.split()
                        return len(words) <= 2 and all(len(w) <= 14 for w in words)

                    if _short_product_name_fragment(a) and _short_product_name_fragment(b) and "interior" not in text and "exterior" not in text:
                        segment_results: List[ResolvedProduct] = []
                        segment_seen: set = set()
                        for part in (a, b):
                            if len(part) < 2:
                                continue
                            alldry_pid = None
                            for seg_try in (part, _strip_comparison_segment_prefix(part)):
                                alldry_pid = _resolve_alldry_total_2k_segment(seg_try)
                                if alldry_pid:
                                    break
                            if alldry_pid:
                                if alldry_pid not in segment_seen:
                                    segment_seen.add(alldry_pid)
                                    entry = self._by_id.get(alldry_pid)
                                    if entry:
                                        segment_results.append(
                                            ResolvedProduct(
                                                baseproduct_id=alldry_pid,
                                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                                subbrand=entry.get("subBrandName"),
                                                category=entry.get("categoryName"),
                                                subcategory=entry.get("p_subcategoryname"),
                                                confidence=0.93,
                                                matched_alias=f"alldry_total_{part.strip().lower()}",
                                            )
                                        )
                                continue
                            _st = len(part) <= 6 and " " not in part.strip()
                            for alias_norm, baseproduct_ids in alias_items:
                                if not alias_norm or not baseproduct_ids:
                                    continue
                                if alias_norm in part or (_st and part in alias_norm):
                                    for pid in baseproduct_ids:
                                        if pid in segment_seen:
                                            continue
                                        segment_seen.add(pid)
                                        entry = self._by_id.get(pid)
                                        if entry:
                                            segment_results.append(ResolvedProduct(
                                                baseproduct_id=pid,
                                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                                subbrand=entry.get("subBrandName"),
                                                category=entry.get("categoryName"),
                                                subcategory=entry.get("p_subcategoryname"),
                                                confidence=0.87,
                                                matched_alias=alias_norm,
                                            ))
                                    break
                        if len(segment_results) >= 2:
                            return segment_results
            for sep in (" and ", " vs ", " versus ", " compared to ", " with "):
                if sep not in text or text.count(sep) < 1:
                    continue
                parts = [p.strip() for p in text.split(sep) if p.strip()]
                if not (2 <= len(parts) <= 8):
                    continue
                segment_results: List[ResolvedProduct] = []
                segment_seen: set = set()
                short_product_name_in_part = re.compile(
                    r"(?i)\b(?:prime\s+)?([diebncst])(?:[\s-]+)?(\d{1,3})\b"
                )

                def _append_segment_pid(pid: str, matched_alias: str, confidence: float = 0.93) -> None:
                    nonlocal segment_seen, segment_results
                    if pid in segment_seen:
                        return
                    segment_seen.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        segment_results.append(
                            ResolvedProduct(
                                baseproduct_id=pid,
                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                subbrand=entry.get("subBrandName"),
                                category=entry.get("categoryName"),
                                subcategory=entry.get("p_subcategoryname"),
                                confidence=confidence,
                                matched_alias=matched_alias,
                            )
                        )

                def _try_resolve_segment(part: str) -> None:
                    nonlocal segment_seen, segment_results
                    if len(part) < 2:
                        return
                    for seg_try in (part, _strip_comparison_segment_prefix(part)):
                        alldry_pid = _resolve_alldry_total_2k_segment(seg_try)
                        if alldry_pid:
                            _append_segment_pid(alldry_pid, f"alldry_total_{seg_try.strip().lower()}")
                            return
                    # Avoid `part in alias_norm` for multi-word segments (e.g. "ever wash" wrongly ⊂ "calista alpha ever wash").
                    _short_token = len(part) <= 6 and " " not in part.strip()
                    for alias_norm, baseproduct_ids in alias_items:
                        if not alias_norm or not baseproduct_ids:
                            continue
                        if alias_norm in part or (_short_token and part in alias_norm):
                            for pid in baseproduct_ids:
                                _append_segment_pid(pid, alias_norm, confidence=0.88)
                            break

                for part in parts:
                    # Per-segment fuzzy fixes compound spellings (e.g. "everclear" -> "ever clear") in
                    # leading phrases like "give difference between everclear".
                    segment_variants: List[str] = []
                    for pv in (part, _fuzzy_norm(part)):
                        pvs = (pv or "").strip()
                        if pvs and pvs not in segment_variants:
                            segment_variants.append(pvs)
                    for pv in segment_variants:
                        if len(pv) >= 4:
                            _try_resolve_segment(pv)
                        elif short_product_name_in_part.search(pv):
                            _try_resolve_segment(pv)
                    # Bare number segment (e.g. "12" in "wall n roof 10 and 12"): resolve to WNR if we have WNR already
                    if part in WNR_NUMBER_TO_IDS:
                        for pid in WNR_NUMBER_TO_IDS[part]:
                            if pid in segment_seen:
                                continue
                            # Only add if we already have at least one WNR product (same family)
                            has_wnr = any(
                                getattr(r, "product_name", "") and ("wall" in getattr(r, "product_name", "").lower() or "roof" in getattr(r, "product_name", "").lower())
                                for r in segment_results
                            )
                            if segment_results and has_wnr:
                                segment_seen.add(pid)
                                entry = self._by_id.get(pid)
                                if entry:
                                    segment_results.append(ResolvedProduct(
                                        baseproduct_id=pid,
                                        product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                        subbrand=entry.get("subBrandName"),
                                        category=entry.get("categoryName"),
                                        subcategory=entry.get("p_subcategoryname"),
                                        confidence=0.85,
                                        matched_alias=f"wnr {part}",
                                    ))
                                break
                if len(segment_results) >= 2:
                    by_id: Dict[str, ResolvedProduct] = {}
                    for r in segment_results:
                        if r.baseproduct_id not in by_id:
                            by_id[r.baseproduct_id] = r
                    return list(by_id.values())
            return None

        # Comparison-style query ("X and Y" / "X vs Y"): resolve each segment so we get both products
        segment_results = _run_comparison_pass(text_norm)
        if segment_results is None and text_norm_fuzzy != text_norm:
            segment_results = _run_comparison_pass(text_norm_fuzzy)
        if segment_results is not None:
            return segment_results

        # Resolve explicit numeric product IDs (e.g. "941014", "910110") so "Pricing for 941014" gets the right product
        for token in re.split(r"\s+", text_norm):
            token = token.strip()
            if token.isdigit() and len(token) >= 5 and len(token) <= 8 and token in self._by_id and token not in seen_ids:
                seen_ids.add(token)
                entry = self._by_id[token]
                results.append(ResolvedProduct(
                    baseproduct_id=token,
                    product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                    subbrand=entry.get("subBrandName"),
                    category=entry.get("categoryName"),
                    subcategory=entry.get("p_subcategoryname"),
                    confidence=0.95,
                    matched_alias=token,
                ))

        # Prefer longest alias match first so "calista neo star" wins over "calista"
        # (alias_items already computed above for comparison pass)
        # Try exact norm first; if no alias match, retry with fuzzy norm below
        for alias_norm, baseproduct_ids in alias_items:
            if not alias_norm or not baseproduct_ids:
                continue
            if _alias_matches_text(alias_norm, text_norm):
                for pid in baseproduct_ids:
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        results.append(ResolvedProduct(
                            baseproduct_id=pid,
                            product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                            subbrand=entry.get("subBrandName"),
                            category=entry.get("categoryName"),
                            subcategory=entry.get("p_subcategoryname"),
                            confidence=0.85,
                            matched_alias=alias_norm,
                        ))
        if not results:
            for alias_norm, baseproduct_ids in alias_items:
                if not alias_norm or not baseproduct_ids:
                    continue
                if _alias_matches_text(alias_norm, text_norm_fuzzy):
                    for pid in baseproduct_ids:
                        if pid in seen_ids:
                            continue
                        seen_ids.add(pid)
                        entry = self._by_id.get(pid)
                        if entry:
                            results.append(ResolvedProduct(
                                baseproduct_id=pid,
                                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                                subbrand=entry.get("subBrandName"),
                                category=entry.get("categoryName"),
                                subcategory=entry.get("p_subcategoryname"),
                                confidence=0.82,
                                matched_alias=alias_norm,
                            ))
            if results:
                text_norm = text_norm_fuzzy

        words = re.split(r"\s+", text_norm)
        for w in words:
            if len(w) < 2 or w in ALIAS_WORD_BLOCKLIST:
                continue
            if w in self._alias_map:
                for pid in self._alias_map[w]:
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        results.append(ResolvedProduct(
                            baseproduct_id=pid,
                            product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                            subbrand=entry.get("subBrandName"),
                            category=entry.get("categoryName"),
                            subcategory=entry.get("p_subcategoryname"),
                            confidence=0.75,
                            matched_alias=w,
                        ))

        # Prefer aliases fully contained in user text (e.g. "style color smart" must not win "style color smart shine").
        alias_matched = [getattr(r, "matched_alias", None) for r in results if getattr(r, "matched_alias", None)]
        if len(alias_matched) > 1 and len(set(alias_matched)) > 1:
            in_user_text = {a for a in alias_matched if a and a in text_norm}
            if in_user_text:
                preferred = {
                    a
                    for a in in_user_text
                    if not any(a != b and a in b and len(b) > len(a) for b in in_user_text)
                } or in_user_text
                results = [
                    r
                    for r in results
                    if not getattr(r, "matched_alias", None) or r.matched_alias in preferred
                ]
            else:
                longest_aliases = {
                    a for a in alias_matched
                    if not any(a != b and a in b and len(b) > len(a) for b in alias_matched)
                }
                if longest_aliases:
                    results = [
                        r
                        for r in results
                        if not getattr(r, "matched_alias", None) or r.matched_alias in longest_aliases
                    ]
        results = _filter_resolved_products_by_query_tokens(results, text_norm)

        # Don't use last_products when query is about a "range" (category), e.g. "Tell me about Prime range"
        # Or when query is a general product-list question (what products does Acme Paints have, etc.)
        if not results and state is not None:
            if _explicit_subbrand_family_query(text_norm):
                return results
            if " range" in text_norm or text_norm.strip().endswith(" range"):
                return results
            general_phrases = (
                "what products", "which products", "list of products", "how many products",
                "products do we have", "products does acme paints have", "products do you have",
            )
            if any(p in text_norm for p in general_phrases):
                return results
            # Category-based queries: don't use last_products so we get all in category, not one from context
            if "interior economy" in text_norm:
                return results
            if _PHRASE_INTERIOR_EMULSIONS in text_norm or _PHRASE_INTERIOR_EMULSION in text_norm:
                return results
            if _PHRASE_ECONOMY_EMULSION in text_norm:
                return results
            if _PHRASE_STYLE_ECONOMY in text_norm and (
                "interior" in text_norm or "warranty" in text_norm or "reward" in text_norm
            ):
                return results
            # General rewards program questions (no product): don't use last_products so retrieval uses program summary only
            if any(p in text_norm for p in (
                "reward program", "reward programme", "scheme reward", "rewards for dealers",
                "how does the reward", "heroes reward", "program summary", "scheme rewards",
            )):
                return results
            # User named a different product explicitly (e.g. "moq for dream effect metallic").
            if _explicit_product_phrase_from_query(text):
                return results
            last = getattr(state, "last_products", None) or (state.get("last_products") if isinstance(state, dict) else None)
            if last:
                # Use the most recently discussed product first for follow-ups,
                # not the entire history (avoids mixing older products into new queries).
                seq = last if isinstance(last, list) else [last]
                for item in reversed(seq):
                    pid: Optional[str]
                    if isinstance(item, str):
                        pid = item
                    elif isinstance(item, dict):
                        pid = item.get("baseproduct_id")
                    else:
                        pid = getattr(item, "baseproduct_id", None)
                    if not pid:
                        continue
                    pid = str(pid).strip()
                    if "|" in pid:
                        pid = pid.split("|", 1)[0].strip()
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    entry = self._by_id.get(pid)
                    if entry:
                        results.append(ResolvedProduct(
                            baseproduct_id=str(pid),
                            product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                            subbrand=entry.get("subBrandName"),
                            category=entry.get("categoryName"),
                            subcategory=entry.get("p_subcategoryname"),
                            confidence=0.6,
                            matched_alias=None,
                        ))
                        # Only bind to the latest product for implicit follow-ups
                        break

        return results

    def _default_interior_paint_sample_product(self) -> Optional[ResolvedProduct]:
        """One representative interior emulsion for tentative coverage when the query names no SKU."""
        preferred_id = "931001"  # TRUE LOOK — stable alias-backed reference in catalog
        ent = self._by_id.get(preferred_id)
        if ent:
            return ResolvedProduct(
                baseproduct_id=preferred_id,
                product_name=ent.get("baseProductName") or ent.get("product_name", ""),
                subbrand=ent.get("subBrandName"),
                category=ent.get("categoryName"),
                subcategory=ent.get("p_subcategoryname"),
                confidence=0.55,
                matched_alias="default_interior_sample",
            )
        fallback = self.get_products_by_category(_PHRASE_INTERIOR_EMULSIONS) or []
        return fallback[0] if fallback else None

    def resolve_all_relevant_products(
        self,
        text: str,
        state: Optional[Any] = None,
    ) -> List[ResolvedProduct]:
        """
        Product-first resolution: get ALL relevant products for the query.
        - Explicit product mentions (with fuzzy alias matching) → return only those unless query asks for range.
        - Expand by category/subbrand ONLY when no specific product found, or query explicitly asks for range/category (e.g. "Prime range", "interior emulsions", "what products in Calista").
        - Fallback to last_products from state for follow-ups.
        """
        text_norm = _fuzzy_norm(text)
        results = self.resolve_products(text, state)
        q_lower = text_norm.lower()
        if not results:
            phrase = _explicit_product_phrase_from_query(text)
            if phrase:
                for candidate in (phrase, _fuzzy_norm(phrase)):
                    if not candidate:
                        continue
                    phrase_hits = self.resolve_products(candidate, None)
                    if phrase_hits:
                        return phrase_hits[:50]
        if _explicit_subbrand_family_query(text_norm):
            # Drop last-product carryover or a lone token match so we expand the full subbrand below
            results = []
        seen_ids = {r.baseproduct_id for r in results}
        expanded: List[ResolvedProduct] = list(results)

        # Explicit range/category phrasing: user wants all products in that bucket (e.g. "Prime range", "warranty for interior emulsions")
        range_phrases = (
            _PHRASE_PRIME_RANGE,
            _PHRASE_TELL_ME_ABOUT_PRIME,
            "product range",
            "what products",
            "which products",
            "list of products",
            _CRITERIA_LABEL_ALL_PRODUCTS,
            _PHRASE_INTERIOR_EMULSIONS,
            _PHRASE_INTERIOR_EMULSION,
            _PHRASE_ECONOMY_EMULSION,
            _PHRASE_STYLE_ECONOMY,
            "waterproofing",
            "waterproof",
            "enamels",
            "all calista", "all one", "all style", "calista range", "one range", "one subbrand", "subbrand range",
            "one products", "one product",
            "prime products", "prime product", "entire range",
            "ke products", "products ke baare", "products ke bare", "products bataye", "products batao",
            "one ke", "calista ke", "style ke", "alldry me", "me deal", "deal karne", "deal karne wale",
            " prime ", "prime kaise", "prime bechu", "prime products", _PHRASE_PRIME_RANGE,
            "kaise bechu", "dealer ko", "wale dealer", "kaise sell", "kaise pitch",
        )
        wants_range_or_category = any(p in q_lower for p in range_phrases)

        # Multi-subbrand or "exterior + subbrand": treat as range so we resolve to all relevant products, not a single alias match
        multi_subbrand_or_exterior = (
            ("calista" in q_lower and "style" in q_lower)
            or ("exterior" in q_lower and ("calista" in q_lower or "style" in q_lower))
        )
        if multi_subbrand_or_exterior:
            wants_range_or_category = True

        # Only expand by subbrand/category when we have NO specific product, or user explicitly asked for a range/category
        if results and not wants_range_or_category:
            return expanded[:50]

        # "Tell me about Prime range" / bare "product range" type: return empty so pipeline uses hierarchy only (no 40-SKU list).
        # Do NOT treat \"one product range\" / \"prime product range\" as hierarchy-only — those must expand to real subbrand IDs.
        hierarchy_only_phrases = (
            _PHRASE_TELL_ME_ABOUT_PRIME,
            _PHRASE_PRIME_RANGE,
            "tell me about one",
            "tell me about calista",
            "tell me about style",
            "product range",
            "what is the prime range",
        )
        if (
            not results
            and any(p in q_lower for p in hierarchy_only_phrases)
            and not _explicit_subbrand_family_query(text_norm)
        ):
            return []

        # Calista and Style (and optionally exterior): resolve to all products in those subbrands, optionally filtered by exterior
        if multi_subbrand_or_exterior:
            seen_ids = set()
            expanded = []
            category_filter = "Exterior" if "exterior" in q_lower else None
            for subbrand in ("Calista", "Style"):
                for p in self.get_products_by_subbrand_category(subbrand=subbrand, category=category_filter) or []:
                    if p.baseproduct_id not in seen_ids:
                        seen_ids.add(p.baseproduct_id)
                        expanded.append(p)
            return expanded[:50]

        # Subbrands (only when no specific product resolved, or query asks for range)
        # When multiple subbrands are mentioned (e.g. "one" and "alldry", or "prime" and "alldry"), expand to ALL of them.
        # Do not expand an entire subbrand when the user asked about a specific product line (router uses supplement JSON).
        if not results and _query_has_specific_product_line(q_lower) and not wants_range_or_category:
            return []

        subbrand_map = [
            (_PHRASE_PRIME_RANGE, "Prime"),
            (_PHRASE_TELL_ME_ABOUT_PRIME, "Prime"),
            (" prime ", "Prime"),
            ("prime kaise", "Prime"),
            ("prime bechu", "Prime"),
            ("calista", "Calista"), ("calsta", "Calista"),
            ("style ", "Style"), (_PHRASE_STYLE_ECONOMY, "Style"), (" style ", "Style"),
            ("one ", "One"), (" one ", "One"), (_PHRASE_ONE_PURE, "One"),
            ("alldry", "Alldry"), ("all dry", "Alldry"),
            ("allwood", "Allwood"), ("all wood", "Allwood"),
        ]
        mentioned_subbrands: set = set()
        for phrase, subbrand in subbrand_map:
            if phrase in q_lower:
                mentioned_subbrands.add(subbrand)

        # Single hierarchy fetch for both data-driven subbrand and category detection (avoids duplicate catalog scan)
        hierarchy: Dict[str, Any] = {}
        try:
            hierarchy = self._get_unique_hierarchy_values()
        except Exception:
            pass

        # Data-driven: add any catalog subbrand that appears in query (word-boundary for common words)
        try:
            catalog_subbrands = hierarchy.get("subbrands") or []
            common_word_subbrands = {"one", "style", "prime", "artist", "calista", "alldry", "allwood"}
            for sb in catalog_subbrands:
                if not sb or len(sb) < 2:
                    continue
                sb_l = sb.lower()
                if sb in mentioned_subbrands:
                    continue
                if sb_l in common_word_subbrands:
                    if re.search(r"\b" + re.escape(sb_l) + r"\b", q_lower):
                        mentioned_subbrands.add(sb)
                elif sb_l in q_lower:
                    mentioned_subbrands.add(sb)
        except Exception as e:
            logger.debug("Data-driven subbrand detection skipped: %s", e)

        for subbrand in mentioned_subbrands:
            for p in self.get_products_by_subbrand_category(subbrand=subbrand) or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)

        # Data-driven categories: if query mentions a catalog category name, add those products (reuse hierarchy from above)
        try:
            catalog_categories = hierarchy.get("categories") or []
            category_keywords = ("interior", "exterior", "waterproofing", "enamel", "varnish", "primer", "institutional", "wood paints", "wood finish", "colorants")
            # "interior walls" matches category name "Interior" and would expand to the whole category before the paint-quantity branch runs
            skip_category_expand = _is_paint_quantity_or_area_query(q_lower) and not wants_range_or_category
            for cat in catalog_categories:
                if skip_category_expand:
                    continue
                if not cat or len(cat) < 3:
                    continue
                cat_l = cat.lower()
                if cat_l in q_lower:
                    for p in self.get_products_by_subbrand_category(category=cat) or []:
                        if p.baseproduct_id not in seen_ids:
                            seen_ids.add(p.baseproduct_id)
                            expanded.append(p)
                else:
                    for kw in category_keywords:
                        if _query_mentions_category_keyword(kw, q_lower) and kw in cat_l:
                            for p in self.get_products_by_subbrand_category(category=cat) or []:
                                if p.baseproduct_id not in seen_ids:
                                    seen_ids.add(p.baseproduct_id)
                                    expanded.append(p)
                            break
        except Exception as e:
            logger.debug("Data-driven category detection skipped: %s", e)

        if _PHRASE_INTERIOR_EMULSIONS in q_lower or _PHRASE_INTERIOR_EMULSION in q_lower:
            for p in self.get_products_by_category(_PHRASE_INTERIOR_EMULSIONS) or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)
        elif _PHRASE_ECONOMY_EMULSION in q_lower:
            for p in self.get_products_by_category(_PHRASE_ECONOMY_EMULSION) or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)
        elif _PHRASE_STYLE_ECONOMY in q_lower and "interior" in q_lower:
            for p in self.get_products_by_category("style economy interior paints") or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)
        elif "interior" in q_lower and ("emulsion" in q_lower or "paint" in q_lower):
            # "How much paint for X sq ft interior walls" must not expand to dozens of SKUs + pricing/RAG overload
            if _is_paint_quantity_or_area_query(q_lower) and not wants_range_or_category:
                sample = self._default_interior_paint_sample_product()
                if sample and sample.baseproduct_id not in seen_ids:
                    seen_ids.add(sample.baseproduct_id)
                    expanded.append(sample)
            else:
                for p in self.get_products_by_category("interior") or []:
                    if p.baseproduct_id not in seen_ids:
                        seen_ids.add(p.baseproduct_id)
                        expanded.append(p)
        elif "waterproofing" in q_lower or "waterproof" in q_lower:
            for p in self.get_products_by_subbrand_category(category="Waterproofing") or self.get_products_by_category("waterproofing") or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)
        elif "enamel" in q_lower or "enamels" in q_lower:
            if _query_has_specific_product_line(q_lower) or _explicit_product_phrase_from_query(text):
                phrase = _explicit_product_phrase_from_query(text)
                for candidate in (phrase, _fuzzy_norm(phrase) if phrase else ""):
                    if not candidate:
                        continue
                    phrase_hits = self.resolve_products(candidate, None)
                    if phrase_hits:
                        for p in phrase_hits:
                            if p.baseproduct_id not in seen_ids:
                                seen_ids.add(p.baseproduct_id)
                                expanded.append(p)
                        return expanded[:50]
                if expanded:
                    return expanded[:50]
                return []
            for p in self.get_products_by_category("enamels") or []:
                if p.baseproduct_id not in seen_ids:
                    seen_ids.add(p.baseproduct_id)
                    expanded.append(p)

        return expanded[:50]

    def get_products_by_category(self, category: str) -> List[ResolvedProduct]:
        """Return products from product master that fall under the given category/subcategory/subbrand.
        Supports: 'interior emulsions' (Interior + paints), 'economy emulsion', 'interior', 'style economy interior paints', etc.
        """
        out: List[ResolvedProduct] = []
        cat_norm = (category or "").lower().strip()
        subbrand_filter: Optional[str] = None
        if "style" in cat_norm:
            subbrand_filter = "Style"
        for pid, entry in self._by_id.items():
            cat_name = (entry.get("categoryName") or "").strip()
            subcat = (entry.get("p_subcategoryname") or "").strip()
            subbrand = (entry.get("subBrandName") or "").strip()
            cat_l = cat_name.lower()
            subcat_l = subcat.lower()
            subbrand_l = subbrand.lower()
            if subbrand_filter and subbrand_l != subbrand_filter.lower():
                continue
            # interior emulsions = Interior category + (subcat has Paints / Int. / emulsion); exclude exterior
            if "interior" in cat_norm and ("emulsion" in cat_norm or "emulsions" in cat_norm):
                if "exterior" in cat_l or "exterior" in subcat_l:
                    continue
                if "interior" not in cat_l and "interior" not in subcat_l:
                    continue
                if not ("paint" in subcat_l or "int" in subcat_l or "emulsion" in subcat_l):
                    continue
            # economy emulsion = economy + emulsion in category/subcat
            elif "economy" in cat_norm and "emulsion" in cat_norm:
                if "economy" not in subcat_l and "economy" not in cat_l and "eco" not in subcat_l:
                    continue
                if "emulsion" not in subcat_l and "emulsion" not in cat_l and "paint" not in subcat_l:
                    continue
            # interior (broad): ALL interior products, EXCLUDE any exterior
            elif "interior" in cat_norm and "emulsion" not in cat_norm and "emulsions" not in cat_norm:
                if "exterior" in cat_l or "exterior" in subcat_l:
                    continue
                if "interior" not in cat_l and "interior" not in subcat_l and "int" not in subcat_l:
                    continue
            # enamels: subcategory or category or product name contains enamel
            elif "enamel" in cat_norm:
                name_l = (entry.get("baseProductName") or entry.get("product_name") or "").lower()
                if "enamel" not in cat_l and "enamel" not in subcat_l and "enamel" not in name_l:
                    continue
            # style economy interior paints
            elif "style" in cat_norm and "economy" in cat_norm and "interior" in cat_norm:
                if "interior" not in cat_l and "interior" not in subcat_l:
                    continue
                if "economy" not in subcat_l and "eco" not in subcat_l:
                    continue
            # waterproofing (e.g. certification for waterproofing products)
            elif "waterproofing" in cat_norm:
                if "waterproof" not in cat_l and "waterproof" not in subcat_l:
                    continue
            else:
                # original: interior + emulsion in category/subcat
                if "interior" not in cat_norm and "economy" not in cat_norm:
                    continue
                if "interior" in cat_norm and ("interior" not in cat_l and "interior" not in subcat_l):
                    continue
                if "emulsion" in cat_norm and ("emulsion" not in cat_l and "emulsion" not in subcat_l and "paint" not in subcat_l):
                    continue
            out.append(ResolvedProduct(
                baseproduct_id=pid,
                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                subbrand=entry.get("subBrandName"),
                category=entry.get("categoryName"),
                subcategory=entry.get("p_subcategoryname"),
                confidence=0.8,
                matched_alias=category,
            ))
        return out[:50]

    def get_products_by_subbrand_category(
        self,
        subbrand: Optional[str] = None,
        category: Optional[str] = None,
        subcategory_contains: Optional[str] = None,
    ) -> List[ResolvedProduct]:
        """Return products from product master by subbrand/category/subcategory (e.g. Style, Interior, economy)."""
        out: List[ResolvedProduct] = []
        for pid, entry in self._by_id.items():
            sb = (entry.get("subBrandName") or "").strip()
            cat = (entry.get("categoryName") or "").strip()
            subcat = (entry.get("p_subcategoryname") or "").strip()
            if subbrand and sb.lower() != subbrand.lower():
                continue
            if category and category.lower() not in cat.lower() and category.lower() not in subcat.lower():
                continue
            if subcategory_contains and subcategory_contains.lower() not in subcat.lower():
                continue
            out.append(ResolvedProduct(
                baseproduct_id=pid,
                product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                subbrand=entry.get("subBrandName"),
                category=entry.get("categoryName"),
                subcategory=entry.get("p_subcategoryname"),
                confidence=0.8,
                matched_alias=subbrand or category or subcategory_contains or "",
            ))
        return out[:50]

    def _get_unique_hierarchy_values(self) -> Dict[str, List[str]]:
        """Return unique subbrands, categories, and subcategories from catalog for query matching."""
        subbrands: set = set()
        categories: set = set()
        subcategories: set = set()
        for entry in self._catalog:
            sb = (entry.get("subBrandName") or "").strip()
            cat = (entry.get("categoryName") or "").strip()
            subcat = (entry.get("p_subcategoryname") or "").strip()
            if sb:
                subbrands.add(sb)
            if cat:
                categories.add(cat)
            if subcat:
                subcategories.add(subcat)
        return {
            "subbrands": sorted(subbrands),
            "categories": sorted(categories),
            "subcategories": sorted(subcategories),
        }

    def get_products_for_query_criteria(self, query: str) -> Dict[str, Any]:
        """
        Detect what the user is asking about (subbrand / category / subcategory) from the query
        and return the list of products that match. Used for "what products in Prime", "interior paints", etc.
        Returns: {"criteria_type": "subbrand"|"category"|"subcategory"|"segment_only"|"all", "criteria_label": str, "products": [...], "count": int}
        """
        q = _fuzzy_norm(query)
        q_lower = q.lower()
        # Luxury vs economy without interior/exterior/subbrand — need scope before listing SKUs
        if (
            "luxury" in q_lower
            and "economy" in q_lower
            and ("which" in q_lower or "what" in q_lower)
            and "product" in q_lower
            and not any(
                x in q_lower
                for x in (
                    "interior",
                    "exterior",
                    "enamel",
                    "waterproof",
                    "prime",
                    "style",
                    "calista",
                    " alldry",
                    " allwood",
                    " artist",
                    "institutional",
                )
            )
        ):
            return {
                "criteria_type": "segment_only",
                "criteria_label": "luxury vs economy",
                "products": [],
                "count": 0,
            }
        out: Dict[str, Any] = {
            "criteria_type": "all",
            "criteria_label": _CRITERIA_LABEL_ALL_PRODUCTS,
            "products": [],
            "count": 0,
        }
        hierarchy_vals = self._get_unique_hierarchy_values()
        subbrands = hierarchy_vals["subbrands"]
        categories = hierarchy_vals["categories"]
        subcategories = hierarchy_vals["subcategories"]

        # 1) Check for subbrand (longest name first so "One" doesn't match before "Prime")
        subbrands_by_len = sorted(subbrands, key=lambda s: -len(s))
        detected_subbrand: Optional[str] = None
        # Subbrands that are common English words: require word boundary
        common_word_subbrands = {"one", "style"}
        for sb in subbrands_by_len:
            if not sb or len(sb) < 2:
                continue
            sb_l = sb.lower()
            if sb_l in common_word_subbrands:
                if re.search(r"\b" + re.escape(sb_l) + r"\b", q_lower):
                    detected_subbrand = sb
                    break
            elif sb_l in q_lower:
                detected_subbrand = sb
                break
        # Common phrasing: "prime range", "tell me about style", "what products in calista"
        if not detected_subbrand:
            for phrase, sb in [
                (_PHRASE_PRIME_RANGE, "Prime"), (_PHRASE_TELL_ME_ABOUT_PRIME, "Prime"),
                ("calista", "Calista"), ("style ", "Style"), (" one ", "One"),
                ("alldry", "Alldry"), ("allwood", "Allwood"), ("artist", "Artist"),
            ]:
                if phrase in q_lower and sb in subbrands:
                    detected_subbrand = sb
                    break

        # 2) Check for category (interior, exterior, enamel, waterproofing, etc.)
        detected_category: Optional[str] = None
        cat_keywords = [
            ("interior", "Interior"), ("exterior", "Exterior"), ("enamel", "Enamels"),
            ("enamels", "Enamels"), ("waterproofing", "Waterproofing"), ("waterproof", "Waterproofing"),
            ("institutional", "Institutional"), ("painting tools", "Painting Tools"),
        ]
        for kw, cat_candidate in cat_keywords:
            if kw in q_lower:
                matching_cats = [c for c in categories if kw in c.lower()]
                if matching_cats:
                    detected_category = _pick_retail_category(matching_cats, kw, q_lower)
                else:
                    detected_category = cat_candidate
                break
        # "interior emulsions" / "interior paints" -> Interior
        if "interior" in q_lower and ("emulsion" in q_lower or "paint" in q_lower) and not detected_category:
            mc = [c for c in categories if "interior" in c.lower()]
            if mc:
                detected_category = _pick_retail_category(mc, "interior", q_lower)
        if not detected_category and "interior" in q_lower:
            mc = [c for c in categories if "interior" in c.lower()]
            if mc:
                detected_category = _pick_retail_category(mc, "interior", q_lower)
        if not detected_category and "exterior" in q_lower:
            mc = [c for c in categories if "exterior" in c.lower()]
            if mc:
                detected_category = _pick_retail_category(mc, "exterior", q_lower)

        # 3) Check for subcategory (exact catalog names: "Ext. Paints Eco.", "Int. Paints Eco.", etc.)
        detected_subcategory: Optional[str] = None
        # Normalize for matching: strip trailing periods so "Ext. Paints Eco" matches "Ext. Paints Eco."
        q_lower_norm = q_lower.rstrip(". ")
        for subcat in subcategories:
            if not subcat or len(subcat) < 3:
                continue
            subcat_norm = subcat.lower().rstrip(". ")
            # Catalog subcategory in query, or query phrase in subcategory (for abbreviations)
            if subcat_norm in q_lower_norm or subcat.lower() in q_lower:
                detected_subcategory = subcat
                break
        if not detected_subcategory:
            for kw in ("economy", "premium", "luxury", "metals", "int.", "ext.", "paints eco", "paints luxury"):
                if kw in q_lower:
                    for sc in subcategories:
                        if not sc or len(sc) < 3:
                            continue
                        sc_l = sc.lower().rstrip(". ")
                        if kw in sc_l or kw.replace(".", "") in sc_l:
                            detected_subcategory = sc
                            break
                    if detected_subcategory:
                        break

        # Build product list from detected criteria
        products: List[ResolvedProduct] = []
        if detected_subbrand or detected_category or detected_subcategory:
            products = self.get_products_by_subbrand_category(
                subbrand=detected_subbrand,
                category=detected_category,
                subcategory_contains=detected_subcategory,
            ) or []
            if detected_subbrand and not detected_category and not detected_subcategory:
                out["criteria_type"] = "subbrand"
                out["criteria_label"] = detected_subbrand
            elif detected_category:
                out["criteria_type"] = "category"
                out["criteria_label"] = detected_category + (f" ({detected_subbrand})" if detected_subbrand else "")
            elif detected_subcategory:
                out["criteria_type"] = "subcategory"
                out["criteria_label"] = detected_subcategory + (f" under {detected_subbrand}" if detected_subbrand else "")
            else:
                out["criteria_label"] = detected_subbrand or "selected"
            out["products"] = products
            out["count"] = len(products)
        else:
            # "All products" / no specific criteria: return full list (capped) for display
            out["criteria_type"] = "all"
            out["criteria_label"] = _CRITERIA_LABEL_ALL_PRODUCTS
            all_products = [
                ResolvedProduct(
                    baseproduct_id=pid,
                    product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                    subbrand=entry.get("subBrandName"),
                    category=entry.get("categoryName"),
                    subcategory=entry.get("p_subcategoryname"),
                    confidence=0.7,
                    matched_alias=None,
                )
                for pid, entry in list(self._by_id.items())[:100]
            ]
            out["products"] = all_products
            out["count"] = len(all_products)

        return out

    def suggest_similar_product_names(self, query_fragment: str, max_results: int = 5) -> List[str]:
        """Best-effort fuzzy suggestions for unknown product names from catalog/alias vocabulary."""
        qn = _fuzzy_norm(query_fragment or "")
        if not qn:
            return []
        vocab: Dict[str, str] = {}
        # Prefer real catalog display names
        for ent in self._by_id.values():
            nm = (ent.get("baseProductName") or ent.get("product_name") or "").strip()
            if not nm:
                continue
            key = _fuzzy_norm(nm)
            if key and key not in vocab:
                vocab[key] = nm
        # Add alias-map keys (spoken forms), mapped back to catalog labels where possible
        for alias_norm, ids in self._alias_map.items():
            a = _fuzzy_norm(alias_norm or "")
            if not a or len(a) < 3:
                continue
            label = vocab.get(a)
            if not label and ids:
                ent = self._by_id.get(str(ids[0]))
                if isinstance(ent, dict):
                    label = (ent.get("baseProductName") or ent.get("product_name") or "").strip()
            if label:
                vocab.setdefault(a, label)
        if not vocab:
            return []
        matches = get_close_matches(qn, list(vocab.keys()), n=max(1, min(10, max_results * 2)), cutoff=0.56)
        out: List[str] = []
        seen: set = set()
        for m in matches:
            lbl = (vocab.get(m) or "").strip()
            if not lbl:
                continue
            lk = lbl.lower()
            if lk in seen:
                continue
            seen.add(lk)
            out.append(lbl)
            if len(out) >= max(1, min(10, max_results)):
                break
        return out

    def get_product_hierarchy(self, subbrand: Optional[str] = None) -> Dict[str, Any]:
        """
        Build hierarchy from catalog: subbrand → category → subcategory → base product.
        Uses subBrandName, categoryName, p_subcategoryname, baseProductName (base product).
        If subbrand is set (e.g. "Prime"), return hierarchy for that subbrand only.
        Used for product-range answers and for scoping retrieval/querying by hierarchy level.
        """
        by_subbrand: Dict[str, Dict[str, Any]] = {}
        subbrands_set: set = set()
        subbrand_filter = (subbrand or "").strip()
        for entry in self._catalog:
            subbrand = (entry.get("subBrandName") or "").strip()
            category = (entry.get("categoryName") or "").strip()
            subcat = (entry.get("p_subcategoryname") or "").strip()
            name = (entry.get("baseProductName") or entry.get("product_name") or "").strip()
            if not subbrand:
                continue
            if subbrand_filter and subbrand.lower() != subbrand_filter.lower():
                continue
            subbrands_set.add(subbrand)
            if subbrand not in by_subbrand:
                by_subbrand[subbrand] = {"product_count": 0, "categories": {}}
            by_subbrand[subbrand]["product_count"] += 1
            cat_key = category or "(Uncategorised)"
            if cat_key not in by_subbrand[subbrand]["categories"]:
                by_subbrand[subbrand]["categories"][cat_key] = {"subcategories": set(), "products": []}
            by_subbrand[subbrand]["categories"][cat_key]["subcategories"].add(subcat or "(None)")
            by_subbrand[subbrand]["categories"][cat_key]["products"].append(name or entry.get("baseproduct_id", ""))
        # Limit example products per category and convert sets to sorted lists
        subbrands_sorted = sorted(subbrands_set)
        out_by_subbrand: Dict[str, Dict[str, Any]] = {}
        for sb in subbrands_sorted:
            data = by_subbrand[sb]
            cats_out = []
            for cat_name in sorted(data["categories"].keys()):
                c = data["categories"][cat_name]
                subcats = sorted(c["subcategories"])
                examples = list(dict.fromkeys(c["products"]))[:5]
                cats_out.append({"name": cat_name, "subcategories": subcats, "example_products": examples})
            out_by_subbrand[sb] = {"product_count": data["product_count"], "categories": cats_out}
        # Major subbrands (display order: One, Style, Calista, Prime, Alldry, Allwood first; then any others from catalog)
        major_order = ["One", "Style", "Calista", "Prime", "Alldry", "Allwood"]
        major_subbrands = [s for s in major_order if s in out_by_subbrand]
        rest_subbrands = [s for s in subbrands_sorted if s not in major_order]
        display_subbrands = major_subbrands + rest_subbrands
        return {
            "total_products": len(self._catalog),
            "subbrand_count": len(subbrands_sorted),
            "subbrands": subbrands_sorted,
            "major_subbrands": major_subbrands,
            "display_subbrands": display_subbrands,
            "by_subbrand": out_by_subbrand,
        }


_catalog_instance: Optional[ProductCatalog] = None
_catalog_lock = threading.Lock()


def get_product_catalog() -> ProductCatalog:
    global _catalog_instance
    if _catalog_instance is None:
        with _catalog_lock:
            if _catalog_instance is None:
                _catalog_instance = ProductCatalog()
    return _catalog_instance
