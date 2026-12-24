"""High-level chat orchestration: router + composer pipeline, session memory, persistence.

Entry point for HTTP: ``process_query`` (sync and streaming callbacks) used by ``backend.routers.chat``.
This module is large by design; start from ``AgentService.process_query`` when debugging answer quality.
"""

import logging
import re

import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from backend.app.executors import get_parallel_executor
from backend.src.storage.session_store import get_session_store
from backend.src.storage.models import ConversationMemory
from backend.app.memory import ConversationState
from backend.app.router import route
from backend.app.answer.composer import compose
from backend.app.guardrails import looks_like_gibberish
from backend.services.agent_helpers import (
    _last_products_to_display_names,
    _load_product_image_mapping,
    _recent_products_display_names,
    focus_resolved_product_for_query,
)
from backend.services.agent_rewrite import try_handle_previous_answer_transform
from backend.src.config.settings import settings as app_settings
from backend.app.kb.prime_product_name import (
    extract_prime_short_names_from_product_name,
    extract_prime_short_names_from_text,
)

logger = logging.getLogger(__name__)

# Canonical string literals used in multiple places (Sonar S1192).
_WALL_N_ROOF = "wall n roof"
_WALL_N_ROOF_COMPACT = "wallnroof"
_WEATHERCOAT = "weathercoat"
_WEATHER_COAT = "weather coat"
_RE_NON_ALNUM = r"[^a-z0-9]+"


def _normalize_for_mention(s: str) -> str:
    """Normalize product name or response text for mention-matching (lowercase, collapse wall n roof variants)."""
    if not s:
        return ""
    t = s.lower().strip()
    t = t.replace(_WALL_N_ROOF_COMPACT, _WALL_N_ROOF).replace(_WALL_N_ROOF, _WALL_N_ROOF)
    return " ".join(t.split())


def _application_segment_for_comparison(p: Any) -> Optional[str]:
    """Return interior | exterior when inferable from catalog fields or stable product-name cues."""
    cat = (getattr(p, "category", None) or "").strip().lower()
    sub = (getattr(p, "subcategory", None) or "").strip().lower()
    blob = f"{cat} {sub}"
    if "exterior" in blob:
        return "exterior"
    if "interior" in blob:
        return "interior"
    nm = (getattr(p, "product_name", None) or "").strip().lower()
    if "true vision" in nm:
        return "exterior"
    if "ever wash" in nm or "ever clear" in nm:
        return "interior"
    return None


def _comparison_catalog_framing_suffix(products: List[Any]) -> str:
    """Interior/exterior hint line so comparisons open with segment, not mid-table specs."""
    parts: List[str] = []
    for p in (products or [])[:8]:
        nm = (getattr(p, "product_name", None) or "").strip()
        if not nm:
            continue
        seg = _application_segment_for_comparison(p)
        if seg:
            parts.append(f"{nm}: {seg}")
    if len(parts) < 2:
        return ""
    return (
        "REPLY FRAMING (catalog — put this first, before any feature table): "
        + "; ".join(parts)
        + ". When interior and exterior products are mixed, the **opening sentence** must say which "
        "products are interior wall lines and which is exterior (do not bury that only in the table)."
    )


_CALISTA_EVER_WASH_NAMING_IDS = frozenset({"942002", "942008", "942003", "942009", "942013"})


def _calista_ever_wash_naming_context_suffix(state: Any) -> str:
    """Avoid LLM conflating Calista Ever Wash with Calista Alpha Ever Wash ('Alpha Ever Wash')."""
    ids: set[str] = set()
    for p in getattr(state, "resolved_products", None) or []:
        pid = getattr(p, "baseproduct_id", None)
        if isinstance(p, dict):
            pid = p.get("baseproduct_id")
        if pid:
            ids.add(str(pid).strip())
    if not (ids & _CALISTA_EVER_WASH_NAMING_IDS):
        return ""
    return (
        "PRODUCT NAMES (required): **Calista Ever Wash** (942002/942008) and **Calista Alpha Ever Wash** (942013) are different SKUs; "
        "never call Calista Ever Wash 'Alpha Ever Wash'. Use the exact catalog name for each product in scope."
    )


def _citation_looks_like_rag_document(c: str) -> bool:
    """True for PDF/RAG-style cites from composer (file stem + page/pages). JSON/catalog cites typically omit this."""
    if not c:
        return False
    s = c.lower()
    return bool(re.search(r",\s*pages?\s+[\d\u2013\u2014\-]", s))


def _filter_resolved_products_by_response(
    resolved_products: List[Any],
    response_text: str,
) -> tuple[List[Any], List[str], List[str]]:
    """
    Return only resolved products that are mentioned in the response text.
    Returns (filtered_products, all_product_ids, unique_product_names).
    - filtered_products: all resolved products whose name appears in the response.
    - all_product_ids: every baseproduct_id for those products (same name can have multiple ids).
    - unique_product_names: each product name once, for display.
    """
    if not response_text or not resolved_products:
        return [], [], []
    response_norm = _normalize_for_mention(response_text)
    filtered: List[Any] = []
    for p in resolved_products:
        name = getattr(p, "product_name", None) or getattr(p, "baseproduct_id", None)
        if isinstance(p, dict):
            name = p.get("product_name") or p.get("baseproduct_id")
        if not name:
            continue
        name_norm = _normalize_for_mention(str(name))
        if not name_norm:
            continue
        if name_norm not in response_norm:
            # Match Prime line codes in the answer (e.g. "I6", "D20") when full name substring fails
            resp_codes = extract_prime_short_names_from_text(response_text)
            prod_codes = extract_prime_short_names_from_product_name(str(name))
            if not (resp_codes and prod_codes and (resp_codes & prod_codes)):
                continue
        filtered.append(p)
    # Unique product names for display (one per product)
    seen_names_norm: set = set()
    unique_names: List[str] = []
    for p in filtered:
        name = getattr(p, "product_name", None) or getattr(p, "baseproduct_id", None)
        if isinstance(p, dict):
            name = p.get("product_name") or p.get("baseproduct_id")
        if not name:
            continue
        name_norm = _normalize_for_mention(str(name))
        if name_norm and name_norm not in seen_names_norm:
            seen_names_norm.add(name_norm)
            unique_names.append(str(name).strip())
    # All ids for these products (same product name can have multiple baseproduct_ids)
    seen_ids: set = set()
    ids: List[str] = []
    for p in filtered:
        pid = getattr(p, "baseproduct_id", None) or getattr(p, "product_id", None)
        if isinstance(p, dict):
            pid = p.get("baseproduct_id") or p.get("product_id")
        if pid:
            pid_str = str(pid).strip()
            if pid_str not in seen_ids:
                seen_ids.add(pid_str)
                ids.append(pid_str)
    return filtered, ids, unique_names


def _products_mentioned_in_response_from_catalog(
    response_text: str,
    catalog: Any,
) -> tuple[List[str], List[str]]:
    """
    Fallback when state.resolved_products is empty (e.g. category query like "products under alldry").
    Find product names mentioned in the response by matching against the catalog; return those names
    and all their baseproduct_ids (same product can have multiple ids).
    """
    if not response_text or not catalog:
        return [], []
    by_id = getattr(catalog, "_by_id", {})
    if not by_id:
        return [], []
    # Build product name -> list of baseproduct_ids (catalog can have multiple ids per name)
    name_to_ids: Dict[str, List[str]] = {}
    for pid, entry in by_id.items():
        name = (entry.get("baseProductName") or entry.get("product_name") or "").strip()
        if name:
            name_to_ids.setdefault(name, []).append(str(pid).strip())
    response_norm = _normalize_for_mention(response_text)
    unique_names: List[str] = []
    all_ids: List[str] = []
    seen_norm: set = set()
    seen_ids: set = set()
    # Prefer longer names first so "Wall n Roof 10" matches before "Wall n Roof"
    for name in sorted(name_to_ids.keys(), key=lambda n: -len(n)):
        name_norm = _normalize_for_mention(name)
        if not name_norm or name_norm in seen_norm:
            continue
        if name_norm not in response_norm:
            continue
        seen_norm.add(name_norm)
        unique_names.append(name)
        for pid in name_to_ids[name]:
            if pid not in seen_ids:
                seen_ids.add(pid)
                all_ids.append(pid)
    return unique_names, all_ids


def _display_product_ids_and_names_for_answer(
    response_text: str,
    resolved_products: List[Any],
) -> tuple[List[str], List[str]]:
    """
    IDs and names to expose for images/UI for this turn only — derived from the answer text,
    not the full session resolution list. Session memory and state.resolved_products are unchanged.
    """
    rt = (response_text or "").strip()
    if not rt:
        return [], []

    _filtered, ids_from_resolved, names_from_resolved = _filter_resolved_products_by_response(
        resolved_products or [], rt
    )

    token_ids: List[str] = []
    cat: Any = None
    try:
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        am = getattr(cat, "_alias_map", {}) or {}
        for tok in extract_prime_short_names_from_text(rt):
            for pid in am.get(tok, []) or []:
                ps = str(pid).strip()
                if ps and ps not in token_ids:
                    token_ids.append(ps)
    except Exception:
        pass

    cat_names: List[str] = []
    cat_ids: List[str] = []
    if cat is not None:
        try:
            cat_names, cat_ids = _products_mentioned_in_response_from_catalog(rt, cat)
        except Exception:
            cat_names, cat_ids = [], []

    # Prefer catalog full-name hits in the answer first (ground truth for Hindi/mixed replies),
    # then resolved products that appear in text, then Prime short codes (i6, d20).
    out_ids: List[str] = []
    seen_i: set = set()
    for pid in cat_ids:
        if pid not in seen_i:
            seen_i.add(pid)
            out_ids.append(pid)
    for pid in ids_from_resolved:
        if pid not in seen_i:
            seen_i.add(pid)
            out_ids.append(pid)
    for pid in token_ids:
        if pid not in seen_i:
            seen_i.add(pid)
            out_ids.append(pid)

    out_names: List[str] = []
    seen_n: set = set()
    for nm in cat_names:
        nn = _normalize_for_mention(nm)
        if nn and nn not in seen_n:
            seen_n.add(nn)
            out_names.append(nm)
    for nm in names_from_resolved:
        nn = _normalize_for_mention(nm)
        if nn and nn not in seen_n:
            seen_n.add(nn)
            out_names.append(nm)
    by_id = getattr(cat, "_by_id", {}) if cat is not None else {}
    for pid in out_ids:
        ent = by_id.get(pid) if by_id else None
        if not isinstance(ent, dict):
            continue
        nm = (ent.get("baseProductName") or ent.get("product_name") or "").strip()
        if not nm:
            continue
        nn = _normalize_for_mention(nm)
        if nn and nn not in seen_n:
            seen_n.add(nn)
            out_names.append(nm)

    return out_ids, out_names


PRODUCT_IMAGE_MAPPING: Dict[str, str] = _load_product_image_mapping()

# Map router intent to LLM query_type. COMPARISON = one bucket; LLM interprets internal/competitor/warranty from context.
_INTENT_TO_QUERY_TYPE = {
    "PRICING": "product_specific",
    "WARRANTY": "warranty",
    "PRODUCT_INFO": "product_specific",
    "PIS": "product_specific",
    "INTERNAL_COMPARISON": "comparison",
    "COMPETITOR_COMPARISON": "comparison",
    "WARRANTY_COMPARISON": "comparison",
    "REWARDS": "product_specific",
    "SHADES_BASES": "product_specific",
    "CERTIFICATION": "product_specific",
    "PITCH": "pitch",
    "GENERAL": "general",
}


def _resolved_baseproduct_ids(resolved: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for p in resolved.get("resolved_products") or []:
        bid = getattr(p, "baseproduct_id", None)
        if bid is None and isinstance(p, dict):
            bid = p.get("baseproduct_id")
        if bid:
            out.append(str(bid).strip())
    return out


def _composer_can_shortcircuit_llm(
    intents: List[str],
    composed: Dict[str, Any],
    resolved: Dict[str, Any],
    *,
    user_query: str = "",
) -> bool:
    """True only when env allows skipping LLM for raw composer tables (off by default)."""
    if not getattr(app_settings, "COMPOSER_SHORTCIRCUIT_LLM", False):
        return False
    if resolved.get("hierarchy_data"):
        return False
    inc = composed.get("incomplete") or []
    if inc:
        return False
    body = (composed.get("response") or "").strip()
    if len(body) < 120:
        return False
    lo = body.lower()
    if lo.startswith("oops") or "don't have information about that" in lo:
        return False
    if len(intents) != 1:
        return False
    intent = intents[0]
    if intent not in ("PRICING", "REWARDS", "SHADES_BASES"):
        return False
    # Loyalty program / narrative REWARDS blocks should always be LLM-formatted.
    try:
        from backend.app.query_signals import query_asks_loyalty_program

        if intent == "REWARDS" and query_asks_loyalty_program(user_query or ""):
            return False
    except Exception:
        pass
    jr = resolved.get("json_results") or {}
    if intent == "PRICING":
        if not any(k.startswith("pricing_") and v for k, v in jr.items()):
            return False
    elif intent == "REWARDS":
        if not (
            jr.get("rewards_program_summary")
            or any("rewards" in k and k != "rewards_program_summary" and v for k, v in jr.items())
        ):
            return False
    elif intent == "SHADES_BASES":
        if not any("shades" in k and v for k, v in jr.items()):
            return False
    return True


_INTERNAL_COMPOSER_MARKERS = (
    "product hierarchy (catalog):",
    "catalog hierarchy (mirror this structure",
    "use only this hierarchy",
    "list or summarize only these products",
    "reply framing (structured catalog data",
    "products matching the user's criteria",
    "output **one markdown bullet per product**",
    "for the assistant only",
    "do not replace sub-bullets with comma-separated text",
)


def _looks_like_internal_composer_context(text: str) -> bool:
    """True when text is raw LLM context from composer, not a user-facing answer."""
    if not (text or "").strip() or len(text) < 80:
        return False
    lo = text.lower()
    hits = sum(1 for m in _INTERNAL_COMPOSER_MARKERS if m in lo)
    if hits >= 2:
        return True
    return hits >= 1 and (
        "product hierarchy (catalog)" in lo or "catalog hierarchy (mirror" in lo
    )


def _llm_service_unavailable_message() -> str:
    """User-safe message when the LLM cannot run (credits, auth, outage)."""
    base = (
        "I'm temporarily unable to generate an answer right now. "
        "Please try again in a moment, or reach out to your respective ASM / RTM / AT"
    )
    flex = (getattr(app_settings, "ACME_FLEX_URL", None) or "").strip()
    if flex:
        base += f" or head on to [Acme FLEX]({flex}) for more information."
    else:
        base += " or head on to Acme FLEX for more information."
    return base + "."


_STRUCTURED_JSON_LLM_FRAMING = (
    "REPLY FRAMING (structured catalog data — for the assistant only):\n"
    "- The excerpts below come from JSON/SQL pricing, rewards, or shades data. They are **source facts**, not text to paste to the user.\n"
    "- Answer **only** what the user asked. Use clear prose, short ## headings, and bullets.\n"
    "- Include **only the relevant** rows, packs, shades, or reward lines — do not dump the full sheet.\n"
    "- Use a **small markdown table** only when the user asked for a table/tabular view or when comparing 3+ numeric columns that need alignment; otherwise prefer bullets.\n"
    "- Never echo internal labels like \"Pricing DPL (916030):\" or semicolon-separated dump lines as your opening.\n"
    "- Copy product names, ₹ amounts, pack sizes, and reward numbers **exactly** from the data.\n\n"
)

_REWARDS_JSON_LLM_FRAMING = (
    "REWARDS REPLY RULE (product-specific rows — critical):\n"
    "- Users mix words freely: reward, loyalty, contractor, dealer, benefit, colour/color stars, program, "
    "points, token, heroes, scheme — **any combination** refers to the same per-SKU reward row.\n"
    "- For each product/pack in the data, always state **all three** components when present: "
    "**Base benefit** (contractor/base), **Token**, and **Total**.\n"
    "- Do **not** answer with only the field the user named (e.g. tokens alone) — still include base and total.\n"
    "- Use the exact numbers from the excerpts; use em dash only when a value is truly missing.\n\n"
)


def _wrap_structured_sections_for_llm(body: str, intents: List[str], query: str) -> str:
    """Prepend instructions so the model formats JSON-backed sections instead of echoing tables."""
    if not (body or "").strip():
        return body
    json_intents = frozenset({"PRICING", "REWARDS", "SHADES_BASES"})
    if not intents or not json_intents.intersection(intents):
        return body
    try:
        from backend.app.query_signals import (
            query_asks_loyalty_program,
            query_asks_product_specific_rewards,
            query_requests_tabular_output,
        )

        if query_requests_tabular_output(query or ""):
            return (
                "The user asked for **tabular** output — you may use a compact markdown table with clear column headers.\n\n"
                + body
            )
        extra = ""
        if "REWARDS" in intents and (
            query_asks_product_specific_rewards(query or "")
            or not query_asks_loyalty_program(query or "")
        ):
            extra = _REWARDS_JSON_LLM_FRAMING
    except Exception:
        extra = ""
    return extra + _STRUCTURED_JSON_LLM_FRAMING + body


def _compact_alnum(s: str) -> str:
    return re.sub(_RE_NON_ALNUM, "", (s or "").lower())


def _comparison_product_labels(state: ConversationState, query: str) -> List[str]:
    """Display / query names for products being compared (for chunk ordering)."""
    out: List[str] = []
    for p in (state.resolved_products or [])[:6]:
        nm = getattr(p, "product_name", None) or getattr(p, "baseproduct_id", None)
        if nm and str(nm).strip():
            out.append(str(nm).strip())
    seen: set = set()
    dedup: List[str] = []
    for x in out:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            dedup.append(x)
    if len(dedup) >= 2:
        return dedup[:6]
    try:
        from backend.app.router import _extract_compare_pair, _normalize_compare_query

        pair = _extract_compare_pair(_normalize_compare_query(query or ""))
        if len(pair) == 2 and pair[0].strip() and pair[1].strip():
            return [pair[0].strip(), pair[1].strip()]
    except Exception:
        pass
    return dedup


def _session_product_context_relevant_to_query(
    query: str,
    state: ConversationState,
    intents: List[str],
) -> bool:
    """Avoid injecting last session products when the user is clearly on a competitor-only thread."""
    if "COMPETITOR_COMPARISON" not in (intents or []):
        return True
    q = (query or "").lower()
    try:
        from backend.src.search.web_search import query_requests_competitor_brand_web_search

        if not query_requests_competitor_brand_web_search(query):
            return True
    except Exception:
        return True
    # User still anchoring to our catalog / a named Acme line — keep session context
    if any(
        a in q
        for a in (
            "acme paints",
            "acme ",
            "our ever clear",
            "ever clear",
            "pure elegance",
            "neo ",
            "calista ",
            "allwood",
            "weathercoat",
            "true look",
            "color smart",
            "e10 ",
            "e50 ",
            "i50 ",
        )
    ):
        return True
    last = getattr(state, "last_products", None) or []
    if not last:
        return True
    try:
        from backend.app.kb.product_catalog import get_product_catalog

        catalog = get_product_catalog()
        names = _last_products_to_display_names(last[:6], catalog)
    except Exception:
        names = [str(p) for p in last[:6]]
    for nm in names:
        tl = (nm or "").lower().strip()
        if len(tl) >= 5 and tl in q:
            return True
        for p in re.split(_RE_NON_ALNUM, tl):
            if len(p) >= 4 and p in q:
                return True
    return False


def _competitor_web_supplement_search_results(
    query: str,
    *,
    competitor_terms: Optional[List[str]] = None,
    force: bool = False,
) -> List[Any]:
    """One Brave call: competitor-root snippets only, as synthetic SearchResult chunks for the main LLM."""
    if not getattr(app_settings, "WEB_SEARCH_SUPPLEMENT_COMPETITOR_COMPARISON", True):
        return []
    if not (getattr(app_settings, "BRAVE_SEARCH_API_KEY", "") or "").strip():
        return []
    try:
        from backend.src.retrieval.semantic_search import SearchResult
        from backend.src.search.web_search import (
            _ACME_ROOTS,
            _host_matches_allowlist,
            competitor_domains_for_text,
            query_requests_competitor_brand_web_search,
            search_whitelisted_web,
            web_search_domains_for_user_query,
        )
    except ImportError as e:
        logger.debug("Competitor web supplement skipped: %s", e)
        return []
    if not force and not query_requests_competitor_brand_web_search(query):
        # Still allow supplement for explicit brand-root queries like "rivalpaints.com gold plan"
        ql = (query or "").lower()
        if not any(x in ql for x in ("rivalpaints.com", "bergerpaints.com", "nerolac.com", "dulux.in", "nipponpaint", "jswpaints", "indigopaints")):
            return []
    # If we have an explicit competitor product/brand mention, search that competitor site(s) preferentially.
    extra = " ".join([t for t in (competitor_terms or []) if t and str(t).strip()][:4]).strip()
    if extra:
        domains = competitor_domains_for_text(extra + " " + (query or ""))
        web_query = f"{extra} {query}".strip()
    else:
        domains = web_search_domains_for_user_query(query)
        web_query = query
    mr = int(getattr(app_settings, "WEB_SEARCH_COMPETITOR_SUPPLEMENT_MAX_RESULTS", 6) or 6)
    mr = max(1, min(mr, 12))
    fresh = (getattr(app_settings, "WEB_SEARCH_FRESHNESS_COMPETITOR", "") or "").strip()
    raw = search_whitelisted_web(web_query, domains=domains, max_results=mr, freshness=fresh or None)
    comp = [r for r in raw if not _host_matches_allowlist((r.site_host or "").strip().lower(), _ACME_ROOTS)]
    if not comp:
        return []
    cap = int(getattr(app_settings, "WEB_SEARCH_SUPPLEMENT_MAX_CHARS", 4000) or 4000)
    lines = [
        "Competitor / industry web results (allowlisted official sites — not Acme Paints unless the URL is ours):",
        "Use these snippets for claims about the **named competitor product**; combine with structured flipbook / mapping for Acme Paints.",
    ]
    for i, r in enumerate(comp, start=1):
        sn = (r.snippet or "").strip()
        lines.append(
            f"[{i}] {r.site_label}\nTitle: {r.title}\nURL: {r.url}\nSnippet: {sn}"
        )
    # Extra guardrails for "range" competitor queries (e.g. Weathercoat): do not invent Acme SKU equiacmeai.
    low_terms = " ".join((competitor_terms or [])).lower()
    if any(x in (query or "").lower() for x in (_WEATHERCOAT, _WEATHER_COAT)) or _WEATHERCOAT in low_terms:
        lines.append(
            "\nRANGE GUARDRAIL (required): The user asked about a competitor *range* (e.g. Weathercoat). "
            "Do NOT map to specific Acme Paints SKUs (E10/E30/E50/E70 etc.) unless those SKUs are explicitly present "
            "in the structured flipbook/mapping rows provided in this context. If no official mapping is present, "
            "answer at a category/segment level (e.g. 'our exterior emulsions / exterior systems') and say that an exact "
            "SKU-to-SKU mapping is not available from official data."
        )
    body = "\n\n".join(lines)
    if len(body) > cap:
        body = body[: cap - 40].rstrip() + "\n\n[Web supplement truncated.]"
    logger.info("Competitor web supplement: %d non-Acme snippet(s)", len(comp))
    return [
        SearchResult(
            chunk_id="web_competitor_supplement",
            text=body,
            score=0.82,
            product_name="Web — competitor sites",
            document_type="web",
            page_number=0,
            access_level="public",
            product_family="unknown",
            version="1.0",
            file_name="",
        )
    ]


def _strip_invented_acme_skus_for_competitor_range(query: str, response_text: str, state: Any, resolved: Dict[str, Any]) -> str:
    """Safety filter: for competitor range queries, avoid hallucinated Acme E## mappings."""
    ql = (query or "").lower()
    if not any(x in ql for x in (_WEATHERCOAT, _WEATHER_COAT)):
        return response_text
    # If user explicitly asked about an Acme SKU, allow.
    if re.search(r"\b[eid]\s*\d{1,3}\b", ql, re.I):
        return response_text
    # If structured competitor mapping/flipbook rows exist, allow naming SKUs (they are grounded).
    jr = (resolved or {}).get("json_results") or {}
    if jr.get("flipbook_named_competitor_acme_skus") or jr.get("competitor_mapping_by_competitor") or jr.get("primary_flipbook_comparison"):
        return response_text
    # If the current turn resolved explicit products, allow.
    if getattr(state, "resolved_products", None):
        return response_text
    txt = response_text or ""
    # Replace explicit "Acme Paints E70 ..." style lines with generic phrasing.
    txt = re.sub(r"(?im)^\s*Acme\s+Acme\s+E\d{2,3}\b[^\n]*$", "Acme Paints exterior emulsions (specific SKU mapping not available).", txt)
    # Remove standalone E## tokens that often appear as invented mappings.
    txt = re.sub(r"\bE\d{2,3}\b", "our exterior emulsions", txt)
    return txt


def _search_result_match_blob(c: Any) -> str:
    return " ".join(
        [
            str(getattr(c, "product_name", "") or ""),
            str(getattr(c, "document_type", "") or ""),
            str(getattr(c, "chunk_id", "") or ""),
        ]
    ).lower()


def _name_match_score(blob: str, product_name: str) -> float:
    """How well chunk metadata matches a catalog or query product label."""
    if not product_name or not blob:
        return 0.0
    bc = _compact_alnum(blob)
    pl = product_name.lower()
    tokens = [t for t in re.split(_RE_NON_ALNUM, pl) if len(t) >= 3]
    pc = _compact_alnum(pl)
    if pc and len(pc) >= 4 and pc in bc:
        return 1.0
    if not tokens:
        return 1.0 if (pc and len(pc) >= 4 and pc in bc) else 0.0
    hits = sum(1 for t in tokens if t in blob or t in bc)
    return hits / len(tokens)


def _interleave_search_results_for_comparison(chunks: List[Any], product_names: List[str]) -> List[Any]:
    """Round-robin chunks by compared product so both products appear early in LLM context (retrieval order is score-only)."""
    if len(product_names) < 2 or len(chunks) < 2:
        return chunks
    names = product_names[:6]
    # 3+ way compares: slightly lower gate so short codes (e.g. E70) still bucket; unbucketed chunks hurt last columns.
    thresh = 0.28 if len(names) >= 3 else 0.34
    buckets: List[List[Any]] = [[] for _ in names]
    rest: List[Any] = []
    for c in chunks:
        blob = _search_result_match_blob(c)
        scores = [_name_match_score(blob, n) for n in names]
        best = max(scores) if scores else 0.0
        if best >= thresh:
            i = max(enumerate(scores), key=lambda t: t[1])[0]
            buckets[i].append(c)
        else:
            rest.append(c)
    # If a named product got no chunks, pull the best-matching unassigned chunk so the LLM is never "blind" for that SKU.
    for i, nm in enumerate(names):
        if buckets[i]:
            continue
        best_j = -1
        best_s = 0.0
        for j, c in enumerate(rest):
            blob = _search_result_match_blob(c)
            s = _name_match_score(blob, nm)
            if s > best_s:
                best_s = s
                best_j = j
        if best_j >= 0 and best_s > 0.0:
            buckets[i].append(rest.pop(best_j))
    out: List[Any] = []
    counts = [0] * len(buckets)
    while True:
        advanced = False
        for i in range(len(buckets)):
            if counts[i] < len(buckets[i]):
                out.append(buckets[i][counts[i]])
                counts[i] += 1
                advanced = True
        if not advanced:
            break
    return out + rest


def _is_pis_fact_followup_query(query: str) -> bool:
    from backend.app.query_signals import query_asks_usage_or_application_instructions

    if query_asks_usage_or_application_instructions(query):
        return True
    q = (query or "").lower()
    return any(
        x in q
        for x in (
            "dilution",
            "dilute",
            "diluting",
            "thinning",
            "mixing",
            "mix with",
            "how much water",
            "mixing ratio",
            "mix ratio",
            "coverage",
            "spread",
            "drying",
            "dry time",
            "recoat",
            "application",
            "how to apply",
            "specification",
            "pot life",
        )
    )


def _pis_focus_match_tokens(query: str, resolved_products: Optional[List[Any]]) -> set[str]:
    from backend.app.kb.prime_product_name import allowed_prime_short_names_for_context

    tokens: set[str] = set(allowed_prime_short_names_for_context(query or "", resolved_products))
    for p in resolved_products or []:
        pname = getattr(p, "product_name", None) or ""
        if isinstance(p, dict):
            pname = p.get("product_name") or ""
        if pname:
            tokens.add(_compact_alnum(str(pname)))
    return {t for t in tokens if len(t) >= 2}


def _prioritize_rag_chunks_for_pis_facts(
    rag_chunks: List[Any],
    query: str,
    state: Any,
) -> List[Any]:
    """Put PIS chunks for resolved product names first so dilution lines survive chunk limits."""
    if not rag_chunks or not _is_pis_fact_followup_query(query):
        return rag_chunks
    resolved = getattr(state, "resolved_products", None) or []
    tokens = _pis_focus_match_tokens(query, resolved)
    if not tokens:
        return rag_chunks

    def tier(c: Any) -> tuple:
        dt = (getattr(c, "document_type", "") or "").lower()
        fn = getattr(c, "file_name", "") or ""
        blob = _compact_alnum(f"{fn}{getattr(c, 'product_name', '') or ''}")
        sc = float(getattr(c, "score", 0.0) or 0.0)
        is_pis = dt == "pis" or "pis" in fn.lower()
        from backend.app.kb.prime_product_name import chunk_signals_prime_short_names

        sig = chunk_signals_prime_short_names(c)
        hit = bool(sig & tokens) or any(tok in blob for tok in tokens if len(tok) >= 3)
        if is_pis and hit:
            return (0, -sc)
        if is_pis:
            return (1, -sc)
        return (2, -sc)

    return sorted(rag_chunks, key=tier)


def _rag_chunks_to_search_results(
    rag_chunks: List[Any],
    *,
    internal_comparison: bool = False,
) -> List[Any]:
    """Convert RAGChunk list to SearchResult list for LLMService. Truncate each chunk text to limit prompt size."""
    from backend.src.retrieval.semantic_search import SearchResult
    from backend.src.generation.pdf_text_spacing import normalize_pdf_extract_spacing
    try:
        max_chunk_chars = getattr(app_settings, "LLM_RAG_CHUNK_MAX_CHARS", 380)
        pis_max = int(getattr(app_settings, "LLM_RAG_CHUNK_MAX_CHARS_PIS", 2400))
        cert_max = int(getattr(app_settings, "LLM_RAG_CHUNK_MAX_CHARS_CERT", 4500))
        brochure_cmp = int(
            getattr(app_settings, "LLM_RAG_CHUNK_MAX_CHARS_COMPARISON_BROCHURE", 1400)
        )
    except Exception:
        max_chunk_chars = 380
        pis_max = 2400
        cert_max = 4500
        brochure_cmp = 1400
    out = []
    for c in rag_chunks or []:
        text = (getattr(c, "text", "") or "").strip()
        text = normalize_pdf_extract_spacing(text)
        dt = (getattr(c, "document_type", "") or "").lower()
        fn = (getattr(c, "file_name", "") or "").lower()
        if dt == "pis" or "pis" in fn:
            lim = pis_max
        elif dt in ("certification", "tds", "msds"):
            lim = cert_max
        elif internal_comparison and dt == "brochure":
            lim = max(max_chunk_chars, brochure_cmp)
        else:
            lim = max_chunk_chars
        if len(text) > lim:
            text = text[:lim] + "..."
        out.append(SearchResult(
            chunk_id=getattr(c, "chunk_id", "") or "",
            text=text,
            score=float(getattr(c, "score", 0.0) or 0),
            product_name=getattr(c, "product_name", "") or "Unknown",
            document_type=(getattr(c, "document_type", "") or "unknown").lower(),
            page_number=int(getattr(c, "page_start", 0) or getattr(c, "payload", {}).get("page_number", 0) or 0),
            access_level=(getattr(c, "payload", None) or {}).get("access_level", "public") or "public",
            product_family=getattr(c, "product_family", "unknown") or "unknown",
            version="1.0",
            file_name=getattr(c, "file_name", None)
            or (getattr(c, "payload", None) or {}).get("file_name")
            or "",
        ))
    return out


def _main_llm_generate_kwargs(
    query: str,
    state: ConversationState,
    resolved: Dict[str, Any],
    composed: Dict[str, Any],
    session_id: Optional[str],
    session_store: Any,
    preloaded_conversation_history: Optional[List[dict]] = None,
) -> Optional[Dict[str, Any]]:
    """Build kwargs for main RAG ``generate_response`` / ``generate_response_stream``; None skips LLM."""
    try:
        from backend.src.retrieval.semantic_search import SearchResult
    except ImportError as e:
        logger.warning("LLM generation skipped (import error): %s", e)
        return None

    rag_chunks = getattr(state, "rag_chunks", []) or resolved.get("rag_chunks", [])
    sections = composed.get("sections", [])
    rr_intents = resolved.get("intents") or []
    json_res = resolved.get("json_results") or {}
    # Competitor comparison: flipbook lives in structured sections; RAG is often irrelevant (e.g. waterproofing).
    # Prepend structured chunk and trim RAG so LLM_CONTEXT_MAX_CHARS does not truncate away the flipbook.
    def _has_flipbook_rows(jr: dict) -> bool:
        if (
            jr.get("competitor_comparison_by_competitor_names")
            or jr.get("primary_flipbook_comparison")
            or jr.get("flipbook_named_competitor_acme_skus")
        ):
            return True
        return any(
            (k.startswith("competitor_comparison_") and k != "competitor_comparison_by_competitor_names" and v)
            for k, v in jr.items()
        )

    def _extract_competitor_terms(jr: dict) -> List[str]:
        terms: List[str] = []
        for t in (jr.get("compare_competitor_product_names") or [])[:6]:
            s = str(t).strip()
            if s and s.lower() not in (x.lower() for x in terms):
                terms.append(s)
        for r in (jr.get("competitor_mapping_by_competitor") or [])[:12]:
            if not isinstance(r, dict):
                continue
            rj = r.get("row_json") or r
            if not isinstance(rj, dict):
                continue
            for k in (
                "competitor_brand",
                "competitor_brand_name",
                "brand",
                "competitor_product_name",
                "competitor_product_name_raw",
                "competitor_product",
                "competitor_product_raw",
                "competitor_name",
                "product_name",
                "product_name_raw",
            ):
                v = rj.get(k) or r.get(k)
                if v:
                    s = str(v).strip()
                    if s and s.lower() not in (x.lower() for x in terms):
                        terms.append(s)
        for r in (jr.get("primary_flipbook_comparison") or [])[:12]:
            if not isinstance(r, dict):
                continue
            for k in ("product_name_raw", "product_name", "brand", "brand_name"):
                v = r.get(k)
                if v:
                    s = str(v).strip()
                    if s and s.lower() not in (x.lower() for x in terms):
                        terms.append(s)
        # If we have an Acme-side product context, include it so queries like
        # "who is competition" after Ever Wash pull the correct competitor equivalents pages.
        try:
            for lp in (getattr(state, "last_products", None) or [])[:2]:
                s = str(lp)
                if "|" in s:
                    s = s.split("|", 1)[1].strip()
                s = s.strip()
                if s and s.lower() not in (x.lower() for x in terms):
                    terms.append(s)
        except Exception:
            pass
        return terms[:8]

    competitor_compare_priority = (
        "COMPETITOR_COMPARISON" in rr_intents
        or bool(json_res.get("competitor_comparison_by_competitor_names"))
        or bool(json_res.get("competitor_mapping_by_competitor"))
        or bool(json_res.get("primary_flipbook_comparison"))
        or len(json_res.get("compare_competitor_product_names") or []) >= 2
        or bool(json_res.get("compare_two_full_retrieval"))
        or _has_flipbook_rows(json_res)
        or bool(json_res.get("flipbook_named_competitor_acme_skus"))
    )
    competitor_terms = _extract_competitor_terms(json_res) if competitor_compare_priority else []
    comp_labels = _comparison_product_labels(state, query)
    rag_chunks = _prioritize_rag_chunks_for_pis_facts(rag_chunks or [], query, state)
    internal_cmp = "INTERNAL_COMPARISON" in rr_intents and len(comp_labels) >= 2
    context_chunks = _rag_chunks_to_search_results(rag_chunks, internal_comparison=internal_cmp)
    if internal_cmp:
        context_chunks = _interleave_search_results_for_comparison(context_chunks, comp_labels)
    try:
        max_chunks = getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS", 14)
    except Exception:
        max_chunks = 14
    if json_res.get("compare_two_full_retrieval") and _has_flipbook_rows(json_res):
        max_chunks = 0
    elif competitor_compare_priority:
        max_chunks = min(max_chunks, 6)
    if (
        competitor_compare_priority
        and len(rr_intents) > 1
        and "PRODUCT_INFO" in rr_intents
    ):
        max_chunks = min(max_chunks, 4)
    # JSON-heavy single intents: structured sections already carry facts — cap noisy RAG for speed/tokens.
    json_light_rag_intents = frozenset({"PRICING", "SHADES_BASES"})
    if (
        sections
        and len(rr_intents) == 1
        and rr_intents[0] in json_light_rag_intents
        and not competitor_compare_priority
    ):
        cap_json = int(getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS_PRICING", 4))
        max_chunks = min(max_chunks, cap_json)
    elif (
        len(rr_intents) == 1
        and rr_intents[0] == "REWARDS"
        and not competitor_compare_priority
    ):
        from backend.app.query_signals import query_asks_loyalty_program

        if query_asks_loyalty_program(query or ""):
            cap_r = int(getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS_REWARDS_PROGRAM", 10))
            max_chunks = max(max_chunks, min(cap_r, 14))
        else:
            max_chunks = min(max_chunks, 4)
    elif "WARRANTY" in rr_intents and not competitor_compare_priority:
        if resolved.get("warranty_summary_only"):
            max_chunks = min(max_chunks, 3)
            try:
                from backend.app.warranty_query import rag_warranty_chunk_is_schedule_table

                context_chunks = [
                    c
                    for c in context_chunks
                    if not rag_warranty_chunk_is_schedule_table(getattr(c, "text", None) or "")
                ]
            except Exception:
                pass
        else:
            cap_w = int(getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS_WARRANTY", 14))
            max_chunks = max(max_chunks, min(cap_w, 20))
    elif "CERTIFICATION" in rr_intents and not competitor_compare_priority:
        cap_c = int(getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS_CERTIFICATION", 14))
        max_chunks = max(max_chunks, min(cap_c, 20))
    _cmp_intents = frozenset({"INTERNAL_COMPARISON", "WARRANTY_COMPARISON"})
    if (
        rr_intents
        and _cmp_intents.intersection(rr_intents)
        and not competitor_compare_priority
    ):
        cap_cmp = int(getattr(app_settings, "LLM_CONTEXT_MAX_CHUNKS_COMPARISON", 8))
        if "INTERNAL_COMPARISON" in rr_intents and len(comp_labels) >= 2:
            n = len(comp_labels)
            # N-way compare needs enough chunks per product; default cap (8) drops the third SKU from context.
            need = min(36, max(cap_cmp, n * 5 + 4))
            max_chunks = max(max_chunks, need)
        else:
            max_chunks = min(max_chunks, cap_cmp)
    if len(context_chunks) > max_chunks:
        context_chunks = context_chunks[:max_chunks]
    try:
        max_body = int(getattr(app_settings, "LLM_STRUCTURED_BODY_MAX_CHARS", 4200))
    except Exception:
        max_body = 4200
    if competitor_compare_priority:
        try:
            max_body = min(
                max_body,
                int(getattr(app_settings, "LLM_STRUCTURED_BODY_MAX_CHARS_COMPETITOR", 2600)),
            )
        except Exception:
            max_body = min(max_body, 2600)
    if sections and not context_chunks:
        # No RAG but we have JSON-derived sections (e.g. pricing, rewards)
        body = _wrap_structured_sections_for_llm("\n\n".join(sections), rr_intents, query)
        if len(body) > max_body:
            body = body[:max_body] + "\n\n[Context truncated for length.]"
        structured_only = [
            SearchResult(
                chunk_id="structured",
                text=body,
                score=1.0,
                product_name="Catalog excerpts",
                document_type="json",
                page_number=0,
                access_level="public",
                product_family="unknown",
                version="1.0",
            )
        ]
        if competitor_compare_priority:
            web_extra = _competitor_web_supplement_search_results(
                query,
                competitor_terms=competitor_terms,
                force=True,
            )
            context_chunks = structured_only + (web_extra or [])
        else:
            context_chunks = structured_only
    elif sections:
        # JSON / composer sections for the LLM only (no visible header — models echoed "Structured data…" into chat).
        body = _wrap_structured_sections_for_llm("\n\n".join(sections), rr_intents, query)
        if len(body) > max_body:
            body = body[:max_body] + "\n\n[Context truncated for length.]"
        structured_chunk = SearchResult(
            chunk_id="structured",
            text=body,
            score=0.9,
            product_name="Catalog excerpts",
            document_type="json",
            page_number=0,
            access_level="public",
            product_family="unknown",
            version="1.0",
        )
        if competitor_compare_priority:
            web_extra = _competitor_web_supplement_search_results(
                query,
                competitor_terms=competitor_terms,
                force=True,
            )
            context_chunks = [structured_chunk] + (web_extra or []) + context_chunks
        else:
            context_chunks.append(structured_chunk)

    if not context_chunks:
        logger.info("_generate_with_llm: no context_chunks (RAG + sections empty), skipping LLM.")
        return None

    # Conversation history for follow-up context (turn count from SESSION_LLM_HISTORY_MAX_TURNS).
    # Use preloaded when caller already fetched it in parallel with route/compose to save a round-trip.
    conversation_history: List[dict] = []
    if preloaded_conversation_history is not None:
        conversation_history = list(preloaded_conversation_history) if preloaded_conversation_history else []
    elif session_id and session_store:
        try:
            _ht = int(getattr(app_settings, "SESSION_LLM_HISTORY_MAX_TURNS", 2) or 2)
            history_items = session_store.get_conversation_history_for_llm(session_id, max_turns=max(1, _ht))
            conversation_history = [h.to_dict() if hasattr(h, "to_dict") else {"role": getattr(h, "role", "user"), "content": getattr(h, "content", "")} for h in (history_items or [])]
        except Exception:
            pass

    context_summary = getattr(state, "context_summary", None) or ""
    if not context_summary and (getattr(state, "last_products", None) or getattr(state, "last_intent", None)):
        parts = []
        # Do not inject previous product when the current query is unrelated (e.g. contact/office) so we don't append warranty etc.
        try:
            from backend.app.router import _is_contact_or_office_query
            if _is_contact_or_office_query(query or ""):
                pass  # leave parts empty so we don't add "Current/recent products"
            elif not _session_product_context_relevant_to_query(query, state, rr_intents):
                parts.append(
                    "Reply framing (required): The user is focused on a **competitor product** named in their message. "
                    "Answer about that competitor using structured flipbook/mapping and the web supplement when present. "
                    "Do **not** substitute a Acme Paints SKU from a prior turn unless the user names it or structured context ties it."
                )
            else:
                if getattr(state, "last_products", None):
                    try:
                        from backend.app.kb.product_catalog import get_product_catalog
                        catalog = get_product_catalog()
                        display_names = _last_products_to_display_names(state.last_products[:5], catalog)
                        parts.append("Current/recent products: " + ", ".join(display_names))
                    except Exception:
                        parts.append("Current/recent products: " + ", ".join(str(p) for p in state.last_products[:5]))
                if getattr(state, "last_intent", None):
                    parts.append("Last topic: " + state.last_intent)
        except Exception:
            if not _session_product_context_relevant_to_query(query, state, rr_intents):
                parts.append(
                    "Reply framing (required): Competitor-focused question — do not assume the prior turn's Acme product unless named."
                )
            else:
                if getattr(state, "last_products", None):
                    try:
                        from backend.app.kb.product_catalog import get_product_catalog
                        catalog = get_product_catalog()
                        display_names = _last_products_to_display_names(state.last_products[:5], catalog)
                        parts.append("Current/recent products: " + ", ".join(display_names))
                    except Exception:
                        parts.append("Current/recent products: " + ", ".join(str(p) for p in state.last_products[:5]))
                if getattr(state, "last_intent", None):
                    parts.append("Last topic: " + state.last_intent)
        context_summary = " | ".join(parts) if parts else ""

    # When user asks "difference between them" / "compare them", clarify that "them" = the two options from previous answer
    q_lower_ctx = (query or "").lower()
    if any(p in q_lower_ctx for p in ("difference between them", "difference between these", "compare them", "compare these", "difference between the two", "compare the two")):
        last = getattr(state, "last_products", None) or []
        if len(last) >= 2:
            try:
                from backend.app.kb.product_catalog import get_product_catalog
                catalog = get_product_catalog()
                two_names = _recent_products_display_names(last, catalog, n=2)
            except Exception:
                from backend.app.memory import pair_product_tokens

                two_names = [
                    str(p).split("|", 1)[-1].strip() if "|" in str(p) else str(p)
                    for p in pair_product_tokens(last)
                ]
            if two_names:
                suffix = f"User is asking for the difference between these two from the previous answer: {' and '.join(two_names)}. Compare only these two products."
                context_summary = (context_summary or "").strip()
                context_summary = f"{context_summary} | {suffix}" if context_summary else suffix
    # When user says "its" / "it" (e.g. "what is its warranty?"), scope to the single most recent product only
    if any(p in q_lower_ctx for p in (" its ", " it ", " it?", " it.", " it,")):
        last = getattr(state, "last_products", None) or []
        if last:
            try:
                from backend.app.kb.product_catalog import get_product_catalog
                catalog = get_product_catalog()
                one_name = _recent_products_display_names(last, catalog, n=1)
                if one_name:
                    name = one_name[0]
                else:
                    from backend.app.memory import recent_product_tokens

                    _rt = recent_product_tokens(last, 1)
                    s0 = str(_rt[0]) if _rt else str(last[-1])
                    name = s0.split("|", 1)[-1].strip() if "|" in s0 else s0
            except Exception:
                from backend.app.memory import recent_product_tokens

                _rt = recent_product_tokens(last, 1)
                s0 = str(_rt[0]) if _rt else str(last[-1])
                name = s0.split("|", 1)[-1].strip() if "|" in s0 else s0
            suffix = f"Most recent product (use for 'its'/'it'): {name}. Answer only about this product; do not include other products."
            context_summary = (context_summary or "").strip()
            context_summary = f"{context_summary} | {suffix}" if context_summary else suffix

    _ew_suffix = _calista_ever_wash_naming_context_suffix(state)
    if _ew_suffix:
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_ew_suffix}" if context_summary else _ew_suffix

    if resolved.get("warranty_summary_only"):
        _warr_sum = (
            "WARRANTY (summary only): User asked for the main warranty period / headline terms — "
            "not claim schedules. Reply in **at most 3–5 short bullets**: maximum warranty years, "
            "eligible system or topcoat in one line, and one key condition if stated. "
            "**Do not** include year-by-year replacement cost % tables, E50/E70/E90 schedule grids, "
            "defect parameter tables (chalking/flaking/peeling), claim procedures, or long legal sections."
        )
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_warr_sum}" if context_summary else _warr_sum

    _comp_intents = frozenset({"COMPETITOR_COMPARISON", "WARRANTY_COMPARISON"})
    _intent_set = set(resolved.get("intents") or getattr(state, "detected_intents", []) or [])
    if competitor_compare_priority:
        _neutral_cmp = (
            "Reply framing (required): Neutral comparison only — side-by-side facts from context for Acme Paints "
            "and named competitor(s). No winner, no 'better/worse/superior', no recommendation, no service-quality opinions."
        )
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_neutral_cmp}" if context_summary else _neutral_cmp
    elif not _comp_intents.intersection(_intent_set):
        qlow = (query or "").lower()
        _comp_signals = (
            "competitor", "equivalent", " versus ", " vs ", "compare", "comparison", "muqabala",
            "rival paints", "rivalpaints", "berger", "nerolac", "dulux", "competition",
        )
        if not any(s in qlow for s in _comp_signals):
            _acme_only = (
                "Reply framing (required): Acme Paints product assistant — answer ONLY about Acme Paints using context. "
                "Do NOT mention competitor brands or products. Use exact product names, prices, warranty, and features "
                "from context; never invent or substitute similar-sounding SKUs."
            )
            context_summary = (context_summary or "").strip()
            context_summary = f"{context_summary} | {_acme_only}" if context_summary else _acme_only

    # Prefer router's final intents (e.g. COMPETITOR_COMPARISON after competitor-name flipbook path)
    intents = resolved.get("intents") or getattr(state, "detected_intents", []) or []
    if "PITCH" in intents:
        query_type = "pitch"
    else:
        query_type = _INTENT_TO_QUERY_TYPE.get(intents[0] if intents else "", "general")
    # When user asks for comparison table/structured format, use comparison so LLM returns markdown table not JSON
    if "INTERNAL_COMPARISON" in intents:
        q_lower = (query or "").lower()
        if any(c in q_lower for c in ("structured comparison", "table", "tabular", "headers", "bullets", "comparison table", "with headers", "with table")):
            query_type = "comparison"
    detected_product = None
    comparison_products: List[str] = []
    for p in (state.resolved_products or [])[:5]:
        name = getattr(p, "product_name", None) or getattr(p, "baseproduct_id", None)
        if name:
            if not detected_product:
                detected_product = str(name)
            comparison_products.append(str(name))

    # Singular "its/it" follow-ups: lock to most recent session product, not first in a compare pair.
    _q_lock = (query or "").lower()
    _singular_lock = any(
        p in _q_lock for p in (" its ", " it ", " it?", " it.", " it,")
    )
    if _singular_lock and getattr(state, "last_products", None):
        try:
            from backend.app.kb.product_catalog import get_product_catalog

            _focus = _recent_products_display_names(
                state.last_products, get_product_catalog(), n=1
            )
            if _focus:
                detected_product = _focus[0]
        except Exception:
            pass

    if detected_product and query_type in ("pitch", "warranty", "product_specific") and len(comparison_products) <= 1:
        _lock = (
            f"PRODUCT LOCK (required): Answer only about **{detected_product}**. "
            "Do not mention Color Smart Shine, Alpha Color Smart, Neo Star, Neo Star Shine, or other similar SKUs "
            f"unless the user explicitly named them in this message. Color Smart, Color Smart Shine, Alpha Color Smart, "
            "and Neo Star are different products — never combine names (e.g. do not say 'Neo Star Color Smart')."
        )
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_lock}" if context_summary else _lock
        # Strip any stale "Current product:" line that references a *different* product.
        # Without this, the LLM sees both "Current product: Old Product" (from previous-turn memory)
        # and "PRODUCT LOCK: Answer only about New Product", which are contradictory signals.
        if context_summary and "current product:" in context_summary.lower():
            _cs_parts_lock = [p.strip() for p in context_summary.split(" | ") if p.strip()]
            _cs_cleaned_lock = []
            for _csp in _cs_parts_lock:
                if _csp.lower().startswith("current product:"):
                    _cp_val = _csp[len("current product:"):].strip().lower()
                    if detected_product.lower() in _cp_val or _cp_val in detected_product.lower():
                        _cs_cleaned_lock.append(_csp)
                    # else: stale — drop it; PRODUCT LOCK already names the correct product
                else:
                    _cs_cleaned_lock.append(_csp)
            context_summary = " | ".join(_cs_cleaned_lock)

    if "INTERNAL_COMPARISON" in intents and len(comparison_products) >= 2:
        listed = ", ".join(comparison_products[:6])
        _suffix = (
            "INTERNAL COMPARISON: Compare these Acme Paints products: "
            + listed
            + ". Address EVERY product listed with facts from context; do not say you lack information about one "
            "if PIS/brochure or structured data covers it. Prefer one markdown table with one column per product when comparing three or more."
        )
        _frame = _comparison_catalog_framing_suffix(getattr(state, "resolved_products", None) or [])
        _suffix = f"{_suffix} | {_frame}" if _frame else _suffix
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_suffix}" if context_summary else _suffix

    if "SHADES_BASES" in intents and len(comparison_products) > 1:
        _unique_shade_prods = list(dict.fromkeys(comparison_products))
        _shade_listed = ", ".join(_unique_shade_prods[:4])
        _shade_note = (
            f"SHADES COMPARISON: Compare shade and base information for: {_shade_listed}. "
            "Answer for each product separately with its shade count and bases, then state which has more shades."
        )
        context_summary = (context_summary or "").strip()
        context_summary = f"{context_summary} | {_shade_note}" if context_summary else _shade_note

    try:
        # Confidence from retrieval strength (chunk scores + count) — avoids flat ~0.75 for all answers
        n = len(context_chunks or [])
        scores = [float(getattr(c, "score", 0) or 0) for c in (context_chunks or [])[:16]]
        avg = sum(scores) / len(scores) if scores else 0.0
        retrieval_confidence = min(
            0.93,
            max(
                0.68,
                0.62 + 0.28 * min(max(avg, 0.35), 0.95) + 0.012 * min(n, 10),
            ),
        )
        qlow = (query or "").lower()
        if any(
            p in qlow
            for p in (
                "our website",
                "your website",
                "acme paints website",
                "official website",
                "company website",
                "acme website",
                "prime website",
            )
        ):
            retrieval_confidence = max(retrieval_confidence, 0.86)

        answer_style_preference = None
        try:
            from backend.app.memory import (
                detect_answer_style_preference,
                resolve_answer_style_preference,
            )

            session_mem = getattr(state, "session_memory", None) or {}
            stored_style = session_mem.get("answer_style_preference")
            answer_style_preference = resolve_answer_style_preference(query, stored_style)
        except Exception:
            pass

        return {
            "query": query,
            "context_chunks": context_chunks,
            "retrieval_confidence": retrieval_confidence,
            "detected_product": detected_product,
            "query_type": query_type,
            "conversation_history": conversation_history or None,
            "comparison_products": comparison_products if len(comparison_products) > 1 else None,
            "context_summary": context_summary or None,
            "generic_paint_quantity_example": bool(resolved.get("generic_paint_quantity_example")),
            "paint_quantity_product_switch_followup": bool(resolved.get("paint_quantity_product_switch_followup")),
            "multi_part_paint_query": bool(resolved.get("multi_part_paint_query")),
            "answer_style_preference": answer_style_preference,
        }
    except Exception as e:
        logger.warning("LLM generation prep failed, using composed response: %s", e)
        return None


def _generate_with_llm(
    query: str,
    state: ConversationState,
    resolved: Dict[str, Any],
    composed: Dict[str, Any],
    session_id: Optional[str],
    session_store: Any,
    preloaded_conversation_history: Optional[List[dict]] = None,
) -> Optional[Dict[str, Any]]:
    """Run LLM generation over retrieved context (old-flow style)."""
    spec = _main_llm_generate_kwargs(
        query, state, resolved, composed, session_id, session_store, preloaded_conversation_history
    )
    if spec is None:
        return None
    try:
        from backend.src.generation.llm_service import get_llm_service

        return get_llm_service().generate_response(**spec)
    except Exception as e:
        logger.warning("LLM generation failed, using composed response: %s", e)
        return None


def _generate_with_llm_stream(
    query: str,
    state: ConversationState,
    resolved: Dict[str, Any],
    composed: Dict[str, Any],
    session_id: Optional[str],
    session_store: Any,
    preloaded_conversation_history: Optional[List[dict]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream main RAG LLM tokens; last event is ``complete`` with the same result shape as ``_generate_with_llm``."""
    spec = _main_llm_generate_kwargs(
        query, state, resolved, composed, session_id, session_store, preloaded_conversation_history
    )
    if spec is None:
        yield {"type": "complete", "result": None}
        return
    try:
        from backend.src.generation.llm_service import get_llm_service

        yield from get_llm_service().generate_response_stream(**spec)
    except Exception as e:
        logger.warning("LLM stream failed: %s", e)
        yield {"type": "complete", "result": None}


def _try_web_search_fallback(query: str) -> Tuple[Optional[Dict[str, Any]], int]:
    """
    When we have no RAG/JSON context, try Brave search on allowlisted domains (single API call,
    site: OR-chain) and generate an answer from vetted snippets with strict site attribution.
    Returns (result dict or None, web_search_ms). LLM ms are on the dict as llm_latency_ms when present.
    Only runs when BRAVE_SEARCH_API_KEY is set; does not block the happy path.
    """
    if not (getattr(app_settings, "BRAVE_SEARCH_API_KEY", "") or "").strip():
        return None, 0
    query = (query or "").strip()
    if not query:
        return None, 0
    try:
        from backend.src.search.web_search import (
            search_whitelisted_web,
            result_to_llm_dict,
            web_search_domains_for_user_query,
        )
        from backend.src.generation.llm_service import get_llm_service
    except ImportError as e:
        logger.debug("Web search fallback skipped (import): %s", e)
        return None, 0
    try:
        t_search = time.perf_counter()
        domains = web_search_domains_for_user_query(query)
        results = search_whitelisted_web(
            query,
            domains=domains,
            max_results=getattr(app_settings, "WEB_SEARCH_MAX_RESULTS", 5),
        )
        web_search_ms = int((time.perf_counter() - t_search) * 1000)
        if not results:
            return None, web_search_ms
        llm = get_llm_service()
        web_dicts = [result_to_llm_dict(r) for r in results]
        out = llm.generate_response_from_web_context(query, web_dicts)
        answer = (out.get("response") or "").strip()
        if not answer or len(answer) < 40:
            return None, web_search_ms
        # Avoid returning an "I don't have information" style answer from web context
        lower = answer.lower()
        if any(lower.startswith(p) for p in ("i don't have", "i don't have enough", "oops, it seems like i don't have")):
            return None, web_search_ms
        logger.info("Web search fallback answered from %d allowlisted root(s): %s", len(domains), domains)
        return out, web_search_ms
    except Exception as e:
        logger.warning("Web search fallback failed: %s", e)
        return None, 0


def _use_router_composer() -> bool:
    return getattr(app_settings, "USE_ROUTER_COMPOSER", True)


def _query_timing_footer(t_request_start: float, retrieval_ms: int, llm_ms: int) -> Dict[str, Any]:
    from backend.app.kb.pipeline_timings import pipeline_timings_for_response

    footer: Dict[str, Any] = {
        "retrieval_time_ms": retrieval_ms,
        "llm_time_ms": llm_ms,
        "total_time_ms": int((time.perf_counter() - t_request_start) * 1000),
    }
    footer.update(pipeline_timings_for_response())
    # k6 / QA expect ``stream_time_to_first_chunk_ms`` on every response. Streaming sets it on first
    # delta; non-streaming and no-token paths otherwise leave null — approximate pre-generation wall time.
    if footer.get("stream_time_to_first_chunk_ms") is None:
        pre_llm = max(0, int(footer["total_time_ms"]) - int(llm_ms or 0))
        footer["stream_time_to_first_chunk_ms"] = pre_llm
    return footer


class AgentService:
    def __init__(self):
        self.session_store = get_session_store()

    def process_query(
        self,
        query: str,
        user_id: str,
        persona: str,
        session_id: str,
        on_llm_delta: Optional[Callable[[str], None]] = None,
    ) -> Dict:
        try:
            if _use_router_composer():
                result = self._process_with_router_composer(
                    query, user_id, persona, session_id, on_llm_delta=on_llm_delta
                )
            else:
                result = self._process_with_legacy_agent(query, user_id, persona, session_id)

            return result
        except Exception as e:
            logger.error(f"Agent processing failed: {e}")
            raise

    def _process_with_router_composer(
        self,
        query: str,
        user_id: str,
        persona: str,
        session_id: str,
        on_llm_delta: Optional[Callable[[str], None]] = None,
    ) -> Dict:
        """Load state -> route -> compose -> save state."""
        t_request_start = time.perf_counter()
        from backend.app.kb.pipeline_timings import reset_pipeline_timings

        reset_pipeline_timings(t_request_start)
        # Gibberish / random input: ask user to repeat instead of running retrieval
        if looks_like_gibberish(query or ""):
            return {
                "response": "I wasn't able to understand your question. Could you please repeat or rephrase what you'd like to know about Acme Paints products?",
                "confidence": 0.0,
                "citations": [],
                "message_id": None,
                "metadata": {"query_type": "unclear", "intents": []},
                **_query_timing_footer(t_request_start, 0, 0),
            }

        _response_cache_key: Optional[str] = None
        memory = None
        recent_summary = None
        conversation_history_preloaded = None
        if session_id:
            rt = int(getattr(app_settings, "SESSION_RECENT_SUMMARY_MAX_TURNS", 3) or 3)
            rq = int(getattr(app_settings, "SESSION_RECENT_SUMMARY_Q_CHARS", 180) or 180)
            ra = int(getattr(app_settings, "SESSION_RECENT_SUMMARY_A_CHARS", 280) or 280)
            hist_turns = int(getattr(app_settings, "SESSION_LLM_HISTORY_MAX_TURNS", 2) or 2)
            try:
                ex = get_parallel_executor()
                f_mem = ex.submit(self.session_store.get_session_memory, session_id)
                f_sum = ex.submit(
                    self.session_store.get_recent_conversation_summary_text,
                    session_id,
                    rt,
                    rq,
                    ra,
                )
                f_hist = ex.submit(
                    self.session_store.get_conversation_history_for_llm,
                    session_id,
                    max(1, hist_turns),
                )
                try:
                    memory = f_mem.result()
                except Exception as e:
                    logger.warning("Could not load session memory for %s: %s", session_id, e)
                try:
                    recent_summary = f_sum.result()
                except Exception as e:
                    logger.debug("Could not build recent conversation summary: %s", e)
                try:
                    conversation_history_preloaded = f_hist.result()
                except Exception as e:
                    logger.debug("Could not load conversation history: %s", e)
            except Exception as e:
                logger.debug("Parallel session load failed, using sequential: %s", e)
                try:
                    memory = self.session_store.get_session_memory(session_id)
                except Exception as e2:
                    logger.warning("Could not load session memory for %s: %s", session_id, e2)
                try:
                    recent_summary = self.session_store.get_recent_conversation_summary_text(
                        session_id, rt, rq, ra
                    )
                except Exception as e2:
                    logger.debug("Could not build recent conversation summary: %s", e2)
                try:
                    conversation_history_preloaded = self.session_store.get_conversation_history_for_llm(
                        session_id, max(1, hist_turns)
                    )
                except Exception as e2:
                    logger.debug("Could not load conversation history: %s", e2)
        session_memory = memory.to_dict() if memory else None
        state = ConversationState.from_session_memory(session_memory)

        # Enrich context with summary of last few chats so we don't lose scope on follow-ups
        if recent_summary and recent_summary.strip():
            prefix = "Recent conversation (for follow-up context): "
            merged = (
                (state.context_summary or "").strip() + "\n" + prefix + recent_summary.strip()
            ).strip()
            cap = int(getattr(app_settings, "SESSION_CONTEXT_SUMMARY_MAX_CHARS", 900) or 900)
            if len(merged) > cap:
                merged = "… " + merged[-(cap - 2) :].lstrip()
            state.context_summary = merged

        transform_result = try_handle_previous_answer_transform(
            query=query,
            user_id=user_id,
            persona=persona,
            session_id=session_id,
            session_store=self.session_store,
            logger=logger,
        )
        if transform_result:
            timing = transform_result.pop("_timing", None) or {}
            llm_ms = int(timing.get("llm_ms", 0) or 0)
            return {**transform_result, **_query_timing_footer(t_request_start, 0, llm_ms)}

        # Normalize common typos so intent/product resolution works (e.g. warramty -> warranty)
        try:
            from backend.app.router import _normalize_query_typos, _query_looks_like_scope_correction
            query_normalized = _normalize_query_typos(query or "")
        except Exception:
            query_normalized = query or ""
            _query_looks_like_scope_correction = lambda _: False  # type: ignore
        # Optional: rephrase short follow-up using context; overwrite guardrail: if user mentions explicit product/intent, use query as-is
        effective_query = query_normalized
        q_lower = (query_normalized or "").lower().strip()

        # "Which is better?" with no named SKUs — compare last two products from session history.
        try:
            from backend.app.router import _is_vague_recommendation
            from backend.app.kb.product_catalog import get_product_catalog

            _cat_pre = get_product_catalog()
            _pre_resolved = _cat_pre.resolve_all_relevant_products(query_normalized, state)
            if _is_vague_recommendation(query_normalized, _pre_resolved):
                hist_names: List[str] = []
                if memory and getattr(memory, "comparison_set", None):
                    hist_names = [str(x) for x in memory.comparison_set if x][:2]
                if len(hist_names) < 2 and memory and getattr(memory, "product_history", None):
                    hist_names = [str(x) for x in memory.product_history if x][-2:]
                if len(hist_names) < 2 and len(state.last_products or []) >= 2:
                    hist_names = _recent_products_display_names(
                        state.last_products, _cat_pre, n=2
                    )
                if len(hist_names) >= 2:
                    effective_query = (
                        f"Compare {hist_names[0]} and {hist_names[1]}: {query_normalized}"
                    )
                    logger.info(
                        "Implicit compare from session history: %s",
                        effective_query[:140],
                    )
        except Exception:
            pass

        # Include comparison / multi-entity cues so we do NOT treat "X and Y" product questions as anaphoric follow-ups.
        explicit_signals = [
            "warranty", "price", "mrp", "dpl", "reward", "shade", "compare", "competitor", "competition",
            "market", "pitch", "certificate", "pis", "calista", "style", "prime", "one ", "alldry", "allwood",
            "interior", "enamel", "difference", "between ", " versus", " vs ",
            # PIS / application topics (avoid gluing previous SKU to a new product follow-up)
            "dilution", "dilute", "diluting", "thinning", "mixing", "coverage", "spread",
        ]
        has_explicit = any(s in q_lower for s in explicit_signals) or len(q_lower.split()) > 8
        # Anaphora: "their", "them", "these", "those" refer to previously discussed products — scope the query for routing
        anaphora_words = ("their", "them", "these", "those", "it ", " its", "that ", "this ")
        has_anaphora = any(w in q_lower for w in anaphora_words)
        # "its" / "it" = single most recent product; "them"/"these"/"those" = can be pair or list
        singular_anaphora = " its " in q_lower or " it " in q_lower or q_lower.strip().endswith(" it") or q_lower.strip().endswith(" it?")
        # "Difference between them" / "compare them" = user means the two options just discussed; scope to pair
        difference_them_phrases = ("difference between them", "difference between these", "compare them", "compare these", "difference between the two", "compare the two")
        plural_anaphora_words = ("them", "those", "both", "these two", "those two", "the two")
        has_plural_anaphora = any(w in q_lower for w in plural_anaphora_words)
        scope_to_pair = has_anaphora and state.last_products and any(p in q_lower for p in difference_them_phrases)
        # For plural anaphora ("their warranty", "compare them"), prefer the explicit comparison_set if set.
        if has_plural_anaphora and not scope_to_pair and state.session_memory:
            cmp_set = state.session_memory.get("comparison_set") or []
            if len(cmp_set) >= 2:
                try:
                    from backend.app.kb.product_catalog import get_product_catalog
                    _cat = get_product_catalog()
                    by_id = getattr(_cat, "_by_id", {})
                    # Build id|name tokens from comparison_set names for state.last_products compatibility
                    cmp_tokens = []
                    for nm in cmp_set[:2]:
                        matched = next(
                            (f"{bid}|{nm}" for bid, ent in by_id.items()
                             if (ent.get("baseProductName") or "").strip().lower() == nm.strip().lower()),
                            nm
                        )
                        cmp_tokens.append(matched)
                    if cmp_tokens:
                        state.last_products = cmp_tokens
                        scope_to_pair = True
                        logger.info("Plural anaphora resolved from comparison_set: %s", cmp_set[:2])
                except Exception:
                    pass
        if scope_to_pair and len(state.last_products or []) < 2 and state.session_memory:
            ph = state.session_memory.get("product_history") or []
            if len(ph) >= 2:
                state.last_products = (state.last_products or []) + list(ph)[-2:]
        if has_anaphora and state.last_products:
            try:
                from backend.app.kb.product_catalog import get_product_catalog
                catalog = get_product_catalog()
                n = 1 if singular_anaphora else (2 if scope_to_pair and len(state.last_products) >= 2 else 6)
                products_str = ""
                if singular_anaphora:
                    # product_history[-1] is the display name the user actually discussed;
                    # current_product can be wrong when category resolution returns many SKUs.
                    _ph = ((state.session_memory or {}).get("product_history") or [])
                    _cur = (_ph[-1] if _ph else "").strip()
                    if not _cur:
                        _cur = ((state.session_memory or {}).get("current_product") or "").strip()
                    if _cur:
                        products_str = _cur
                if not products_str:
                    if n <= 2:
                        display_names = _recent_products_display_names(
                            state.last_products, catalog, n=n
                        )
                    else:
                        display_names = _last_products_to_display_names(
                            state.last_products[-n:], catalog
                        )
                    if display_names:
                        products_str = ", ".join(display_names)
                    else:
                        from backend.app.memory import recent_product_tokens

                        tokens = recent_product_tokens(state.last_products, n)
                        products_str = ", ".join(str(p) for p in tokens)
                if products_str:
                    effective_query = f"For {products_str}: {query_normalized}"
                    if scope_to_pair and n == 2:
                        logger.info("Scoped follow-up to pair (difference/compare them): %s", effective_query[:120])
                    else:
                        logger.info("Rephrased follow-up with product scope: %s", effective_query[:120])
            except Exception:
                pass

        # "How is it different from I30" often omits the first product; if we have a recent product in session,
        # scope the compare to (last_product vs mentioned_product) even without explicit anaphora words.
        # This prevents the router from treating it as "I30 vs I30" (single-entity compare).
        try:
            if state.last_products and any(p in q_lower for p in ("different from", "different than", "differs from")):
                from backend.app.kb.product_catalog import get_product_catalog
                catalog = get_product_catalog()
                resolved_now = catalog.resolve_products(query_normalized, state) or []
                if len(resolved_now) == 1:
                    # last_products stores baseproduct_id|name strings; use display name helper for clean prompt
                    last_disp = _recent_products_display_names(state.last_products, catalog, n=1)
                    from backend.app.memory import recent_product_tokens

                    _tok = recent_product_tokens(state.last_products, 1)
                    last_name = (last_disp[0] if last_disp else str(_tok[0] if _tok else "")).strip()
                    # ResolvedProduct has product_name field (canonical base product name)
                    now_name = str(getattr(resolved_now[0], "product_name", None) or "").strip()
                    if last_name and now_name and now_name.lower() not in last_name.lower():
                        effective_query = f"How is {last_name} different from {now_name}? {query_normalized}".strip()
                        logger.info("Expanded single-entity 'different from' follow-up: %s", effective_query[:140])
        except Exception:
            pass
        # "Give me in tabular format" / "in a table" etc.: treat as request to show last comparison as table
        table_format_phrases = ("tabular", "table format", "in a table", "as a table", "in tabular format", "give me in tabular", "as tabular")
        if not has_explicit and state.last_products and any(p in q_lower for p in table_format_phrases):
            try:
                from backend.app.kb.product_catalog import get_product_catalog
                catalog = get_product_catalog()
                display_names = _recent_products_display_names(state.last_products, catalog, n=2)
                if not display_names:
                    display_names = _last_products_to_display_names(
                        state.last_products[-3:], catalog
                    )
                products_str = " and ".join(display_names) if display_names else " and ".join(
                    str(p) for p in (state.last_products or [])[-3:]
                )
                effective_query = f"Compare {products_str} in a markdown table only"
            except Exception:
                pass
        elif not has_explicit and state.last_products and state.last_intent and len(query_normalized.split()) <= 10:
            # Do not use bare "and " here: it matches "product A and product B" and wrongly prefixes last_intent + one product.
            if any(w in q_lower for w in ("it", "its", "that", "this", "about", "and the", "and its", "and their", "for ")):
                try:
                    from backend.app.kb.product_catalog import get_product_catalog
                    catalog = get_product_catalog()
                    # "What about D20?" / "for Ever Wash?" = same topic for a *new* SKU — do not prefix the previous product.
                    skip_intent_glue = False
                    _skip_new_prods: list = []
                    # Always resolve products from the current query to detect a product switch —
                    # previously gated on specific phrase patterns which missed "tell me about X".
                    _sw_prods = catalog.resolve_products(query_normalized, state) or []
                    if _sw_prods:

                        def _pid_of(p: Any) -> str:
                            return str(
                                getattr(p, "baseproduct_id", None)
                                or (p.get("baseproduct_id") if isinstance(p, dict) else "")
                                or ""
                            ).strip()

                        _sw_ids = {x for x in (_pid_of(p) for p in _sw_prods) if x}
                        from backend.app.memory import recent_product_tokens

                        _recent_tok = recent_product_tokens(state.last_products, 1)
                        lp0 = _recent_tok[0] if _recent_tok else state.last_products[0]
                        if isinstance(lp0, str):
                            last_pid = lp0.split("|", 1)[0].strip()
                        else:
                            last_pid = str(getattr(lp0, "baseproduct_id", None) or "").strip()
                        if _sw_ids and last_pid and last_pid not in _sw_ids:
                            skip_intent_glue = True
                            _skip_new_prods = list(_sw_prods)
                    # For short ambiguous follow-ups (<4 words) that switch products, inherit the
                    # specific topic from last_question (e.g. "for ever wash?" → topic of last Q).
                    # For substantial queries like "tell me about wallnroof 10", use as-is.
                    if skip_intent_glue and _skip_new_prods and len(query_normalized.split()) < 4:
                        import re as _re
                        _last_q = (state.session_memory or {}).get("last_question") or ""
                        _new_pname = str(getattr(_skip_new_prods[0], "product_name", None) or "").strip()
                        if _last_q and _new_pname:
                            # Strip pronouns/anaphora from last question to isolate the topic
                            _topic = _re.sub(
                                r"\b(its?|their|the\s+(?:product|same|paint|one)|this|that)\b",
                                "",
                                _last_q,
                                flags=_re.I,
                            ).strip()
                            _topic = _re.sub(r"\s+", " ", _topic).strip(" ?.,:")
                            if len(_topic) >= 5:
                                effective_query = f"{_topic} of {_new_pname}"
                                logger.info(
                                    "Product-switch: inherited topic '%s' for %s → %s",
                                    _topic[:60], _new_pname, effective_query[:120],
                                )
                                skip_intent_glue = False  # already built effective_query; skip old-glue path
                    if not skip_intent_glue and effective_query == query_normalized:
                        display_names = _recent_products_display_names(
                            state.last_products, catalog, n=1
                        )
                        from backend.app.memory import recent_product_tokens

                        _rt = recent_product_tokens(state.last_products, 1)
                        first_product_str = (
                            display_names[0]
                            if display_names
                            else str(_rt[0] if _rt else (state.last_products[0] if state.last_products else ""))
                        )
                        effective_query = (
                            f"{state.last_intent or 'information'} for {first_product_str}: {query_normalized}"
                        )
                except Exception:
                    pass

        # Pitch follow-up ("pitch it") — bind to the most recent product only (not an earlier compare pair).
        if singular_anaphora and state.last_products:
            try:
                from backend.app.router import detect_intents_rule

                if "PITCH" in detect_intents_rule(query_normalized):
                    from backend.app.kb.product_catalog import get_product_catalog

                    catalog = get_product_catalog()
                    display_names = _recent_products_display_names(
                        state.last_products, catalog, n=1
                    )
                    if display_names:
                        effective_query = f"Pitch {display_names[0]}: {query_normalized}"
                        logger.info("Pitch follow-up scoped to last product: %s", effective_query[:120])
            except Exception:
                pass

        # After a One Pure Elegance variant comparison, short follow-ups like "what about matte and shine"
        # must name Matt/Shine SKUs — otherwise resolution drifts to unrelated "Shine" products (e.g. Color Smart).
        if (
            state.last_intent == "INTERNAL_COMPARISON"
            and state.last_products
            and len((query_normalized or "").split()) <= 16
        ):
            lp_joined = " ".join(str(p) for p in state.last_products).lower()
            if "pure elegance" in lp_joined or "one pure elegance" in lp_joined:
                if any(w in q_lower for w in ("matte", " matt", "matt ", "shine")) and "color smart" not in q_lower:
                    effective_query = (
                        "Compare Acme Paints One Pure Elegance Matt, One Pure Elegance Shine, "
                        "One Pure Elegance, and One Pure Elegance Soft (same sub-brand range): "
                        + (query_normalized or "").strip()
                    )
                    logger.info("Pure Elegance variant follow-up expanded: %s", effective_query[:160])

        # Corrections like "I meant the One product range" after a competitors answer: keep prior task + new scope
        # so intent and product resolution see both (generalized cues, not product-specific).
        try:
            if session_id and self.session_store and _query_looks_like_scope_correction(q_lower):
                prev_clar = self.session_store.get_last_user_question(session_id)
                if (
                    prev_clar
                    and len(prev_clar.split()) >= 3
                    and len(query_normalized.split()) <= 18
                ):
                    effective_query = (
                        f"{prev_clar.strip()} — User scope clarification: {query_normalized.strip()}"
                    )
                    logger.info(
                        "Merged prior question with scope clarification: %s",
                        effective_query[:180],
                    )
        except Exception as e:
            logger.debug("Scope clarification merge skipped: %s", e)

        # After a paint-quantity question, follow-ups like "what if I want One Pure Elegance" need the prior area/context
        paint_qty_merge_applied = False
        try:
            from backend.app.kb.product_catalog import get_product_catalog, is_paint_quantity_or_area_query

            if session_id and self.session_store:
                prev_uq = self.session_store.get_last_user_question(session_id)
                prev_lo = (prev_uq or "").lower()
                cat = get_product_catalog()
                curr_explicit = cat.resolve_products(query_normalized, state)
                _paint_switch = (
                    "what if",
                    "instead",
                    "how about",
                    "what about",
                    "switch to",
                    "rather have",
                    "i want ",
                    "i'd like ",
                    "use ",
                    "going with",
                    "if i choose",
                    "if i pick",
                    "if i use",
                )
                if (
                    prev_uq
                    and is_paint_quantity_or_area_query(prev_lo)
                    and curr_explicit
                    and any(c in q_lower for c in _paint_switch)
                ):
                    effective_query = (
                        f"{prev_uq.strip()} "
                        f"(Same paint-quantity scenario; user now specifies this product: {query_normalized.strip()})"
                    )
                    paint_qty_merge_applied = True
                    logger.info("Paint follow-up merged effective_query: %s", effective_query[:200])
                # Dilution / mixing / PIS follow-up: "what about d20" after "dilution of i10" — carry the same question for the new SKU.
                elif (
                    prev_uq
                    and not paint_qty_merge_applied
                    and curr_explicit
                    and any(c in q_lower for c in _paint_switch)
                    and any(
                        x in prev_lo
                        for x in (
                            "dilution",
                            "dilute",
                            "thinning",
                            "mixing ratio",
                            "how to mix",
                            "mix with",
                            "spread",
                            "coverage",
                            "how to apply",
                            "surface preparation",
                        )
                    )
                ):
                    effective_query = (
                        f"{prev_uq.strip()} "
                        f"(Same PIS/technical question; user now specifies this product: {query_normalized.strip()})"
                    )
                    logger.info("PIS/dilution follow-up merged effective_query: %s", effective_query[:200])
        except Exception as e:
            logger.debug("Paint quantity follow-up merge skipped: %s", e)

        # Bare-topic follow-up injection: no product was injected by any earlier block, but session
        # has a recent product. Scope effective_query to that product so RAG is focused rather than
        # returning catalog-wide data. Handles patterns like "list the bases" / "what is the coverage?"
        # / "give shade exact count" after asking about a specific SKU — these have no pronouns
        # ("it"/"its") so the existing anaphora path misses them.
        # Pass state=None to resolve_products so we check only the query TEXT (not the session fallback).
        _btf_skip_phrases = (
            "what products", "which products", "list of products", "how many products",
            "products do we", "products do you", "all products", "entire range",
            "product range", "product list", "list all", "show all",
        )
        if (
            effective_query == query_normalized
            and state.last_products
            and len(q_lower.split()) <= 16
            and not any(p in q_lower for p in _btf_skip_phrases)
        ):
            try:
                from backend.app.kb.product_catalog import get_product_catalog as _gpc_btf
                _cat_btf = _gpc_btf()
                _btf_resolved = _cat_btf.resolve_products(query_normalized, None) or []
                if not _btf_resolved:
                    # Only inject when the query has a recognizable product-topic intent
                    # (SHADES_BASES, PRICING, PRODUCT_INFO, etc.) — skip bare general queries.
                    from backend.app.router import detect_intents_rule as _dir_btf
                    _btf_intents = _dir_btf(query_normalized)
                    if _btf_intents and _btf_intents != ["GENERAL"]:
                        _btf_names = _recent_products_display_names(state.last_products, _cat_btf, n=1)
                        if _btf_names:
                            effective_query = f"For {_btf_names[0]}: {query_normalized}"
                            logger.info(
                                "Bare-topic follow-up scoped to last product: %s", effective_query[:120]
                            )
            except Exception as _e_btf:
                logger.debug("Bare-topic follow-up scoping skipped: %s", _e_btf)

        # Optional: LLM-based intent refinement for comparison nuance (uses conversation history)
        # Run product resolution and intent refinement in parallel to save latency.
        t_retrieval_start = time.perf_counter()
        intent_override = None
        pre_resolved_products = None
        try:
            from backend.app.kb.product_catalog import get_product_catalog
            from backend.app.router import detect_intents_rule
            from backend.app.intent_refinement import refine_comparison_intent_with_llm, COMPARISON_INTENTS, is_explicit_competitor_list_query

            def _resolve_products():
                catalog = get_product_catalog()
                return catalog.resolve_all_relevant_products(effective_query, state)

            def _compute_intent_override():
                # Prefer CURRENT query intent over context: "who are their competition" -> COMPETITOR even after a comparison turn.
                raw_intents = detect_intents_rule(query_normalized)
                if is_explicit_competitor_list_query(query_normalized) and "COMPETITOR_COMPARISON" in raw_intents:
                    other = [i for i in raw_intents if i not in COMPARISON_INTENTS]
                    return ["COMPETITOR_COMPARISON"] + other
                keyword_intents = detect_intents_rule(effective_query)
                use_llm_refinement = getattr(app_settings, "USE_LLM_INTENT_REFINEMENT", True)
                conversation_history_text = (recent_summary or "").strip() or None
                refined = refine_comparison_intent_with_llm(
                    effective_query,
                    keyword_intents,
                    conversation_history_text=conversation_history_text,
                    enabled=use_llm_refinement,
                )
                if refined:
                    other = [i for i in keyword_intents if i not in COMPARISON_INTENTS]
                    return [refined] + other
                return None

            try:
                ex = get_parallel_executor()
                fut_r = ex.submit(_resolve_products)
                fut_i = ex.submit(_compute_intent_override)
                try:
                    pre_resolved_products = fut_r.result()
                except Exception as e:
                    logger.warning("Product resolution failed, route will retry: %s", e)
                try:
                    intent_override = fut_i.result()
                except Exception as e:
                    logger.debug("Intent refinement skipped: %s", e)
            except Exception as e:
                logger.debug("Parallel resolve/intent executor failed, sequential: %s", e)
                try:
                    pre_resolved_products = _resolve_products()
                except Exception as e2:
                    logger.warning("Product resolution failed, route will retry: %s", e2)
                try:
                    intent_override = _compute_intent_override()
                except Exception as e2:
                    logger.debug("Intent refinement skipped: %s", e2)
        except Exception as e:
            logger.debug("Parallel resolve/intent skipped: %s", e)

        state, resolved = route(
            effective_query,
            state,
            intent_override=intent_override,
            pre_resolved_products=pre_resolved_products,
            original_user_query=query_normalized,
        )
        if paint_qty_merge_applied:
            resolved["paint_quantity_product_switch_followup"] = True
        composed = compose(resolved, state)
        retrieval_time_ms = int((time.perf_counter() - t_retrieval_start) * 1000)

        rag_chunks = getattr(state, "rag_chunks", []) or resolved.get("rag_chunks", [])
        logger.info(
            "Router+composer: intents=%s, rag_chunks=%d, sections=%d, composed_response_len=%d",
            getattr(state, "detected_intents", []) or resolved.get("intents", []),
            len(rag_chunks),
            len(composed.get("sections", [])),
            len(composed.get("response", "") or ""),
        )

        # Vague "which product is better?" — use clarification response as-is; skip retrieval and LLM
        intents_for_flow = getattr(state, "detected_intents", []) or resolved.get("intents", [])

        if getattr(app_settings, "RESPONSE_CACHE_ENABLED", True):
            try:
                from backend.app.response_cache import build_router_response_cache_key

                _response_cache_key = build_router_response_cache_key(
                    persona,
                    effective_query,
                    list(intents_for_flow),
                    _resolved_baseproduct_ids(resolved),
                    resolved,
                )
            except Exception as e:
                logger.debug("response cache key skipped: %s", e)

        skip_llm_intents = frozenset({"VAGUE_RECOMMENDATION", "GENERAL_CLARIFICATION", "IDENTITY", "OUT_OF_SCOPE"})
        if any(i in skip_llm_intents for i in intents_for_flow) or (
            resolved.get("product_not_found")
            and not resolved.get("reverse_feature_lookup")
        ):
            llm_result = {
                "response": (composed.get("response") or "").strip(),
                "citations": composed.get("citations") or [],
                "confidence": 0.9,
            }
        else:
            llm_result = None

        if (
            llm_result is None
            and _response_cache_key
            and getattr(app_settings, "RESPONSE_CACHE_ENABLED", True)
        ):
            try:
                from backend.app.response_cache import get_response_cache

                _hit = get_response_cache().get(_response_cache_key)
                if _hit:
                    llm_result = _hit
                    logger.info("RESPONSE_CACHE_HIT intents=%s", intents_for_flow)
            except Exception as e:
                logger.debug("response cache get failed: %s", e)

        if llm_result is None and resolved.get("reverse_feature_lookup") and (
            composed.get("response") or ""
        ).strip():
            llm_result = {
                "response": (composed.get("response") or "").strip(),
                "citations": composed.get("citations") or [],
                "confidence": 0.9,
                "citations_answer_scoped": False,
            }
            logger.info("REVERSE_FEATURE_LOOKUP_SHORTCIRCUIT len=%d", len(llm_result.get("response") or ""))

        if llm_result is None and (composed.get("response") or "").strip():
            resp_pre = (composed.get("response") or "").strip()
            if resp_pre.startswith("The correct option is") or resp_pre.startswith("**True") or resp_pre.startswith("**False") or resp_pre.startswith("The answer is") or (resp_pre.startswith("**") and "dilution ratio" in resp_pre.lower()):
                llm_result = {
                    "response": resp_pre,
                    "citations": composed.get("citations") or [],
                    "confidence": 0.9,
                    "citations_answer_scoped": False,
                }
                logger.info("MCQ_DETERMINISTIC_SHORTCIRCUIT len=%d", len(resp_pre))
            elif resp_pre.startswith("The minimum quantity required for warranty registration"):
                llm_result = {
                    "response": resp_pre,
                    "citations": composed.get("citations") or [],
                    "confidence": 0.92,
                    "citations_answer_scoped": False,
                }
                logger.info("WARRANTY_MOQ_DETERMINISTIC_SHORTCIRCUIT len=%d", len(resp_pre))
            elif (
                resolved.get("category_product_clarification")
                and resp_pre
                and not (composed.get("sections") or [])
            ):
                llm_result = {
                    "response": resp_pre,
                    "citations": composed.get("citations") or [],
                    "confidence": 0.9,
                    "citations_answer_scoped": False,
                }
                logger.info("CATEGORY_PRODUCT_CLARIFICATION_SHORTCIRCUIT len=%d", len(resp_pre))

        if llm_result is None and _composer_can_shortcircuit_llm(
            list(intents_for_flow), composed, resolved, user_query=query or ""
        ):
            llm_result = {
                "response": (composed.get("response") or "").strip(),
                "citations": composed.get("citations") or [],
                "confidence": 0.88,
                "citations_answer_scoped": False,
            }
            logger.info(
                "COMPOSER_SHORTCIRCUIT_LLM intent=%s len=%d",
                intents_for_flow[0] if intents_for_flow else "",
                len(llm_result.get("response") or ""),
            )

        # When we have no information (no RAG chunks, no JSON sections), try Brave web search (one API call,
        # allowlisted domains from WEB_SEARCH_DOMAINS) before returning the "no answer" fallback.
        # To revert / disable: set BRAVE_SEARCH_API_KEY="" in .env so web fallback is skipped.
        no_context = not composed.get("sections") and not rag_chunks
        response_text_pre = (composed.get("response") or "").strip()
        is_no_answer_fallback = response_text_pre.startswith("Oops") or "don't have information about that" in response_text_pre
        if llm_result is None and no_context and is_no_answer_fallback:
            web_result, web_search_ms = _try_web_search_fallback(query)
            retrieval_time_ms += web_search_ms
            if web_result and (web_result.get("response") or "").strip():
                response_text = (web_result.get("response") or "").strip()
                composed = {
                    **composed,
                    "response": response_text,
                    "citations": web_result.get("citations") or composed.get("citations", []),
                }
                llm_result = web_result
                logger.info("Used web search fallback; response length=%d", len(response_text))

        # Post-retrieval LLM generation (old flow): generate answer using original query + retrieved context
        if llm_result is None:
            preloaded_conv = None
            if conversation_history_preloaded is not None:
                try:
                    history_items = conversation_history_preloaded
                    preloaded_conv = [h.to_dict() if hasattr(h, "to_dict") else {"role": getattr(h, "role", "user"), "content": getattr(h, "content", "")} for h in (history_items or [])]
                except Exception:
                    pass
            if on_llm_delta is not None and getattr(app_settings, "LLM_STREAMING_ENABLED", True):
                _ttfc_recorded = False

                def _emit_stream_delta(text: str) -> None:
                    nonlocal _ttfc_recorded
                    if not _ttfc_recorded and (text or "").strip():
                        from backend.app.kb.pipeline_timings import mark_stream_first_non_empty_chunk

                        mark_stream_first_non_empty_chunk()
                        _ttfc_recorded = True
                    on_llm_delta(text)

                llm_result = None
                for ev in _generate_with_llm_stream(
                    query, state, resolved, composed, session_id, self.session_store, preloaded_conv
                ):
                    if ev.get("type") == "delta":
                        _emit_stream_delta(ev.get("text") or "")
                    elif ev.get("type") == "complete":
                        llm_result = ev.get("result")
                if llm_result is None:
                    llm_result = _generate_with_llm(
                        query, state, resolved, composed, session_id, self.session_store, preloaded_conv
                    )
            else:
                llm_result = _generate_with_llm(
                    query, state, resolved, composed, session_id, self.session_store, preloaded_conv
                )
        if llm_result and (llm_result.get("response") or "").strip():
            llm_cites = llm_result.get("citations") or []
            comp_cites = composed.get("citations") or []
            if llm_result.get("citations_answer_scoped"):
                non_rag = [c for c in comp_cites if not _citation_looks_like_rag_document(c)]
                merged = list(dict.fromkeys([*(llm_cites or []), *non_rag]))
                citations = merged
            else:
                citations = comp_cites or llm_cites or []
            try:
                from backend.src.generation.llm_service import merge_page_citation_strings

                citations = merge_page_citation_strings(citations)
            except Exception:
                pass
            response_text = (llm_result.get("response") or "").strip()
            composed = {
                **composed,
                "response": response_text,
                "citations": citations,
            }
            llm_used = llm_result
        else:
            llm_used = None
            resp = (composed.get("response") or "").strip()
            if _looks_like_internal_composer_context(resp):
                resp = ""
            if not resp:
                if composed.get("sections"):
                    composed["response"] = _llm_service_unavailable_message()
                    logger.warning(
                        "LLM unavailable with composed sections only; returning user-safe fallback"
                    )
                else:
                    logger.warning("No LLM response and empty composed response; check RAG/JSON retrieval.")
            else:
                logger.info("Using composed response (no LLM call). Response length=%d", len(resp))

        if llm_used and isinstance(llm_used, dict):
            llm_time_ms = int(llm_used.get("llm_latency_ms") or 0)
        else:
            llm_time_ms = 0

        # Update session memory for follow-ups (intent, product, last_products for context retention)
        if session_id:
            memory = memory or ConversationMemory(session_id=session_id)
            # Apply composer-provided memory patch (small follow-up helpers).
            try:
                patch = composed.get("memory_patch") if isinstance(composed, dict) else None
                if isinstance(patch, dict):
                    for k, v in patch.items():
                        if hasattr(memory, k):
                            setattr(memory, k, v)
            except Exception:
                pass
            # Remember competitor range terms for follow-ups (e.g. "weathercoat" -> "acme equivalent products...").
            ql = (query or "").lower()
            if _WEATHERCOAT in ql or _WEATHER_COAT in ql:
                memory.pending_competitor_terms = [_WEATHERCOAT]
            product_name = None
            if state.resolved_products:
                resolved_list = list(state.resolved_products)
                _eq_mem = (effective_query or query or "").lower()
                _is_intentional_multi = (
                    len(resolved_list) >= 2
                    and (
                        "INTERNAL_COMPARISON" in (state.detected_intents or [])
                        or "COMPETITOR_COMPARISON" in (state.detected_intents or [])
                        or "WARRANTY_COMPARISON" in (state.detected_intents or [])
                        or any(
                            w in _eq_mem
                            for w in ("compare", " vs ", " versus", "difference between", "different from")
                        )
                    )
                )
                if not _is_intentional_multi and len(resolved_list) > 1:
                    try:
                        from backend.app.kb.product_catalog import get_product_catalog as _gpc_focus

                        _focus = focus_resolved_product_for_query(
                            effective_query or query or "",
                            resolved_list,
                            _gpc_focus(),
                        )
                    except Exception:
                        _focus = resolved_list[0]
                    if _focus is not None:
                        resolved_list = [_focus]
                product_name = getattr(resolved_list[0], "product_name", None)
                _token_cap = 2 if _is_intentional_multi else 1
                new_tokens = [
                    f"{getattr(p, 'baseproduct_id', '')}|{getattr(p, 'product_name', '') or ''}"
                    for p in resolved_list[:_token_cap]
                    if getattr(p, "baseproduct_id", None)
                ]
                if not new_tokens:
                    new_tokens = [
                        str(p.baseproduct_id or p.product_name) for p in resolved_list[:8]
                    ]
                if len(resolved_list) == 1:
                    from backend.app.memory import _product_token_key

                    merged: List[str] = []
                    seen_keys: set[str] = set()
                    for t in (memory.last_products or []) + new_tokens:
                        k = _product_token_key(str(t))
                        if k in seen_keys:
                            continue
                        seen_keys.add(k)
                        merged.append(str(t))
                    memory.last_products = merged[-8:]
                else:
                    from backend.app.memory import _product_token_key as _ptk
                    _merged_m: List[str] = []
                    _seen_m: set[str] = set()
                    for _t in (memory.last_products or []) + new_tokens:
                        _k = _ptk(str(_t))
                        if _k in _seen_m:
                            continue
                        _seen_m.add(_k)
                        _merged_m.append(str(_t))
                    memory.last_products = _merged_m[-8:]
                if len(resolved_list) >= 2:
                    cmp_names = [
                        str(getattr(p, "product_name", "") or "").strip()
                        for p in resolved_list[:2]
                        if getattr(p, "product_name", None)
                    ]
                    if len(cmp_names) >= 2:
                        memory.set_comparison_set(cmp_names)
            elif state.last_products:
                first = state.last_products[0]
                if isinstance(first, str) and "|" in first:
                    product_name = first.split("|", 1)[1].strip() or first.split("|", 1)[0]
                else:
                    product_name = first if isinstance(first, str) else None
                # Resolve IDs to id|name via catalog so next turn has both
                try:
                    from backend.app.kb.product_catalog import get_product_catalog
                    catalog = get_product_catalog()
                    by_id = getattr(catalog, "_by_id", {})
                    id_name_pairs = []
                    for p in (state.last_products or [])[:8]:
                        s = str(p).strip()
                        if "|" in s:
                            id_name_pairs.append(s)
                            continue
                        entry = by_id.get(s)
                        if entry:
                            name = entry.get("baseProductName") or entry.get("product_name") or ""
                            id_name_pairs.append(f"{s}|{name}")
                        else:
                            for bid, ent in by_id.items():
                                nm = (ent.get("baseProductName") or ent.get("product_name") or "").strip().upper()
                                if nm and (s.upper() == nm or s.upper() in nm or nm in s.upper()):
                                    id_name_pairs.append(f"{bid}|{nm}")
                                    break
                            else:
                                id_name_pairs.append(s)
                    memory.last_products = id_name_pairs[:8]
                except Exception:
                    memory.last_products = [str(p) for p in (state.last_products or [])][:8]
            else:
                memory.last_products = []
            memory.update_product_context(
                product=product_name,
                intent=state.last_intent,
                query_type=state.last_query_type,
            )
            try:
                from backend.app.memory import detect_answer_style_preference

                style_set = detect_answer_style_preference(query or "")
                if style_set:
                    memory.answer_style_preference = style_set
            except Exception:
                pass
            # If router used pending competitor terms to answer an "equivalent" follow-up, clear them.
            try:
                if resolved.get("used_pending_competitor_terms"):
                    memory.pending_competitor_terms = None
            except Exception:
                pass
            # Persist last question + answer snippet so follow-up turns can reference what was just said.
            try:
                memory.last_question = (effective_query or query or "").strip()[:300]
                resp_text = (composed.get("response") or "").strip()
                memory.last_answer_snippet = resp_text[:320] if resp_text else None
            except Exception:
                pass
            self.session_store.update_session_memory(session_id, memory)

        sources = []
        for c in getattr(state, "rag_chunks", [])[:20]:
            sources.append({
                "chunk_id": getattr(c, "chunk_id", ""),
                "product_name": getattr(c, "product_name", ""),
                "doc_type": getattr(c, "document_type", ""),
                "page": getattr(c, "page_start", 0),
                "score": getattr(c, "score", 0),
                "text_snippet": (getattr(c, "text", "") or "")[:200],
            })

        final_confidence = 0.75
        cost_usd = 0.0
        tokens = {}
        llm_model = ""
        if llm_used:
            final_confidence = float(llm_used.get("confidence", 0.75))
            cost_usd = float(llm_used.get("cost_usd", 0) or 0)
            tokens = llm_used.get("tokens", {}) or {}
            llm_model = (llm_used.get("llm_model") or "").strip()

        analytics = {
            "query_type": state.last_query_type or "general",
            "query_intent": state.last_intent or "general",
            "detected_product": state.last_products[0] if state.last_products else None,
            "detected_product_family": None,
            "classification_method": "rule",
            "classification_confidence": 0.8,
            "retrieval_strategy": "router",
            "retrieval_confidence": 0.75,
            "chunks_retrieved": len(getattr(state, "rag_chunks", [])),
            "llm_model": llm_model,
            "llm_confidence": final_confidence,
            "final_confidence": final_confidence,
            "tokens": tokens,
            "cost_usd": cost_usd,
            "embedding_tokens": tokens.get("prompt", 0) or 0,
            "embedding_cost_usd": 0,
            "retry_count": 0,
        }

        # Expose new flow outputs in metadata for clients (sections, incomplete, intents, resolved products)
        # product_ids / resolved_products in metadata = products appearing in *this* answer only (images/UI),
        # not the full session resolution list (state.resolved_products stays rich for routing/memory).
        # Single final pass for chat UI (GFM / ReactMarkdown): composer-only, LLM, and web paths all converge here.
        _resp_out = (composed.get("response") or "").strip()
        if _looks_like_internal_composer_context(_resp_out):
            _resp_out = (
                _llm_service_unavailable_message()
                if composed.get("sections")
                else "I wasn't able to prepare an answer for that question. Please try again or rephrase your question."
            )
        if _resp_out:
            try:
                from backend.src.generation.llm_service import LLMService

                _resp_out = LLMService._normalize_markdown_format(_resp_out)
            except Exception as e:
                logger.warning("Markdown normalization failed before response return: %s", e)
            try:
                _resp_out = _strip_invented_acme_skus_for_competitor_range(query, _resp_out, state, resolved)
            except Exception:
                pass
            composed["response"] = _resp_out
        _answer_for_display = (composed.get("response") or "").strip()
        # UI images: prefer products explicitly mentioned in the *user query*.
        # Otherwise, surface-prep/primer mentions inside PIS snippets can cause "extra" images on the first turn.
        resolved_products_pool = state.resolved_products or []
        q_ids, q_names = _display_product_ids_and_names_for_answer(query or "", resolved_products_pool)
        a_ids, a_names = _display_product_ids_and_names_for_answer(_answer_for_display, resolved_products_pool)
        resolved_product_ids, resolved_product_names = (q_ids, q_names) if q_ids else (a_ids, a_names)

        metadata = {
            "query_type": state.last_query_type,
            "confidence": final_confidence,
            "cost_usd": cost_usd,
            "intents": getattr(state, "detected_intents", []) or resolved.get("intents", []),
            "resolved_products": resolved_product_names,
            "product_ids": resolved_product_ids,
        }
        # Attach product image URLs when configured.
        try:
            from backend.src.config.settings import settings as _settings_for_images

            base_url = (getattr(_settings_for_images, "PRODUCT_IMAGE_BASE_URL", "") or "").rstrip("/")
            if resolved_product_ids:
                images = []
                for pid in resolved_product_ids:
                    # Check explicit mapping first
                    img_url = PRODUCT_IMAGE_MAPPING.get(pid)
                    if img_url:
                        # If mapping exists but it's just a filename (not a full URL), prepend base_url
                        if not str(img_url).startswith("http") and base_url:
                            img_url = f"{base_url}/{str(img_url).lstrip('/')}"
                    elif base_url:
                        # Fallback to base URL logic (appending .png as per common pattern)
                        # Strip FAB prefix if present for fallback filename construction
                        clean_pid = pid[3:] if pid.startswith("FAB") else pid
                        img_url = f"{base_url}/{clean_pid}.png" if not clean_pid.endswith(".png") else f"{base_url}/{clean_pid}"
                    
                    if img_url and (img_url.startswith("http") or base_url):
                        images.append({
                            "product_id": pid,
                            "image_url": img_url,
                        })
                
                if images:
                    metadata["product_images"] = images
        except Exception as e:
            logger.error("Error attaching product images: %s", type(e).__name__)
            # Image metadata is optional; failure should not break responses.
        if composed.get("sections"):
            metadata["sections"] = composed["sections"]
        if composed.get("incomplete"):
            metadata["incomplete"] = composed["incomplete"]

        if (
            _response_cache_key
            and getattr(app_settings, "RESPONSE_CACHE_ENABLED", True)
            and (composed.get("response") or "").strip()
            and not (composed.get("response") or "").strip().lower().startswith("oops")
        ):
            try:
                from backend.app.response_cache import get_response_cache

                get_response_cache().set(
                    _response_cache_key,
                    {
                        "response": (composed.get("response") or "").strip(),
                        "citations": composed.get("citations") or [],
                        "confidence": float(final_confidence),
                        "citations_answer_scoped": bool(
                            llm_used and llm_used.get("citations_answer_scoped")
                        ),
                    },
                )
            except Exception as e:
                logger.debug("response cache set failed: %s", type(e).__name__)

        message_id = None
        if session_id:
            qa_pair = self.session_store.add_qa_pair(
                session_id=session_id,
                user_id=user_id,
                persona=persona,
                question_content=query,
                response_content=composed["response"],
                sources=sources,
                analytics=analytics,
                metadata=metadata,
            )
            message_id = qa_pair.id

        return {
            "response": composed["response"],
            "confidence": final_confidence,
            "citations": composed.get("citations", []),
            "message_id": message_id,
            "metadata": metadata,
            **_query_timing_footer(t_request_start, retrieval_time_ms, llm_time_ms),
        }

    def _process_with_legacy_agent(
        self,
        query: str,
        user_id: str,
        persona: str,
        session_id: str,
    ) -> Dict:
        """Legacy: run_agent (LangGraph)."""
        from backend.src.agent import run_agent

        t_request_start = time.perf_counter()
        from backend.app.kb.pipeline_timings import reset_pipeline_timings

        reset_pipeline_timings(t_request_start)
        # Gibberish / random input: same behavior as router_composer path
        if looks_like_gibberish(query or ""):
            return {
                "response": "I wasn't able to understand your question. Could you please repeat or rephrase what you'd like to know about Acme Paints products?",
                "confidence": 0.0,
                "citations": [],
                "message_id": None,
                "metadata": {"query_type": "unclear", "intents": []},
                **_query_timing_footer(t_request_start, 0, 0),
            }

        conversation_history = []
        if session_id:
            history_items = self.session_store.get_conversation_history_for_llm(
                session_id,
                max_turns=3
            )
            conversation_history = [item.to_dict() for item in history_items]

        conversation_memory = None
        memory = self.session_store.get_session_memory(session_id)
        if memory:
            conversation_memory = memory.to_dict()

        result = run_agent(
            query=query,
            persona=persona,
            session_id=session_id,
            conversation_history=conversation_history,
            conversation_memory=conversation_memory,
        )
        retrieval_ms = int(result.get("retrieval_latency_ms", 0) or 0) + int(
            result.get("embedding_latency_ms", 0) or 0
        )
        llm_ms = int(result.get("llm_latency_ms", 0) or 0)

        if result.get("conversation_memory"):
            updated_memory = ConversationMemory.from_dict(result["conversation_memory"])
            self.session_store.update_session_memory(
                session_id,
                updated_memory,
            )

        final_response = (result.get("final_response") or "").strip()
        if final_response:
            try:
                from backend.src.generation.llm_service import LLMService

                final_response = LLMService._normalize_markdown_format(final_response)
            except Exception as e:
                logger.warning("Markdown normalization failed (legacy agent): %s", e)
            result = {**result, "final_response": final_response}

        sources = []
        for chunk in result.get("retrieved_chunks", []):
            sources.append({
                "chunk_id": chunk.get("chunk_id"),
                "product_name": chunk.get("product_name"),
                "doc_type": chunk.get("document_type"),
                "page": chunk.get("page_number"),
                "score": chunk.get("score"),
                "text_snippet": chunk.get("text", "")[:200] if chunk.get("text") else None,
            })

        analytics = {
            "query_type": result.get("query_type"),
            "query_intent": result.get("query_intent"),
            "detected_product": result.get("detected_product"),
            "detected_product_family": result.get("detected_product_family"),
            "classification_method": result.get("classification_method"),
            "classification_confidence": result.get("classification_confidence"),
            "retrieval_strategy": result.get("retrieval_strategy"),
            "retrieval_confidence": result.get("retrieval_confidence"),
            "chunks_retrieved": len(result.get("retrieved_chunks", [])),
            "llm_model": result.get("llm_model"),
            "llm_confidence": result.get("llm_confidence"),
            "final_confidence": result.get("final_confidence"),
            "tokens": result.get("tokens", {}),
            "cost_usd": result.get("cost_usd", 0),
            "embedding_tokens": result.get("embedding_tokens", 0),
            "embedding_cost_usd": result.get("embedding_cost_usd", 0),
            "retry_count": result.get("retry_count", 0),
        }

        message_id = None
        if session_id:
            qa_pair = self.session_store.add_qa_pair(
                session_id=session_id,
                user_id=user_id,
                persona=persona,
                question_content=query,
                response_content=result["final_response"],
                sources=sources,
                analytics=analytics,
            )
            message_id = qa_pair.id

        return {
            "response": result["final_response"],
            "confidence": float(result.get("final_confidence", 0.0)),
            "citations": result.get("citations", []),
            "message_id": message_id,
            "metadata": {
                "query_type": result.get("query_type"),
                "confidence": float(result.get("final_confidence", 0.0)),
                "cost_usd": float(result.get("cost_usd", 0.0)),
            },
            **_query_timing_footer(t_request_start, retrieval_ms, llm_ms),
        }


_agent_service_instance = None
_agent_service_lock = threading.Lock()


def get_agent_service() -> AgentService:
    global _agent_service_instance
    if _agent_service_instance is None:
        with _agent_service_lock:
            if _agent_service_instance is None:
                _agent_service_instance = AgentService()
    return _agent_service_instance