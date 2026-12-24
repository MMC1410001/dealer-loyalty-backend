"""
Reusable query-intent signals (usage instructions, loyalty programs).

Keeps router/agent logic generalized — no per-SKU hardcoding.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

# Usage / application / directions (PIS-primary)
_USAGE_INSTRUCTION_PATTERNS = (
    re.compile(r"\bdirections?\s+(?:for|of|to)\s+use\b", re.I),
    re.compile(r"\bdirections?\s+for\s+application\b", re.I),
    re.compile(r"\b(?:how|steps?)\s+to\s+(?:use|apply|paint)\b", re.I),
    re.compile(r"\b(?:usage|application)\s+instructions?\b", re.I),
    re.compile(r"\binstructions?\s+for\s+(?:use|application)\b", re.I),
    re.compile(r"\bpainting\s+steps?\b", re.I),
    re.compile(r"\bpre[\s-]?painting\s+steps?\b", re.I),
    re.compile(r"\bprocess\s+to\s+apply\b", re.I),
    re.compile(r"\bsurface\s+preparation\b", re.I),
    re.compile(r"\bapplication\s+method\b", re.I),
)

_USAGE_INSTRUCTION_SUBSTRINGS = (
    "how to use",
    "how to apply",
    "directions for use",
    "directions of use",
    "direction to use",
    "give directions",
    "usage of",
    "method of application",
    "application process",
    "apply on",
)

# Loyalty / scheme program (RAG collateral — may be indexed as pis/reward filenames)
_LOYALTY_PROGRAM_PATTERNS = (
    re.compile(r"\bcolou?r\s+stars?\b", re.I),
    re.compile(r"\bloyalty\s+(?:program|programme|scheme|member|members)\b", re.I),
    re.compile(r"\b(?:fast\s+track|qualification\s+window|loyalty\s+member|new\s+qualifier)\b", re.I),
    re.compile(r"\b(?:acme\s+)?(?:blue|bronze|silver|gold|platinum|diamond)\s+tier\b", re.I),
    re.compile(r"\b(?:fy\s*)?2[67]\b.*\b(?:loyalty|stars?|fast\s+track)\b", re.I),
    re.compile(r"\bheroes\s+(?:reward|loyalty)\b", re.I),
)

_LOYALTY_PROGRAM_SUBSTRINGS = (
    "loyalty program",
    "loyalty programme",
    "reward program",
    "reward programme",
    "scheme reward",
    "contractor reward",
    "colour stars",
    "color stars",
    "fast track colour",
    "fast track color",
    "loyalty member",
    "new qualifier",
    "consistency bonus",
    "annual loyalty",
)

# Blob match for post-filtering RAG chunks (filename / chunk_id / body)
LOYALTY_COLLATERAL_BLOB_MARKERS = (
    "reward",
    "loyalty",
    "colourstar",
    "colorstar",
    "heroes",
    "scheme",
    "contractor",
    "colour_stars",
    "color_stars",
)

# Token buckets — users mix these in any order (reward points, dealer loyalty token, etc.).
_REWARD_ANCHOR_TOKENS = frozenset(
    {"reward", "rewards", "loyalty", "heroes", "scheme", "star", "stars"}
)
_REWARD_VALUE_TOKENS = frozenset(
    {"point", "points", "token", "tokens", "benefit", "benefits", "total", "base"}
)
_REWARD_ACTOR_TOKENS = frozenset({"contractor", "dealers", "dealer"})

_REWARD_FOR_PRODUCT_RE = re.compile(
    r"\b(?:reward|rewards|loyalty|contractor|dealer|heroes|benefit|benefits|points?|tokens?)\s+for\b",
    re.I,
)


def _reward_query_tokens(query: str) -> tuple[set[str], set[str], set[str]]:
    """Return (anchor, value, actor) token sets from a normalized query."""
    tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    return (
        tokens & _REWARD_ANCHOR_TOKENS,
        tokens & _REWARD_VALUE_TOKENS,
        tokens & _REWARD_ACTOR_TOKENS,
    )


def _has_product_reward_lookup_cue(query: str) -> bool:
    q = (query or "").strip().lower()
    if not q:
        return False
    if _REWARD_FOR_PRODUCT_RE.search(q):
        return True
    if re.search(r"\bfor\b", q) and re.search(
        r"\b(?:reward|rewards|loyalty|points?|tokens?|benefit|benefits|contractor|dealer|heroes)\b",
        q,
        re.I,
    ):
        return True
    if re.search(r"\bhow\s+many\s+(?:reward|loyalty|contractor|dealer)?\s*(?:points?|tokens?)?\b", q, re.I):
        return True
    return False


def query_mentions_rewards_domain(query: str) -> bool:
    """True when query vocabulary is in the rewards/loyalty/benefit domain (any word order)."""
    q = (query or "").strip()
    if not q:
        return False
    anchor, value, actor = _reward_query_tokens(q)
    if anchor:
        return True
    if value and (actor or len(value) >= 1):
        # e.g. "points for E30", "token on Salt Seal"
        if _has_product_reward_lookup_cue(q):
            return True
    if actor and value:
        return True
    if actor and re.search(r"\b(?:reward|rewards|loyalty|benefit|benefits|points?|tokens?)\b", q, re.I):
        return True
    return False


def query_asks_usage_or_application_instructions(query: str) -> bool:
    """True when the user wants how-to-apply / directions-for-use style facts (PIS-primary)."""
    if not (query or "").strip():
        return False
    q = query.strip().lower()
    if any(s in q for s in _USAGE_INSTRUCTION_SUBSTRINGS):
        return True
    return any(p.search(q) for p in _USAGE_INSTRUCTION_PATTERNS)


def query_has_product_reward_synonym(query: str) -> bool:
    """True when the user asks for per-SKU reward rows (any permutation of domain tokens)."""
    q = (query or "").strip().lower()
    if not q:
        return False
    anchor, value, actor = _reward_query_tokens(q)

    # Any mix of anchor + value and/or actor (e.g. "dealer loyalty token benefit E30").
    if anchor and (value or actor):
        return True
    if actor and value:
        return True
    if len(value) >= 2:
        return True

    # Value token + product lookup cue ("points for e30", "what is the token for salt seal").
    if value and _has_product_reward_lookup_cue(q):
        return True

    # Single strong value + reward-ish phrasing.
    if value and re.search(r"\b(?:reward|rewards|loyalty|heroes|contractor|dealer)\b", q, re.I):
        return True

    return bool(_REWARD_FOR_PRODUCT_RE.search(q))


def query_asks_loyalty_program(query: str) -> bool:
    """True for program-level loyalty/scheme questions (Colour Stars, Heroes overview, tiers, Fast Track)."""
    if not (query or "").strip():
        return False
    q = query.strip().lower()
    # Per-SKU reward lookup — not the Colour Stars / Heroes program overview.
    if query_has_product_reward_synonym(q):
        return False
    if any(s in q for s in _LOYALTY_PROGRAM_SUBSTRINGS):
        return True
    if any(p.search(q) for p in _LOYALTY_PROGRAM_PATTERNS):
        return True
    # "stars" + reward/loyalty context (avoid astronomy / product "star" names)
    if re.search(r"\bstars?\b", q) and any(w in q for w in ("loyalty", "reward", "program", "programme", "tier", "fast track", "qualif")):
        return True
    return False


def query_asks_product_specific_rewards(query: str) -> bool:
    """True when rewards/points are tied to a SKU (JSON reward_summary), not a loyalty program doc."""
    if not (query or "").strip():
        return False
    q = query.strip().lower()
    if query_asks_loyalty_program(q):
        return False
    if query_has_product_reward_synonym(q):
        return True
    if query_mentions_rewards_domain(q) and _has_product_reward_lookup_cue(q):
        return True
    return False


def primary_resolved_product_name(products: Optional[Sequence[Any]]) -> Optional[str]:
    """First resolved product display name (catalog order = most recent session product first)."""
    for p in products or []:
        if p is None:
            continue
        if isinstance(p, dict):
            name = (p.get("product_name") or p.get("baseProductName") or "").strip()
        else:
            name = (getattr(p, "product_name", None) or "").strip()
        if name:
            return name
    return None


def enrich_rag_query(
    query: str,
    *,
    resolved_products: Optional[Sequence[Any]] = None,
    usage_context: bool = False,
    loyalty_context: bool = False,
) -> str:
    """
    Append catalog / intent hints so vector search finds the right collateral.
    Does not rewrite the user's question for the LLM — retrieval only.
    """
    q = (query or "").strip()
    if not q:
        return q
    ql = q.lower()
    usage = usage_context or query_asks_usage_or_application_instructions(q)
    loyalty = loyalty_context or query_asks_loyalty_program(q)

    if usage:
        hints: List[str] = []
        if "directions for use" not in ql:
            hints.append("directions for use")
        if "pre painting" not in ql and "painting steps" not in ql:
            hints.append("painting steps surface preparation")
        pname = primary_resolved_product_name(resolved_products)
        if pname and pname.lower() not in ql:
            hints.append(pname)
        if hints:
            q = f"{q} {' '.join(hints)}".strip()

    if loyalty:
        hints = []
        if "loyalty program" not in ql and "rewards program" not in ql:
            hints.append("loyalty rewards program scheme")
        if hints:
            q = f"{q} {' '.join(hints)}".strip()

    try:
        from backend.app.kb.product_catalog import is_paint_quantity_or_area_query

        if is_paint_quantity_or_area_query(ql):
            hints = []
            if "coverage" not in ql:
                hints.append("coverage")
            if not any(w in ql for w in ("litre", "liter", "ltr", "litres", "liters")):
                hints.append("litres required")
            if "coat" not in ql:
                hints.append("coats")
            pname = primary_resolved_product_name(resolved_products)
            if pname and pname.lower() not in ql:
                hints.append(pname)
            if hints:
                q = f"{q} {' '.join(hints)}".strip()
    except Exception:
        pass

    return q


def chunk_looks_like_loyalty_collateral(chunk: Any) -> bool:
    """Whether a RAG chunk is from rewards/loyalty program docs (incl. mis-tagged pis PDFs)."""
    parts: List[str] = []
    for attr in ("chunk_id", "file_name", "product_name"):
        v = getattr(chunk, attr, None) or ""
        parts.append(str(v))
    payload = getattr(chunk, "payload", None) or {}
    if isinstance(payload, dict):
        parts.append(str(payload.get("file_name") or ""))
        parts.append(str(payload.get("chunk_id") or ""))
    text = (getattr(chunk, "text", None) or "")[:800]
    parts.append(text)
    blob = " ".join(parts).lower().replace(" ", "").replace("_", "")
    return any(m.replace(" ", "") in blob for m in LOYALTY_COLLATERAL_BLOB_MARKERS)


def query_requests_tabular_output(query: str) -> bool:
    """True when the user explicitly wants a table (skip LLM prose formatting)."""
    if not (query or "").strip():
        return False
    q = query.strip().lower()
    return any(
        p in q
        for p in (
            "in a table",
            "as a table",
            "tabular",
            "table format",
            "comparison table",
            "with headers",
            "markdown table",
            "show table",
            "give table",
        )
    )


_CATEGORY_LIST_QUESTION_PHRASES = (
    "what products",
    "which products",
    "list of products",
    "list products",
    "how many products",
    "products do we have",
    "products do you have",
    "products under",
    "what are the products",
    "tell me about the ",
    "product range",
    "products in ",
    "products under ",
)

_PRODUCT_SPECIFIC_FACT_PHRASES = (
    "pack size",
    "pack sizes",
    "packing size",
    "how many coats",
    "no.of coats",
    "no of coats",
    "number of coats",
    "coats required",
    "coverage",
    "dilution",
    "mixing ratio",
    "drying time",
    "warranty",
    "voc",
    "mrp",
    "dpl",
    "price of",
    "pricing for",
    "how much does",
    "shade",
    "shades",
    "feature",
    "highlighted",
    "reward points",
    "reward token",
    "loyalty points",
    "contractor benefit",
    "dealer benefit",
)

_PRODUCT_SPECIFIC_FACT_PATTERNS = (
    re.compile(r"\bhow\s+many\s+(?:pack|coats?|litres?|liters?|shades?)\b", re.I),
    re.compile(r"\bhow\s+much\s+(?:paint|ltr|litre|liter)\b", re.I),
    re.compile(r"\bwhat\s+(?:pack|coats?)\b", re.I),
)


def query_asks_category_product_list(query: str) -> bool:
    """User wants a list/overview of products in a bucket — not a single-SKU fact."""
    q = (query or "").strip().lower()
    if not q:
        return False
    return any(p in q for p in _CATEGORY_LIST_QUESTION_PHRASES)


def query_asks_product_specific_fact(query: str) -> bool:
    """True when the user wants a fact about one SKU (pack size, coverage, coats, etc.)."""
    q = (query or "").strip().lower()
    if not q:
        return False
    if query_asks_category_product_list(q):
        return False
    if any(p in q for p in _PRODUCT_SPECIFIC_FACT_PHRASES):
        return True
    if any(p.search(q) for p in _PRODUCT_SPECIFIC_FACT_PATTERNS):
        return True
    try:
        from backend.app.kb.product_catalog import is_paint_quantity_or_area_query

        if is_paint_quantity_or_area_query(q):
            return True
    except Exception:
        pass
    return False


def query_has_paint_quantity_and_coats(query: str) -> bool:
    """User asked both how much paint and how many coats in one message."""
    q = (query or "").strip().lower()
    if not q:
        return False
    has_coats = any(
        p in q
        for p in (
            "coat",
            "coats",
            "no.of coat",
            "no of coat",
            "number of coat",
        )
    )
    if not has_coats:
        return False
    try:
        from backend.app.kb.product_catalog import is_paint_quantity_or_area_query

        return is_paint_quantity_or_area_query(q)
    except Exception:
        return False


def query_needs_category_product_clarification(
    query: str,
    resolved_products: Optional[Sequence[Any]],
    criteria: Optional[dict],
) -> bool:
    """
    Category/subbrand question without a pinned SKU — ask which product before answering.
    """
    if not query_asks_product_specific_fact(query):
        return False
    crit = criteria or {}
    if crit.get("criteria_type") not in ("category", "subcategory", "subbrand"):
        return False
    if int(crit.get("count") or 0) < 2:
        return False

    unique_names = {
        _product_display_name(p).lower()
        for p in (resolved_products or [])
        if _product_display_name(p)
    }
    q = (query or "").lower()
    shade_or_base_q = any(
        w in q for w in ("shade", "shades", "base", "bases", "colour", "color", "tint", "tintable")
    )
    # Follow-up shade/base questions scoped to one catalog SKU (incl. dual baseproduct_ids).
    if shade_or_base_q and len(unique_names) == 1:
        return False

    try:
        from backend.app.kb.json_store import resolved_products_align_with_query

        if resolved_products and len(unique_names) == 1:
            if resolved_products_align_with_query(list(resolved_products), query):
                return False
    except Exception:
        pass
    return True


def _product_display_name(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, dict):
        return str(item.get("product_name") or item.get("baseProductName") or "").strip()
    return str(getattr(item, "product_name", None) or "").strip()


def format_category_product_clarification_response(
    query: str,
    criteria: dict,
    *,
    fact_hint: str = "",
) -> str:
    """User-facing clarification: list products in scope and ask for the exact SKU."""
    label = str(criteria.get("criteria_label") or "this range").strip()
    products = criteria.get("products") or []
    names: List[str] = []
    seen: set = set()
    q_l = (query or "").lower()
    prefer_enamel = "enamel" in q_l
    ranked: List[tuple[int, str]] = []
    for p in products:
        nm = _product_display_name(p)
        if not nm:
            continue
        key = nm.lower()
        if key in seen:
            continue
        seen.add(key)
        score = 0
        nm_l = nm.lower()
        if prefer_enamel and "enamel" in nm_l:
            score += 2
        if "primer" in nm_l and "enamel" not in nm_l and prefer_enamel:
            score -= 1
        ranked.append((score, nm))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    names = [nm for _, nm in ranked[:28]]
    bullets = "\n".join(f"- **{n}**" for n in names) if names else ""
    topic = fact_hint or "that detail"
    if "pack" in (query or "").lower():
        topic = "pack sizes"
    elif "coat" in (query or "").lower():
        topic = "number of coats and coverage"
    elif any(w in (query or "").lower() for w in ("coverage", "litre", "liter", "ltr", "paint")):
        topic = "litres needed and coverage"
    intro = (
        f"**{topic.title()}** can differ by product within **{label}**. "
        "Here are the products in that range — **which exact product** should I use?\n\n"
    )
    if bullets:
        intro += f"**Products under {label}:**\n{bullets}\n\n"
    intro += (
        "Reply with the **exact product name** (e.g. *Calista Ever Clear* or *Sparkle Gloss Enamel*) "
        f"and I'll share the correct **{topic}** for that SKU."
    )
    return intro


_GENERAL_OVERVIEW_PATTERNS = (
    re.compile(r"\btell\s+(?:me|us)\s+about\b", re.I),
    re.compile(r"\bcan\s+you\s+tell\s+me\b", re.I),
    re.compile(r"\bwhat\s+(?:is|are)\b", re.I),
    re.compile(r"\bexplain\s+(?:the\s+)?", re.I),
    re.compile(r"\b(?:information|info|details)\s+(?:about|on)\b", re.I),
    re.compile(r"\bi\s+want\s+to\s+know\s+(?:about\s+)?", re.I),
    re.compile(r"\bhelp\s+me\s+understand\b", re.I),
    re.compile(r"\bgive\s+me\s+(?:some\s+)?(?:information|info)\s+(?:about|on)\b", re.I),
)

# Curated ambiguous topics for open-ended product questions (pattern, label, options).
_AMBIGUOUS_GENERAL_TOPIC_RULES: List[tuple] = [
    (
        re.compile(r"\bmetallic\b"),
        "metallic finishes",
        [
            "**Metallic enamels** (for metal surfaces)",
            "**Metallic wood finishes** (decorative wood coatings)",
            "**Decorative metallics** (e.g. Dream Effects Metallic, Timeless Marmorino Metallic)",
        ],
    ),
    (
        re.compile(r"\bprimer\b"),
        "primers",
        [
            "**Interior wall primers**",
            "**Exterior wall primers**",
            "**Wood primers**",
            "**Epoxy / metal primers** (e.g. One Epoxy 1K, 2K Epoxy Primer)",
        ],
    ),
    (
        re.compile(r"\bpu\b(?!\s*(?:emulsion|paint\s+emulsion))"),
        "PU coatings",
        [
            "**Wood PU / Italian PU** (e.g. Allwood, Calista Italian PU)",
            "**Floor PU** (e.g. Neo Floor Shade)",
            "**PU enamels and clear coats**",
        ],
    ),
    (
        re.compile(r"\btexture\b|\btextures\b"),
        "textured finishes",
        [
            "**Interior decorative textures** (e.g. One True Look, Calista textures)",
            "**Exterior textured finishes**",
            "**Specialty effect textures** (e.g. Marmorino, Dream Effects)",
        ],
    ),
]


def query_asks_general_product_overview(query: str) -> bool:
    """Open-ended overview ask (tell me about / what is) — not a SKU-specific fact question."""
    q = (query or "").strip()
    if not q:
        return False
    if query_asks_category_product_list(q):
        return False
    q_l = q.lower()
    if not any(p.search(q_l) for p in _GENERAL_OVERVIEW_PATTERNS):
        return False
    brand_tail = q_l.rstrip("?.!, ")
    for bt in ("acme paints", "acme paint", "acme paints", "about acme", "about acme"):
        if bt in brand_tail:
            return False
    return True


def _group_products_into_clarification_options(
    products: Sequence[Any],
    label: str,
) -> List[str]:
    """Build 2–4 disambiguation options from catalog products in a broad bucket."""
    from collections import defaultdict

    buckets: dict[str, List[str]] = defaultdict(list)
    for p in products:
        bucket = (
            str(getattr(p, "subcategory", None) or getattr(p, "category", None) or label or "Other")
        ).strip()
        nm = _product_display_name(p)
        if not nm:
            continue
        seen_in_bucket = {x.lower() for x in buckets[bucket]}
        if nm.lower() not in seen_in_bucket:
            buckets[bucket].append(nm)

    options: List[str] = []
    ranked_buckets = sorted(buckets.items(), key=lambda x: (-len(x[1]), x[0]))
    if len(ranked_buckets) >= 2:
        for bucket, names in ranked_buckets[:4]:
            example = names[0]
            if len(ranked_buckets) <= 4 and bucket and bucket.lower() != (label or "").lower():
                options.append(f"**{bucket}** (e.g. {example})")
            else:
                options.append(f"**{example}**")
    elif products:
        seen: set = set()
        for p in products:
            nm = _product_display_name(p)
            if not nm or nm.lower() in seen:
                continue
            seen.add(nm.lower())
            options.append(f"**{nm}**")
            if len(options) >= 4:
                break
    return options[:4] if len(options) >= 2 else []


def build_general_topic_clarification(
    query: str,
    resolved_products: Optional[Sequence[Any]],
    catalog: Any,
) -> Optional[Dict[str, Any]]:
    """
    When a general product question is too broad, return leading options for the user to narrow down.
    """
    q = (query or "").strip()
    if not q or not query_asks_general_product_overview(q):
        return None
    if query_asks_product_specific_fact(q):
        return None
    if query_asks_official_document_portal(q):
        return None

    q_l = q.lower()
    if re.search(r"\b(vs|versus|compare|comparison|difference\s+between|better|best|recommend)\b", q_l):
        return None

    try:
        from backend.app.kb.product_catalog import _explicit_subbrand_family_query, _query_has_specific_product_line

        if _explicit_subbrand_family_query(q) or _query_has_specific_product_line(q):
            return None
    except Exception:
        pass

    unique_names = {
        _product_display_name(p).lower()
        for p in (resolved_products or [])
        if _product_display_name(p)
    }
    if len(unique_names) == 1:
        try:
            from backend.app.kb.json_store import resolved_products_align_with_query

            if resolved_products and resolved_products_align_with_query(list(resolved_products), q):
                return None
        except Exception:
            pass

    for pattern, topic, options in _AMBIGUOUS_GENERAL_TOPIC_RULES:
        if pattern.search(q_l):
            return {"topic": topic, "options": list(options)}

    crit = catalog.get_products_for_query_criteria(q)
    ctype = str(crit.get("criteria_type") or "")
    count = int(crit.get("count") or 0)
    label = str(crit.get("criteria_label") or "").strip()
    label_l = label.lower()

    if ctype == "subbrand" and label_l:
        if re.search(rf"\b{re.escape(label_l)}\b", q_l):
            return None
        if label_l in q_l and not re.search(rf"\b{re.escape(label_l)}\b", q_l):
            ctype = ""

    if ctype in ("category", "subcategory") and count >= 2:
        options = _group_products_into_clarification_options(crit.get("products") or [], label)
        if len(options) >= 2:
            return {"topic": label or "this range", "options": options}

    return None


def format_general_topic_clarification_response(clarification: Dict[str, Any]) -> str:
    """Leading question with options, plus a rephrase hint for precision."""
    topic = str(clarification.get("topic") or "this topic").strip()
    options = [str(o).strip() for o in (clarification.get("options") or []) if str(o).strip()]

    if len(options) == 2:
        body = f"Are you asking about {options[0]} or {options[1]}?"
    elif options:
        bullets = "\n".join(f"- {o}" for o in options)
        body = (
            f"Your question about **{topic}** is quite broad. "
            f"Could you clarify which one you mean?\n\n{bullets}"
        )
    else:
        body = f"Your question about **{topic}** is quite broad."

    body += (
        "\n\nOr **rephrase your question** with the exact **product name** "
        "(e.g. *Dream Effects Metallic*, *Sparkle Gloss Enamel*) or the **surface/application** "
        "(interior wall, exterior, wood, metal) so I can give you a precise answer."
    )
    return body


def filter_loyalty_program_chunks(chunks: List[Any], *, min_keep: int = 4) -> List[Any]:
    """Prefer loyalty/rewards collateral; fall back to original ranking if filter is too aggressive."""
    if not chunks:
        return chunks
    matched = [c for c in chunks if chunk_looks_like_loyalty_collateral(c)]
    if len(matched) >= min_keep:
        return matched
    if matched:
        seen = {id(c) for c in matched}
        rest = [c for c in chunks if id(c) not in seen]
        return matched + rest[: max(0, min_keep - len(matched))]
    return chunks


# Official PIS / warranty document portal (website links — not in-chat PDF delivery)
_OFFICIAL_DOC_PORTAL_CUES = (
    "where can i find",
    "where to find",
    "where do i find",
    "where can i get",
    "where to get",
    "where would i find",
    "how can i access",
    "how to access",
    "how do i access",
    "access to",
    "get access",
    "download",
    "link to",
    "link for",
    "url for",
    "website for",
    "where is the",
    "where are the",
    "find the",
    "get the",
    "view the",
    "open the",
    "portal",
    "on the website",
    "on your website",
    "on acme paints website",
    "give me the",
    "send me the",
    "share the",
    "need the",
)

_PIS_DOC_MARKERS = (
    "product information sheet",
    "product info sheet",
    "information sheet",
    "data sheet",
    "datasheet",
    "technical sheet",
)

_WARRANTY_DOC_MARKERS = (
    "warranty document",
    "warranty documents",
    "warranty doc",
    "warranty pdf",
    "warranty papers",
    "warranty booklet",
)

_WARRANTY_PRODUCT_FACT_MARKERS = (
    "warranty on",
    "warranty for",
    "warranty of",
    "warranty period",
    "years warranty",
    "year warranty",
    "what is the warranty",
    "what's the warranty",
    "how long is the warranty",
    "warranty coverage",
    "warranty claim",
    "register warranty",
    "warranty registration",
    "minimum quantity",
    "moq for",
    "reqd for warranty",
)


def _query_asks_warranty_product_fact(query: str) -> bool:
    """True when the user wants warranty facts about a product, not document portal links."""
    q = (query or "").lower()
    return any(m in q for m in _WARRANTY_PRODUCT_FACT_MARKERS)


def query_asks_official_document_portal(query: str) -> Optional[str]:
    """Return ``pis``, ``warranty``, or ``both`` when the user wants official document portal links."""
    q = (query or "").strip().lower()
    if not q:
        return None

    has_portal_cue = any(cue in q for cue in _OFFICIAL_DOC_PORTAL_CUES) or (
        "access" in q
        and any(
            marker in q
            for marker in _PIS_DOC_MARKERS + _WARRANTY_DOC_MARKERS + (" pis", "pis ", "warranty document")
        )
    )
    if not has_portal_cue:
        return None

    wants_pis = any(m in q for m in _PIS_DOC_MARKERS) or bool(re.search(r"\bpis\b", q))
    wants_warranty_doc = any(m in q for m in _WARRANTY_DOC_MARKERS)
    if "warranty" in q and not _query_asks_warranty_product_fact(q):
        if wants_warranty_doc or any(
            tok in q for tok in ("document", "documents", "doc", "pdf", "paper", "download", "sheet")
        ):
            wants_warranty_doc = True

    if not wants_pis and not wants_warranty_doc:
        return None
    if wants_pis and wants_warranty_doc:
        return "both"
    return "pis" if wants_pis else "warranty"


def format_official_document_portal_response(kind: str) -> str:
    """Static message with links to official PIS and/or warranty pages on acmepaints.com."""
    from backend.src.config.settings import settings

    pis_url = (getattr(settings, "PRODUCT_INFO_BASE_URL", "") or "").strip().rstrip("/")
    warranty_url = (getattr(settings, "WARRANTY_PORTAL_URL", "") or "").strip().rstrip("/")
    kind = (kind or "both").strip().lower()

    if kind == "pis":
        return (
            "You can find **Product Information Sheets (PIS)** on the Acme Paints website:\n\n"
            f"[Product information sheets]({pis_url})"
        )
    if kind == "warranty":
        return (
            "You can find **warranty documents** on the Acme Paints website:\n\n"
            f"[Warranty]({warranty_url})"
        )
    lines = [
        "You can find official Acme Paints documents on our website:",
        "",
        f"- **Product Information Sheets (PIS):** [Product information sheets]({pis_url})",
        f"- **Warranty documents:** [Warranty]({warranty_url})",
    ]
    return "\n".join(lines)
