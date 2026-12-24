# backend/app/router.py
"""
Intent/entity extraction and retrieval plan.
Product-first: resolve ALL relevant products then detect intents and run retrieval.

Comparison is generalised: one COMPARISON intent for internal (our products),
competitor comparison, or warranty vs competitors. Retrieval fetches broad context
(PIS, brochure, flipbook, warranty, competitor mapping); the LLM interprets
query + context to answer appropriately.

Design: Prefer retrieval breadth over hardcoded phrase lists. When a query could
match multiple intents (e.g. "how much" = price or quantity), we retrieve for
both and let the LLM choose from context (see SOURCE AWARENESS in llm_service).
Avoid adding new keywords for every user phrasing; use semantic overlap (e.g.
"how much" + PRICING → also fetch PRODUCT_INFO/PIS) so the model can answer
from the right source.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from backend.app.memory import ConversationState
from backend.app.kb.product_catalog import get_product_catalog, ResolvedProduct, is_paint_quantity_or_area_query
from backend.app.kb.json_store import get_json_store, is_reverse_product_lookup_query
from backend.app.kb.collection_shade_master import (
    build_shade_lookup_result,
    extract_collection_filter_from_query,
    extract_shade_name_from_query,
    filter_shade_summary_by_collection,
    get_merged_shade_summary,
    is_colorant_formulation_query,
    lookup_shades_by_name,
    user_asks_for_shade_list,
    user_asks_for_shade_overview,
)
from backend.app.executors import get_parallel_executor
from backend.app.kb.rag_retriever import get_rag_retriever, RAGChunk
from backend.app.router_lexicon import LX
from backend.src.util.regex_safe import clip_text_for_regex

# ----- Rule-based intent keywords (quick classifier) -----
# Typos normalised before matching (warramty, ocmpetitors, comparision, competitros, etc.)
QUERY_TYPO_NORMALIZATIONS = [
    (r"\bequiva;nt\b", "equivalent"),
    (r"\bequivalant\b", "equivalent"),
    (r"\bequivelent\b", "equivalent"),
    (r"\bwarramty\b", "warranty"),
    (r"\bwaranty\b", "warranty"),
    (r"\bwarrenty\b", "warranty"),
    (r"\bwarrnaty\b", "warranty"),
    (r"\bwarrnty\b", "warranty"),
    (r"\bocmpetitors\b", "competitors"),
    (r"\bcompetitros\b", "competitors"),
    (r"\bcompetitiors\b", "competitors"),
    (r"\bcompettitors\b", "competitors"),
    (r"\bcompetetors\b", "competitors"),
    (r"\bcompatitors\b", "competitors"),
    (r"\bcomapre\b", "compare"),
    (r"\bcomparision\b", "comparison"),
    (r"\bcomaprison\b", "comparison"),
    (r"\bdlp\b", "dpl"),
    (r"\bcompatitor\b", "competitor"),
    (r"\binformtion\b", "information"),
    (r"\bbeenifts\b", "benefits"),
    (r"\bbenifits\b", "benefits"),
    (r"\bbenfits\b", "benefits"),
    (r"\bhwo\b", "how"),
    (r"\bereach\b", "reach"),
    (r"\bamrket\b", "market"),
    # PIS / dilution typos — without these, query falls through to GENERAL and misses PRODUCT_INFO
    (r"\bdiltuion\b", "dilution"),
    (r"\bdilutuion\b", "dilution"),
    (r"\bdilutoin\b", "dilution"),
    (r"\bdiluution\b", "dilution"),
    (r"\bdilutions\b", "dilution"),
    (r"\bfo\s+use\b", "for use"),
    (r"\bdirections?\s+of\s+use\b", "directions for use"),
    (r"\bdirections?\s+to\s+use\b", "directions for use"),
]

# Competitor brand names (lowercase) for "compare Acme X and [competitor] Y" -> COMPETITOR_COMPARISON / flipbook.
COMPETITOR_BRANDS = frozenset({
    "rival paints", "asian paint", "berger", "nerolac", "akzo", "dulux", "indigo", "pidilite", "nippon", "jsw",
    "apcolite", "trucare", "platina", "beauty gold", "superclean", "easy clean", "aquatech",
    "ap tractor", "tractor emulsion", "tractor",
})

# Shared warranty tokens for intent classifier + `_explicit_warranty_ask` (Sonar duplicated-lines / S1192).
_WARRANTY_LEX_CORE: Tuple[str, ...] = (
    "warranty",
    "guarantee",
    LX.WARRANTY_SCOPE,
    LX.CLAIM_PROCEDURE,
    LX.WARRANTY_PARAMETER,
)

# Comparison split into three intents: internal (our products), competitor, warranty comparison.
# Detection: warranty comparison first, then competitor vs internal by query (equivalent / compare+competitor brand).
INTENT_KEYWORDS = {
    "PRICING": [
        "price", "pricing", "mrp", "dpl", "dlp", LX.DEALER_PRICE, "cost", "rate", LX.HOW_MUCH,
        "rupee", "rupees", "₹", "inr", "budget", "affordable", "cheap", "cost-effective",
    ],
    "WARRANTY": [
        # Do not use bare "process" — it matches unrelated phrases; claim procedure / warranty scope remain.
        *_WARRANTY_LEX_CORE,
        "years warranty",
        "claim",
        "exclusion",
    ],
    "WARRANTY_COMPARISON": [
        "warranty comparison", "warranty vs", "warranty with", "compare warranty", "warranty mapping",
        "warranty comparison with", "warranty versus",
        "warranty to market", "warranty to its market", "compare warranty to", "warranty vs market",
        "warranty compared to market", "warranty to its market equivalents",
        "muqable", "muqabala", "dono ki warranty", "warranty ka muqable", "in dono ki warranty",
        "warranty ka muqabala", "dono ki warranty ka muqable",
    ],
    "COMPETITOR_COMPARISON": [
        "competitor", "competitors", "equivalent", "asian", "berger", "flipbook", "mapping",
        "against competitors", "to competitors", "wrt", "with respect to", "flipbook prime", "flipbook trade",
        "competitor equivalent", "competitor mapping",
        "competition", "market me competition", "competition kaun", "market competition", "competitors in market",
        "iske market me competition", "market me kaun hai",
        # Unambiguous competitor-comparison phrases (so "compare to its competitors" wins over internal)
        "compare to its competitor", "compare to its competitors", "compare with competitor", "compare with competitors",
        "compare against competitor", "compare against competitors", "compared to competitor", "compared to competitors",
        "vs competitor", "vs competitors", "versus competitor", "versus competitors",
        "to its competitor", "to its competitors", "with competitor", "with competitors",
        "against competitor", "against competitors", "vs its competitor",
        # "What products compete with Weathercoat?" — compete ≠ competition substring
        LX.COMPETE_WITH, LX.COMPETES_WITH, LX.COMPETING_WITH, "products compete",
        "what competes with", "who competes with", LX.COMPETE_AGAINST, "competing against",
        "rivals for", "rival products",
    ],
    "INTERNAL_COMPARISON": [
        "compare", "comparison", "vs", "versus", "difference", "differences",
        LX.DIFFERENT_FROM, LX.DIFFERENT_THAN, LX.DIFFERS_FROM,
        "internal comparison", "compare our", "compare one ", "compare acme", "compare calista", "compare style",
        "compare prime", "difference between",
        # "Which is better X and Y" / "better between" — otherwise these route to GENERAL and miss PIS for both SKUs
        "which is better", "which product is better", "which one is better", "better between", "product is better",
    ],
    "PRODUCT_INFO": [
        "feature", "benefit", "specification", "coverage", "drying time", "dilution", "dilute", "diluting",
        "thinning", "thin with", "mixing", "mix with", "mixing ratio", "how to mix",
        LX.HOW_TO_APPLY, "application",
        "directions for use", "directions of use", "instructions for use",
        "how to use", "usage instructions", "painting steps", "pre painting",
        "surface preparation", "technical information", "advantages", "usp", "usps",
        "pis", "product information", "information sheet",
    ],
    "PITCH": [
        "pitch", "training",
        "pitch kaise", "kaise pitch", "kaise karunga", "kaise karoon", "kaise karu", "kaise doon",
        "ise pitch", "isse pitch", "dealer ko pitch", "pitch doon", "pitch do", "karunga", "karoon",
        "kaise bechu", "kaise sell", "bechu", "sell ", "dealer ko",
    ],
    "REWARDS": [
        "reward", "reward point", "reward points", "reward token", "reward tokens",
        "points", "token", "tokens", "contractor", "contractor benefit", "contractor loyalty",
        "dealer loyalty", "dealer points", "base benefit", "benefit point", "benefit points",
        "loyalty point", "loyalty points", "heroes", "scheme", "loyalty",
        "loyalty program", "loyalty programme", "fast track", "qualification",
        "colour stars", "color stars",
    ],
    # Avoid bare "color"/"colour" — false-positive on product names (e.g. Color Smart).
    "SHADES_BASES": ["shade", "shades", "base", "bases", "colours", "colors", "tint", "tinting"],
    "CERTIFICATION": [
        "certificate",
        "certification",
        "certified",
        "tds",
        "msds",
        "sri",
        LX.SOLAR_REFLECTIVE,
        LX.VOLATILE_ORGANIC,
        LX.TEST_REPORT,
        "greenpro",
        "griha",
        "lead free",
        "chrome free",
        # Lab / certificate sheet metrics (often in Prime certifications PDFs, not PIS/pricing)
        "dft",
        "wvt",
        LX.DRY_FILM,
        LX.WATER_VAPOUR,
        LX.WATER_VAPOR,
        "vapour transmission",
        "vapor transmission",
        "permeance",
        "permeability",
    ],
    "GENERAL": [],
}

# Intent priority. Comparison subtypes before GENERAL so we resolve one comparison type.
INTENT_PRIORITY = [
    "PRICING",
    "WARRANTY",
    "WARRANTY_COMPARISON",
    "COMPETITOR_COMPARISON",
    "INTERNAL_COMPARISON",
    "REWARDS",
    "SHADES_BASES",
    "CERTIFICATION",
    "PRODUCT_INFO",
    "PITCH",
    "GENERAL",
]


def _explicit_warranty_ask(q: str) -> bool:
    """User is asking about warranty/guarantee/claims — not generic PIS topics."""
    ql = (q or "").lower()
    # Trailing " warranty" is sometimes appended for intent inheritance from the prior turn; do not treat as the user's ask.
    if _query_asks_cert_lab_technical(q):
        ql = ql.rstrip()
        suf = " warranty"
        if ql.endswith(suf):
            ql = ql[: -len(suf)].rstrip()
    return any(
        w in ql
        for w in (
            *_WARRANTY_LEX_CORE,
            "replacement cost",
            "warranty exclusion",
            "years warranty",
            "year warranty",
        )
    )


def _query_asks_cert_lab_technical(q: str) -> bool:
    """Lab / certification metrics (SRI, VOC, etc.) — must not inherit WARRANTY from the previous turn."""
    if not (q or "").strip():
        return False
    ql = (q or "").lower()
    if re.search(r"\bsri\b", ql):
        return True
    if re.search(r"\bvoc\b", ql) or LX.VOLATILE_ORGANIC in ql:
        return True
    if LX.SOLAR_REFLECTIVE in ql or "reflective index" in ql or "cool roof" in ql:
        return True
    if LX.TEST_REPORT in ql or "lab report" in ql or "certificate of conformity" in ql:
        return True
    if "greenpro" in ql or "griha" in ql:
        return True
    if "lead free" in ql or "chrome free" in ql:
        return True
    if re.search(r"\btds\b", ql) or "msds" in ql:
        return True
    if "certification" in ql:
        return True
    if re.search(r"\bdft\b", ql) or re.search(r"\bwvt\b", ql):
        return True
    if LX.DRY_FILM in ql or LX.WATER_VAPOUR in ql or LX.WATER_VAPOR in ql:
        return True
    if "vapour transmission" in ql or "vapor transmission" in ql:
        return True
    return False


def _wants_pis_first(q: str) -> bool:
    """Benefits, application, specs, coverage (spread), surface prep — PIS is primary vs warranty docs."""
    from backend.app.query_signals import query_asks_usage_or_application_instructions

    if _explicit_warranty_ask(q):
        return False
    if query_asks_usage_or_application_instructions(q):
        return True
    ql = (q or "").lower()
    if re.search(r"\bpis\b", ql):
        return True
    cues = (
        "benefit",
        "benifit",
        "beenift",
        "feature",
        "advantage",
        "surface preparation",
        "substrate preparation",
        "technical information",
        "technical specification",
        LX.HOW_TO_APPLY,
        LX.APPLICATION_PROCESS,
        "application method",
        "mixing",
        "mixing ratio",
        "mix with",
        "how to mix",
        "dilution",
        "dilute",
        "diluting",
        "thinning",
        "drying time",
        "spread rate",
        "theoretical coverage",
        "forced coverage",
        "product information",
        "information sheet",
        "what are the benefits",
        "what is the coverage",
        "uses of ",
        "where to apply",
    )
    if any(c in ql for c in cues):
        return True
    # "application" alone can be ambiguous; pair with non-warranty product verbs
    if "application" in ql and any(
        x in ql for x in ("how", "step", "method", "instruction", "prepare", "surface", "brush", "roller", "spray")
    ):
        return True
    return False


def _structured_fact_types_for_query(query: str) -> List[str]:
    """Structured JSON fact types requested by the user; avoids broad dumps."""
    q = (query or "").lower()
    fact_types: List[str] = []
    technical_terms = (
        "elongation",
        "crack bridging",
        "uv resistance",
        "uv protection",
        "temperature",
        "voc",
        "gloss retention",
        "curing time",
        "recoat time",
        "shelf life",
        "solid content",
        "thermal shock",
        "chemical fumes",
        "adhesion",
        "chalky",
        "alkali",
        "mild protection",
        "hot and dry",
        "climates",
        "finish",
        "sheen",
    )
    if re.search(
        r"\bcoverage\b|\bsq\s*ft\b|\bsqft\b|\bsquare\s+feet\b|\bconsumption\b|\bspread\s+rate\b",
        q,
    ):
        fact_types.append("coverage")
    # Warranty: pull structured headline years/period from supplement JSON (tables are often missed by RAG).
    try:
        from backend.app.kb.warranty_eligibility import query_asks_warranty_registration_minimum

        if query_asks_warranty_registration_minimum(q):
            fact_types.append("warranty")
    except Exception:
        pass
    if any(w in q for w in ("warranty", "guarantee")) or (
        any(w in q for w in ("warranty period", "warranty duration", "how long", "how many years", "years"))
        and ("warranty" in q or "guarantee" in q)
    ):
        if "warranty" not in fact_types:
            fact_types.append("warranty")
    if any(w in q for w in ("dilution", "dilute", "diluting", "thinning", "thin with", "water dilution")):
        fact_types.append("dilution")
    if any(w in q for w in ("mixing ratio", "mix ratio", "mixing", "mix with", "how to mix")):
        fact_types.append("mixing_ratio")
    if any(w in q for w in ("shade", "shades", "colour", "color", "tint", "tinting")):
        fact_types.append("shades")
    if any(w in q for w in ("base", "bases")):
        fact_types.append("bases")
    if any(w in q for w in ("feature", "features", "benefit", "benefits", "highlighted", "resistance", "resistant", "brightness", "whiteness", "scuff", "washable")):
        fact_types.append("features")
    if any(w in q for w in technical_terms):
        fact_types.append("technical_specs")
        if any(w in q for w in ("voc", "sheen", "finish", "gloss retention", "uv resistance", "algae", "fungus")):
            fact_types.append("features")
    if any(w in q for w in ("application", "apply", "process", "surface preparation", "painting system", "steps", "method", "brush", "roller", "spray")):
        fact_types.append("application")
    if "primer" in q and any(w in q for w in ("used for", "should be used", "which wall primer", "which primer")):
        fact_types.append("application")
        fact_types.append("features")
    if any(w in q for w in ("drying time", "dry time", "recoat", "touch dry", "topcoat")):
        fact_types.append("drying_time")
    return fact_types


# User is refining/correcting what they meant (not a fresh catalog-only question).
_USER_SCOPE_CORRECTION_CUES = (
    "i meant",
    "i mean ",
    "actually ",
    "not that",
    "wrong ",
    "correction",
    "no, i meant",
    "no i meant",
    "i was asking",
    "i was referring",
    "i'm asking about",
    "i am asking about",
    "you misunderstood",
    "misunderstood",
    "that's not what",
    "that is not what",
    "not the right",
    "not what i",
    "to clarify",
    "clarification:",
)


def _query_looks_like_scope_correction(q_lower: str) -> bool:
    if not q_lower:
        return False
    return any(c in q_lower for c in _USER_SCOPE_CORRECTION_CUES)


def _query_for_intent_detection(query: str, last_intent: Optional[str]) -> str:
    """For short follow-ups, expand query so we inherit last intent.
    Only skip when the query has strong *intent* keywords (price, warranty, compare, etc.);
    do NOT skip when the query only mentions a product/subbrand (e.g. 'what about Calista X' should inherit PRICING)."""
    if not query or not last_intent:
        return query or ""
    words = (query or "").strip().split()
    if len(words) > 10:
        return query
    q_lower = query.lower()
    # Skip inheritance only when user is being explicit about a *different* intent (e.g. "what about Calista warranty")
    strong_intent = [
        "warranty",
        "price",
        "pricing",
        "mrp",
        "dpl",
        "reward",
        "points",
        "shade",
        "base",
        "certificate",
        "pis",
        "brochure",
        "compare",
        "comparison",
        "competitor",
        "competition",
        "market",
        "vs",
        "versus",
        "flipbook",
        "pitch",
        "training",
        "sri",
        LX.SOLAR_REFLECTIVE,
        LX.VOLATILE_ORGANIC,
        "certification",
        LX.TEST_REPORT,
        "msds",
        "tds",
        "greenpro",
        "griha",
        "dft",
        "wvt",
        LX.DRY_FILM,
        LX.WATER_VAPOR,
        LX.WATER_VAPOUR,
    ]
    if any(s in q_lower for s in strong_intent):
        return query
    # Product-info ask (e.g. "give details on BV70", "tell me about N52") should not
    # inherit prior comparison intent from previous turns.
    if (
        _query_asks_about_specific_product(query)
        and not _query_compare_two_entities(query)
        and not _query_asks_equivalent(query)
    ):
        return query
    # Catalog / range phrasing usually means hierarchy, not inherited intent — unless user is correcting scope
    # (e.g. after competitors answer: "i meant the One product range" must not become a bare catalog browse).
    _catalog_range_phrases = (
        LX.WHAT_PRODUCTS,
        LX.WHICH_PRODUCTS,
        "products do we",
        "products do you",
        LX.DO_WE_OFFER,
        LX.DO_YOU_OFFER,
        LX.PRODUCT_RANGE,
        LX.LIST_OF_PRODUCTS,
        "how many products",
        LX.WHAT_DO_YOU_OFFER,
        LX.WHAT_DO_WE_OFFER,
    )
    _sticky_intent_for_catalog_override = (
        "WARRANTY_COMPARISON",
        "COMPETITOR_COMPARISON",
        "INTERNAL_COMPARISON",
        "PRICING",
        "WARRANTY",
        "PRODUCT_INFO",
        "PIS",
        "REWARDS",
        "SHADES_BASES",
        "PITCH",
    )
    if any(p in q_lower for p in _catalog_range_phrases) and not (
        _query_looks_like_scope_correction(q_lower)
        and last_intent in _sticky_intent_for_catalog_override
    ):
        return query
    if last_intent == "COMPARISON":
        return query + " comparison"
    if last_intent == "COMPETITOR_COMPARISON":
        # New named-product ask after a compare turn — do not inherit competitor intent.
        if _query_asks_about_specific_product(query):
            return query
        # Use "competitors" so COMPETITOR_COMPARISON keywords match; bare "comparison" routes to INTERNAL.
        return query + " competitors"
    if last_intent == "WARRANTY_COMPARISON":
        return query + " warranty comparison"
    if last_intent == "INTERNAL_COMPARISON":
        return query + " comparison"
    if last_intent == "WARRANTY":
        # Follow-up is about PIS topics (benefits, how to apply, coverage…) — do not inherit "warranty"
        if _wants_pis_first(query) or _query_asks_cert_lab_technical(query):
            return query
        return query + " warranty"
    if last_intent == "PRICING":
        return query + " pricing"
    if last_intent in ("PRODUCT_INFO", "PIS"):
        from backend.app.query_signals import query_asks_usage_or_application_instructions

        if query_asks_usage_or_application_instructions(query):
            return query + " directions for use product information"
        return query + " product information"
    if last_intent == "REWARDS":
        return query + " rewards"
    if last_intent == "SHADES_BASES":
        return query + " shades bases"
    if last_intent == "PITCH":
        return query + " pitch"
    return query


def _strip_product_scope_prefix(query: str) -> str:
    """Strip 'For Product A, Product B: ' prefix so intent detection uses the actual question, not product names.
    Avoids e.g. 'For NEO FLOOR SHADE: who are their competition' matching SHADES_BASES due to 'shade' in product name.
    """
    if not query or not query.strip():
        return query or ""
    q = query.strip()
    # Match "For ... : " at start (product names can contain commas, so match greedily until ": "
    if q.lower().startswith("for ") and ": " in q:
        idx = q.find(": ")
        if idx > 4:
            return q[idx + 2:].strip() or q
    return q


def _is_greeting_only(query: str) -> bool:
    """True if the query is only a short greeting (no product/info request)."""
    q = (query or "").strip().lower()
    if not q:
        return True
    q_clean = q.rstrip(".!?")
    words = q_clean.split()
    if len(words) > 3:
        return False
    greetings = (
        "hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening",
        "hi there", "hello there", "hey there", "good day", "howdy",
    )
    if q_clean in greetings:
        return True
    if len(words) == 1 and words[0].rstrip(".!?") in ("hello", "hi", "hey", "greetings", "howdy"):
        return True
    # "good morning", "hi there", "hello team", "hey all", etc.
    if len(words) == 2 and words[0] in ("good", "hello", "hi", "hey") and words[1] in ("morning", "afternoon", "evening", "there", "day", "team", "all", "everyone", "folks", "guys"):
        return True
    if len(words) == 3 and words[0] in ("good", "hello", "hi", "hey") and words[1] in ("morning", "afternoon", "evening") and words[2] in ("team", "all", "everyone"):
        return True
    return False


def _is_identity_or_meta_query(query: str) -> bool:
    """True if the user is asking who the assistant is (who are you / who am i / what are you).
    We answer with a fixed intro and skip RAG so we don't mix in previous product context."""
    if not query or not query.strip():
        return False
    q = query.strip().lower().rstrip(".!?")
    identity_phrases = (
        "who are you", "who am i", "what are you", "who is this", "what is this",
        "are you a bot", "are you ai", "are you a robot", "are you human",
        "what can you do", "what do you do", "introduce yourself", "your name",
    )
    if q in identity_phrases:
        return True
    if len(q.split()) <= 5 and any(p in q for p in identity_phrases):
        return True
    return False


def _is_contact_or_office_query(query: str) -> bool:
    """True if the user is asking how to reach/contact Acme office (out of scope — return Oops)."""
    if not query or not query.strip():
        return False
    q = _normalize_query_typos(query).strip().lower()
    contact_phrases = (
        "how to reach", "how to contact", "reach acme", "acme office", "office address",
        "where is the office", "where is office", "contact acme", "contact acme",
        "office location", "head office", "corporate office", "how to get to",
    )
    return any(p in q for p in contact_phrases)


def _is_tax_or_financial_out_of_scope(query: str) -> bool:
    """Tax filing, ITR, GST returns, etc. — not Acme Paints product scope."""
    if not query or not query.strip():
        return False
    q = _normalize_query_typos(query).strip().lower()
    phrases = (
        "file my tax", "file taxes", "filing tax", "income tax", "itr ",
        " gst ", "gst return", "gst filing", "tax return", "how to file tax",
        "tax deduction", "tax refund", "salary tax",
    )
    return any(p in q for p in phrases)


def _query_has_tell_word_about(q: str) -> bool:
    """STT/typos: 'tell em about X' / 'tell us about X' (linear token scan, no regex)."""
    words = q.split()
    for i in range(len(words) - 2):
        if words[i] == "tell" and words[i + 2] == "about" and len(words[i + 1]) <= 16:
            return True
    return False


def _query_asks_about_specific_product(query: str) -> bool:
    """True if the query looks like asking about a specific product (e.g. 'tell me about X', 'features of X').
    Used to show a clear 'product not in catalog' message when resolution returns nothing."""
    if not query or not query.strip():
        return False
    q = clip_text_for_regex(query.strip().lower(), max_chars=8192)
    # Feature-to-product ("which product offers X") — not a named-SKU lookup.
    if is_reverse_product_lookup_query(query):
        return False
    if re.search(r"\bwhich\s+product\b", q):
        return False
    # "Tell me about its warranty" — pronoun refers to prior turn; not a new unnamed catalog lookup.
    if re.search(
        r"\b(its|their)\s{1,64}(\w{1,48}\s{1,64}){0,2}(warranty|guarantee|coverage|claim|period)\b", q
    ) or (
        re.search(r"\b(the|this|that)\s{1,64}product\b", q)
        and any(w in q for w in ("warranty", "guarantee", "coverage", "claim"))
    ):
        return False
    # Brand-level queries ("tell me about acme", "what is acme paints") — not a specific SKU lookup.
    # These should pass through to the GENERAL intent handler for a brand overview response.
    _q_clean = q.strip().rstrip("?!.,")
    for _bt in ("acme paints", "acme", "acme", "acme paint", "acme paints", "acme paint", "acme paints"):
        if _q_clean == _bt or _q_clean.endswith(" " + _bt):
            return False
    product_ask_phrases = (
        "tell me about", "features of", "information about", "details of", "info about",
        "details on", "detail on", "give details on", "give detail on",
        "what is ", "what are ", "specifications of", "specs of", "warranty of",
        "price of", "coverage of", "how much for ", "tell about ",
    )
    if any(p in q for p in product_ask_phrases):
        return True
    # STT/typos: "tell em about X", "tell us about X"
    if _query_has_tell_word_about(q):
        return True
    return False


def _compare_two_is_internal_acme_only(
    user_query: str,
    resolved_products: Optional[List[Any]],
) -> bool:
    """True when 'compare/difference between' two Acme Paints SKUs (no competitor brand in query)."""
    if not _query_compare_two_entities(user_query or ""):
        return False
    if len(resolved_products or []) < 2:
        return False
    q = (user_query or "").lower()
    if _query_mentions_competitor_brand(q):
        return False
    for part in _extract_compare_pair(user_query or ""):
        pl = (part or "").lower()
        if any(brand in pl for brand in COMPETITOR_BRANDS):
            return False
        if any(p in pl for p in ("acme", "acme")) and len(pl.split()) <= 3:
            continue
    return True


_FALLBACK_SCAFFOLD_PHRASES: tuple[str, ...] = tuple(
    sorted(
        (
            "bita sakte hain",
            "bata sakte hain",
            "can you",
            "could you",
            "difference",
            "between",
            "compare",
            "please",
            "mujhe",
            "about",
            "tell",
            "kya",
            "aap",
        ),
        key=len,
        reverse=True,
    )
)


def _extract_requested_product_phrase(query: str) -> str:
    """Extract the likely product phrase from user query for fuzzy 'did you mean' suggestions."""
    if not query:
        return ""
    q = query.strip()[:8192]
    ql = q.lower()
    _tail = r"(.{1,4000})"
    _tail2 = r"(.{1,4000}?)"
    patterns = (
        rf"tell me about\s{{1,64}}{_tail}",
        rf"features of\s{{1,64}}{_tail}",
        rf"information about\s{{1,64}}{_tail}",
        rf"details of\s{{1,64}}{_tail}",
        rf"info about\s{{1,64}}{_tail}",
        rf"specifications of\s{{1,64}}{_tail}",
        rf"specs of\s{{1,64}}{_tail}",
        rf"warranty of\s{{1,64}}{_tail}",
        rf"price of\s{{1,64}}{_tail}",
        rf"coverage of\s{{1,64}}{_tail}",
        rf"difference between\s{{1,64}}{_tail2}\s{{1,64}}and\s{{1,64}}{_tail}",
        rf"compare\s{{1,64}}{_tail2}\s{{1,64}}and\s{{1,64}}{_tail}",
    )
    for pat in patterns:
        m = re.search(pat, ql)
        if not m:
            continue
        cand = m.group(1).strip()
        if " and " in cand:
            cand = cand.split(" and ", 1)[0].strip()
        return cand.rstrip("?.!,;:").strip()
    # Fallback: remove question scaffolding words and keep noun-like tail (bounded per-token subs avoid ReDoS on big alternations; S5852).
    cleaned = q
    for _tok in _FALLBACK_SCAFFOLD_PHRASES:
        cleaned = re.sub(rf"(?i)\b{re.escape(_tok)}\b", " ", cleaned)
    cleaned = re.sub(r"\s{1,64}", " ", cleaned).strip()
    return cleaned.rstrip("?.!,;:").strip()


# Patterns for vague "which is better?" / "best product?" / "recommend?" — no category or specific products.
_VAGUE_RECOMMENDATION_PATTERNS = (
    r"\bwhich\s{1,64}product\s{1,64}is\s{1,64}(better|best)\b",
    r"\bwhich\s{1,64}product\s{1,64}(better|best)\b",
    r"\bwhich\s{1,64}is\s{1,64}(better|best)\b",
    r"\bwhich\s{1,64}(better|best)\b",
    r"\bwhat(\s{1,64}is|\s{1,64}are)\s{1,64}the\s{1,64}best\b",
    r"\b(better|best)\s{1,64}product\b",
    r"\bwhat\s{1,64}do\s{1,64}you\s{1,64}recommend\b",
    r"\brecommend\s{1,64}a\s{1,64}product\b",
    r"\brecommend\s{1,64}product\b",
    r"\bwhich\s{1,64}one\s{1,64}is\s{1,64}better\b",
    r"\bwhich\s{1,64}paint\s{1,64}is\s{1,64}better\b",
)
# If the query contains one of these, we consider it specific enough — do not treat as vague.
_SPECIFIC_CATEGORY_WORDS = (
    "interior", "exterior", "waterproofing", "waterproof", "primer", "emulsion",
    "enamel", "wood", "metal", "cement", "wall", "roof", "calista", "style", "one ",
    "prime", "alldry", "allwood", "neo star", "pure elegance", "ever clear", "color smart",
)


def _is_vague_recommendation(query: str, resolved_products: List[Any]) -> bool:
    """True if the user is asking a generic 'which is better?' / 'best product?' without specifying category or products.
    In that case we should ask for clarification first instead of returning a long generic answer."""
    if not query or not query.strip():
        return False
    q = query.strip().lower()
    # Must match a recommendation / comparison question
    if not any(re.search(pat, q, re.IGNORECASE) for pat in _VAGUE_RECOMMENDATION_PATTERNS):
        return False
    # If they specified a category or product family, not vague
    if any(cat in q for cat in _SPECIFIC_CATEGORY_WORDS):
        return False
    # If we resolved exactly 1 or 2 specific products (e.g. from "Style vs Calista"), not vague
    n = len(resolved_products) if resolved_products else 0
    if n == 1 or n == 2:
        return False
    # No products or many products (generic "product" match) -> vague; ask for clarification
    return True


def _normalize_query_typos(query: str) -> str:
    """Fix common typos so intent/keyword matching still works (e.g. warramty -> warranty)."""
    if not query or not query.strip():
        return query
    q = query
    for pattern, replacement in QUERY_TYPO_NORMALIZATIONS:
        q = re.sub(pattern, replacement, q, flags=re.IGNORECASE)
    return q


def _query_mentions_competitor_brand(query: str) -> bool:
    """True if query mentions a known competitor brand (e.g. Rival Paints, Berger). Used to route compare X and Y -> COMPETITOR."""
    if not query:
        return False
    q = query.lower().strip()
    return any(brand in q for brand in COMPETITOR_BRANDS)


def _query_asks_equivalent(query: str) -> bool:
    """True if query is about equivalent(s) - competitor equivalent of Acme or Acme equivalent of competitor -> use mapping."""
    if not query:
        return False
    q = query.lower().strip()
    # "similar products to X" should stay in internal similar-products flow unless
    # the user clearly asks competitor/market equiacmeai.
    has_competitor_cue = (
        _query_mentions_competitor_brand(q)
        or "competitor" in q
        or LX.MARKET_EQUIVALENT in q
        or "vs market" in q
    )
    has_acme_equivalent_phrase = bool(
        re.search(LX.RE_ACME_EQUIVALENT, q)
    )
    return (
        "equivalent" in q
        or "equivalents" in q
        or "same as" in q
        or ("similar to" in q and (has_competitor_cue or has_acme_equivalent_phrase))
        or "alternative" in q
        or "alternatives" in q
        or "competitor mapping" in q
        or LX.MARKET_EQUIVALENT in q
    )


def _query_requests_internal_similar_products(query: str) -> bool:
    """Internal rough-equivalent ask across our catalog using product master profile."""
    if not query:
        return False
    q = query.lower().strip()
    if not q:
        return False
    if _query_mentions_competitor_brand(q) or "competitor" in q or LX.MARKET_EQUIVALENT in q:
        return False
    # Explicit profile asks should trigger even if "similar/equivalent" words are missing.
    if "same substrate" in q or "same productgrp" in q or "same product group" in q:
        return True
    if not any(
        k in q
        for k in (
            "similar",
            "equivalent",
            "alternative",
            "subbrand",
            "subcategory",
            "category",
            "out of stock",
            "oos",
            "replacement",
            "replace with",
        )
    ):
        return False
    return any(
        p in q
        for p in (
            "similar product",
            "similar products",
            "products similar to",
            "equivalent product",
            "equivalent products",
            "alternative product",
            "alternative products",
            "other subbrand",
            "other subbrands",
            "different subbrand",
            "different subbrands",
            "other category",
            "other categories",
            "different category",
            "different categories",
            "other subcategory",
            "other subcategories",
            "different subcategory",
            "different subcategories",
            "in another subbrand",
            "in another category",
            "in another subcategory",
            "same substrate",
            "same productgrp",
            "same product group",
            "out of stock",
            "oos",
            "replacement",
            "replace with",
            "what should i pitch",
            "what to pitch",
        )
    )


def _extract_compete_with_phrase(query: str) -> Optional[str]:
    """Tail after 'compete with' / 'competing with' (e.g. 'apex ultima' from 'what products compete with apex ultima')."""
    if not query or not str(query).strip():
        return None
    q_low = str(query).strip().lower()[:8192]
    _ct = r"(.{1,2000})"
    _s = r"\s{1,64}"
    patterns = (
        rf"what{_s}products{_s}compete{_s}with{_s}{_ct}",
        rf"which{_s}products{_s}compete{_s}with{_s}{_ct}",
        rf"products{_s}that{_s}compete{_s}with{_s}{_ct}",
        rf"products{_s}compete{_s}with{_s}{_ct}",
        rf"who{_s}competes{_s}with{_s}{_ct}",
        rf"what{_s}competes{_s}with{_s}{_ct}",
        rf"competing{_s}with{_s}{_ct}",
        rf"competes{_s}with{_s}{_ct}",
        rf"compete{_s}with{_s}{_ct}",
        rf"compete{_s}against{_s}{_ct}",
        rf"competing{_s}against{_s}{_ct}",
    )
    for pat in patterns:
        m = re.search(pat, q_low)
        if m:
            tail = m.group(1).strip().rstrip("?.!,;:")
            if len(tail) >= 2:
                return tail
    return None


def _normalize_compare_query(query: str) -> str:
    """Fix common typos so 'ompare X and Y' still triggers compare-two flow."""
    s = (query or "").strip()
    if re.match(r"(?i)^ompare\s{1,12}", s):
        return "c" + s
    if re.match(r"(?i)^mpare\s{1,12}", s):
        return "com" + s
    return s


def _query_compare_two_entities(query: str) -> bool:
    """True if query looks like 'compare X and Y' or 'X vs Y' (two product-like entities)."""
    query = _normalize_compare_query(query or "")
    if not query or len(query.strip()) < 6:
        return False
    q = query.lower().strip()
    # "how is i50 different from i30" — same retrieval need as compare/vs (two SKUs, no literal "and")
    if LX.DIFFERENT_FROM in q or LX.DIFFERENT_THAN in q or LX.DIFFERS_FROM in q:
        return True
    if "compare" in q and (LX.AND_JOIN in q or " vs " in q or LX.VERSUS_SP in q or LX.WITH_SP in q):
        return True
    if (" vs " in q or LX.VERSUS_SP in q) and len(q.split()) >= 3:
        return True
    # "Which is better between E30 and E70" / "difference between A and B" (no literal "compare")
    if LX.BETWEEN_SP in q and LX.AND_JOIN in q and any(
        w in q for w in ("better", "best", "compare", "comparison", "difference", "versus", "which", "or ")
    ):
        return True
    # "Which is better E30 or E70" (two alternatives, no "and")
    if " or " in q and len(q.split()) >= 4 and any(
        w in q for w in ("which", "better", "best", "compare", "difference", "versus", "recommend")
    ):
        return True
    return False


def _extract_compare_pair(query: str) -> List[str]:
    """Extract two entity names from 'compare X and Y' / 'X vs Y'. Returns [X, Y] or []."""
    query = _normalize_compare_query(query or "")
    if not query or not _query_compare_two_entities(query):
        return []
    q = query.strip()[:8192]
    ql = q.lower()
    # "tell me about one X and one Y" / "about one X and one Y … difference between them"
    m_two_one = re.search(
        r"(?i)(?:tell\s+me\s+about\s+|about\s+)?one\s+([^\n?]{1,240}?)\s+and\s+one\s+([^\n?]{1,240}?)(?:\s+and\s+what|\s+and\s+how|\s*[?.!]|$)",
        q,
    )
    if m_two_one:
        left, right = m_two_one.group(1).strip(), m_two_one.group(2).strip()
        if left and right and len(left) > 1 and len(right) > 1:
            return [left, right]
    # "how is i50 different from i30" / "X different from Y"
    for sep_phrase in (LX.DIFFERENT_FROM, LX.DIFFERENT_THAN, LX.DIFFERS_FROM):
        if sep_phrase in ql:
            idx = ql.index(sep_phrase)
            left = q[:idx].strip()
            right = q[idx + len(sep_phrase) :].strip()
            left = re.sub(r"(?i)^(how|what)\s{1,64}(is|are|does)\s{1,64}(the\s{1,64})?", "", left).strip()
            for stop_w in (" which ", " who ", " what ", " when ", " where ", " for ", " with "):
                si = right.lower().find(stop_w)
                if si != -1:
                    right = right[:si].strip()
            for strip in (",", ".", "?", "!", ";"):
                while right.endswith(strip):
                    right = right[:-1].strip()
            if left and right and len(left) >= 1 and len(right) >= 1:
                return [left, right]
            return []
    # "between X and Y" (e.g. which is better between E30 and E70)
    if " between " in ql and " and " in ql:
        bi = ql.index(" between ")
        tail = q[bi + len(" between ") :].strip()
        li = tail.lower().find(" and ")
        if li != -1:
            left = tail[:li].strip().strip(",.;: ")
            right = tail[li + len(" and ") :].strip()
            for stop in (" which ", " what ", " for ", " when ", " ?"):
                si = right.lower().find(stop)
                if si != -1:
                    right = right[:si].strip()
            for strip in (",", ".", "?", "?"):
                if right.endswith(strip):
                    right = right[: -len(strip)].strip()
            if left and right and len(left) > 1 and len(right) > 1:
                return [left, right]
    # "which is better X or Y" / "compare X or Y"
    if " or " in ql and any(w in ql for w in ("which", "better", "best", "compare", "difference", "versus", "recommend")):
        parts = re.split(r"\s{1,64}or\s{1,64}", q, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            left, right = parts[0].strip(), parts[1].strip()
            left = re.sub(
                r"(?i)^(which|what)\s{1,64}(is\s{1,64}|are\s{1,64})?(the\s{1,64})?(better|best)\s{1,64}(product\s{1,64})?(between\s{1,64})?",
                "",
                left,
            ).strip()
            left = re.sub(r"(?i)^(which|what)\s{1,64}product\s{1,64}is\s{1,64}(better|best)\s{1,64}", "", left).strip()
            left = re.sub(r"(?i)^(compare|difference)\s{1,64}", "", left).strip()
            if ("better" in left.lower() or "which" in left.lower()) and len(left.split()) > 1:
                alnum_toks = re.findall(r"[A-Za-z][A-Za-z0-9]{0,63}|\d{1,24}", left)
                if alnum_toks and len(alnum_toks[-1]) <= 12:
                    left = alnum_toks[-1]
            for strip in (",", ".", "?", "?"):
                if right.endswith(strip):
                    right = right[: -len(strip)].strip()
            if left and right and len(left) >= 2 and len(right) >= 2 and len(left.split()) <= 6 and len(right.split()) <= 6:
                return [left, right]
    for sep in (" vs ", " versus "):
        if sep in q.lower():
            idx = q.lower().index(sep)
            left = q[:idx].strip()
            right = q[idx + len(sep) :].strip()
            if left.lower().startswith("compare "):
                left = left[8:].strip()
            for strip in (",", ".", "?", "?"):
                if right.endswith(strip):
                    right = right[: -len(strip)].strip()
            if left and right and len(left) > 1 and len(right) > 1:
                return [left, right]
    # "compare X and Y" — use the *last* " and " so leading "tell me about A and B" is not split on the first conjunction
    if " and " in ql and ("compare" in ql or "difference" in ql or "different" in ql):
        idx = ql.rindex(" and ")
        left = q[:idx].strip()
        right = q[idx + len(" and ") :].strip()
        if left.lower().startswith("compare "):
            left = left[8:].strip()
        if left.lower().startswith("tell me about "):
            left = left[14:].strip()
        if left.lower().startswith("about "):
            left = left[6:].strip()
        for strip in (",", ".", "?", "?"):
            if right.endswith(strip):
                right = right[: -len(strip)].strip()
        if left and right and len(left) > 1 and len(right) > 1:
            return [left, right]
    return []


def _extract_equivalent_of_product(query: str) -> Optional[str]:
    """Extract competitor product name from 'acme equivalent of/for X', 'equivalent of/for X', etc.
    Returns X so we can do product-name-only mapping lookup (Beauty Gold, Ultima, Excel Total, etc.)."""
    if not query or "equivalent" not in query.lower():
        return None
    q = query.strip()
    q_lower = q.lower()
    # "of" and "for" are both common ("acme equivalent for excel total" vs "equivalent of excel total")
    patterns = (
        "what is the acme equivalent for ",
        "what's the acme equivalent for ",
        "what the acme equivalent for ",
        "give me the acme equivalent product of ",
        "give me the acme equivalent of ",
        "the acme equivalent product of ",
        "the acme equivalent product for ",
        "acme equivalent product of ",
        "acme equivalent product for ",
        "acme paints equivalent product of ",
        "acme paints equivalent product for ",
        "acme equivalent for ",
        "equivalent for ",
        "acme equivalent to ",
        "equivalent to ",
        "equivalent of ",
        "acme equivalent of ",
        "our product equivalent of ",
        "product equivalent of ",
        "what is the acme equivalent of ",
        "what is our equivalent of ",
    )
    for pattern in patterns:
        if pattern in q_lower:
            start = q_lower.index(pattern) + len(pattern)
            rest = q[start:].strip()
            for sep in (",", ".", "?", " and ", " vs ", "?"):
                if sep in rest:
                    rest = rest.split(sep)[0].strip()
            if rest and len(rest) > 1:
                return rest
    return None


def _extract_leading_competitor_for_acme_equivalent_question(query: str) -> Optional[str]:
    """Competitor product before the question, e.g. 'DURAFRESH SOLO - which is the acme equivalent?'."""
    if not query or "equivalent" not in query.lower() or "acme" not in query.lower():
        return None
    q = query.strip()[:4096]
    ql = q.lower()
    _gap = r"[\s\S]{0,1200}?"
    if not re.search(
        rf"which{_gap}\bopus\s{{1,12}}equivalent\b|\bopus\s{{1,12}}equivalent\s{{0,8}}\?",
        ql,
    ):
        return None
    # "X - which ..." or "X – which ..." or "X: which ..."
    m = re.match(r"^(.{1,2000}?)\s{0,40}[-–—:]\s{0,40}which\b", q, re.I | re.DOTALL)
    if m:
        cand = m.group(1).strip().rstrip(".,-–— \t")
        if len(cand) > 2 and cand.lower() not in ("what", "which", "tell me"):
            return cand
    return None


def _extract_competitor_from_query(query: str) -> tuple:
    """Extract (competitor_brand, competitor_product_name) for reverse lookup. Returns ('', None) if none found."""
    if not query:
        return ("", None)
    q = query.strip()
    q_lower = q.lower()
    # First: "equivalent of X" / "acme equivalent of X" -> always try product-name-only lookup (X may be "Beauty Gold", "Ultima")
    equivalent_product = _extract_equivalent_of_product(query)
    brand = None
    if _query_mentions_competitor_brand(query):
        for b in COMPETITOR_BRANDS:
            if b in q_lower:
                idx = q_lower.find(b)
                brand = q[idx : idx + len(b)].strip()
                break
    product_name = equivalent_product
    if not product_name and brand:
        for pattern in ("equivalent of ", "acme equivalent of ", "same as ", "similar to ", "alternative to "):
            if pattern in q_lower:
                start = q_lower.index(pattern) + len(pattern)
                rest = q[start:].strip()
                for sep in (",", ".", "?", " and ", " vs "):
                    if sep in rest:
                        rest = rest.split(sep)[0].strip()
                if rest and len(rest) > 2:
                    product_name = rest
                break
        if not product_name and " equivalent" in q_lower:
            idx = q_lower.find(" equivalent")
            before = q[:idx].strip()
            words = before.split()
            for i in range(len(words) - 1, -1, -1):
                w = words[i].strip()
                if brand and w.lower() != brand.lower() and len(w) > 2:
                    product_name = " ".join(words[i:])
                    break
                if not brand and len(w) > 2:
                    product_name = " ".join(words[i:])
                    break
    return (brand or "", product_name or None)


def _query_requests_monetary_prices(query: str) -> bool:
    """True when the user is asking for rupee amounts (MRP/DPL/price/cost), not pack-size listing alone."""
    q = (query or "").lower()[:8192]
    if not q.strip():
        return False
    if any(
        w in q
        for w in (
            "mrp",
            "dpl",
            LX.DEALER_PRICE,
            "retail price",
            "rupee",
            "rupees",
            "₹",
            " inr",
            "inr ",
            "price of",
            "price for",
            "pricing table",
            "cost of",
            "cost for",
            "how much is ",
            "how much does it cost",
            "how much will it cost",
            "how much would it cost",
            "how much per ",
            "rate for",
            "rates for",
            "budget",
            "affordable",
            "cost-effective",
        )
    ):
        return True
    if LX.HOW_MUCH in q and "cost" in q:
        return True
    if LX.HOW_MUCH in q and re.search(r"\bhow much does\b", q):
        return True
    if re.search(r"\b\d{1,6}\s{0,8}k\b", q):
        return True
    return False


def _query_needs_pricing_for_pack_sizes(query: str) -> bool:
    """Pack-size / availability is read from DPL/MRP tables (a priced column = SKU listed for that pack)."""
    q = (query or "").strip().lower()[:8192]
    if not q:
        return False
    if any(
        p in q
        for p in (
            "pack size",
            "pack sizes",
            "packing size",
            "which pack",
            "what pack",
            "which packs",
            "what packs",
            "sizes does",
            "sizes do ",
            "comes in",
            "sold in",
            "listed pack",
        )
    ):
        return True
    has_volume = bool(
        re.search(
            r"\b\d{1,12}(?:\.\d{1,6})?\s{0,20}(?:ml|milliliters?|millilitres?|l|ltr|litres?|liters?|kg)\b",
            q,
            re.I,
        )
    )
    if not has_volume:
        return False
    if "pack" in q or "size" in q or "sizes" in q:
        return True
    if any(p in q for p in ("available", "availability", "comes")):
        return True
    if re.search(r"\b(is|are|do|does)\b", q):
        return True
    return False


def detect_intents_rule(query: str) -> List[str]:
    """Rule-based quick classifier; returns intents ordered by priority."""
    q = _normalize_query_typos(query).lower().strip()
    matched = set()
    for intent, keywords in INTENT_KEYWORDS.items():
        if intent == "GENERAL":
            continue
        for kw in keywords:
            if kw in q:
                matched.add(intent)
                break
    # Rewards domain: any permutation of loyalty/contractor/dealer/benefit/points/token words.
    if "REWARDS" not in matched:
        try:
            from backend.app.query_signals import query_mentions_rewards_domain

            if query_mentions_rewards_domain(q):
                matched.add("REWARDS")
        except Exception:
            pass
    # Don't add SHADES_BASES when query is clearly about rewards (e.g. "rewards for Style Color Smart")
    if "REWARDS" in matched and "SHADES_BASES" in matched:
        if not any(w in q for w in ["shade", "shades", "base", "bases", "tint", "tinting"]):
            matched.discard("SHADES_BASES")
    # Pitch/sales asks are not shade/base lookups (e.g. "pitch color smart to a dealer").
    if "PITCH" in matched and "SHADES_BASES" in matched:
        if not any(w in q for w in ["shade", "shades", "base", "bases", "colours", "colors", "tint", "tinting"]):
            matched.discard("SHADES_BASES")
    # "Application process" / "how to apply" = product info (PIS), not warranty (claim process). Prefer PRODUCT_INFO over WARRANTY.
    if "WARRANTY" in matched and (LX.APPLICATION_PROCESS in q or ("application" in q and "process" in q and "claim" not in q and "exclusion" not in q)):
        matched.discard("WARRANTY")
    # Benefits, features, surface prep, technical specs, application — PIS first; drop WARRANTY unless user asked warranty/guarantee.
    if "WARRANTY" in matched and _wants_pis_first(q):
        matched.discard("WARRANTY")
    # SRI/VOC/cert-style lab questions — not warranty retrieval even if query was augmented with "warranty".
    if _query_asks_cert_lab_technical(q) and not _explicit_warranty_ask(q):
        matched.discard("WARRANTY")
        matched.add("CERTIFICATION")
        # Lab/cert metrics are not dealer price questions — avoid inheriting PRICING from the prior turn.
        if not _query_requests_monetary_prices(q):
            matched.discard("PRICING")
    # "Warranty scope", "replacement costs" (in warranty doc) = WARRANTY only; do not add PRICING (product price/cost).
    if "PRICING" in matched and "WARRANTY" in matched:
        warranty_scope_phrases = (
            LX.WARRANTY_SCOPE,
            "replacement cost",
            "scope and replacement",
            LX.WARRANTY_PARAMETER,
            LX.CLAIM_PROCEDURE,
            "warranty exclusion",
        )
        if ("warranty" in q or "guarantee" in q) and any(p in q for p in warranty_scope_phrases):
            matched.discard("PRICING")
    # Shades + competitor shades: keep SHADES_BASES only (comparison doc has shades; no need comparison intent)
    comparison_set = {"WARRANTY_COMPARISON", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON"}
    if "SHADES_BASES" in matched and (matched & comparison_set):
        if "shades for" in q or ("shades" in q and "competitor" in q and "shade" in q):
            matched -= comparison_set
    # "Acme equivalent of X" / "our product equivalent of X" = always COMPETITOR_COMPARISON (use mapping)
    if _query_asks_equivalent(q) or any(
        p in q for p in ("acme equivalent of", "our product equivalent of", "product equivalent of", LX.EQUIVALENT_OF)
    ):
        matched.add("COMPETITOR_COMPARISON")
    # "Who are its competition" / "who are the competitors" / "list competitors" = ask for competitor NAMES only -> COMPETITOR_COMPARISON
    # Do not treat as warranty or internal comparison.
    _competitor_list_phrases = (
        "who are its competition", "who are the competitors", "who are their competitors",
        "who are their competition", "who are their competition in the market", "competition in the market",
        "list competitors", "name the competitors", "name competitors", "list the competitors",
        "what are the competitors", "who is the competition", "who is its competition",
        "its competition", "their competition", "market competition who", "competition in market",
        "what products compete", "products compete with", "what competes with", "who competes with",
    )
    if any(p in q for p in _competitor_list_phrases) and "COMPETITOR_COMPARISON" in matched:
        matched = (matched - comparison_set) | {"COMPETITOR_COMPARISON"}
    # "What products compete with X?" should be competitor-only (not GENERAL / product range + comparison collapse to INTERNAL)
    if any(p in q for p in (LX.COMPETE_WITH, LX.COMPETES_WITH, LX.COMPETING_WITH, LX.COMPETE_AGAINST)):
        matched.add("COMPETITOR_COMPARISON")
        if not _query_compare_two_entities(q):
            matched = (matched - comparison_set) | {"COMPETITOR_COMPARISON"}
    if _query_needs_pricing_for_pack_sizes(q):
        matched.add("PRICING")
    if not matched:
        matched.add("GENERAL")
    # Usage / directions follow-ups often lack "apply" keywords — route to PIS, not generic WARRANTY/GENERAL.
    from backend.app.query_signals import query_asks_usage_or_application_instructions

    if query_asks_usage_or_application_instructions(q):
        matched.add("PRODUCT_INFO")
        if matched == {"GENERAL"} or (len(matched) == 1 and "GENERAL" in matched):
            matched.discard("GENERAL")
    # True/false eval rows are often declarative facts ("X offers Y", "X has Y"),
    # so route PIS-style factual assertions to structured product data even without a question word.
    if _structured_fact_types_for_query(q) and not (matched & {"WARRANTY", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "WARRANTY_COMPARISON"}):
        matched.add("PRODUCT_INFO")
        matched.discard("GENERAL")
    # Fill-in-the-blank training prompts: infer intent from surrounding text (blanks already stripped for routing).
    try:
        from backend.app.kb.eval_query_resolver import is_fill_in_blank_query

        if is_fill_in_blank_query(query or "") or re.search(r"_{2,}", (query or "")):
            qfib = q
            if any(p in qfib for p in ("competes with", "compete with", "competitor", "equivalent")):
                matched.add("COMPETITOR_COMPARISON")
                matched.discard("GENERAL")
            if "mrp" in qfib or "dpl" in qfib or "price" in qfib:
                matched.add("PRICING")
            if "warranty" in qfib or "guarantee" in qfib:
                matched.add("WARRANTY")
            if any(p in qfib for p in ("which product", "which is the", "which of these", "konsa product", "kaun sa")):
                matched.add("PRODUCT_INFO")
                if "warranty" in qfib:
                    matched.add("WARRANTY")
            if any(p in qfib for p in ("scrub", "washability", "coverage", "shades", "primer", "production plant")):
                matched.add("PRODUCT_INFO")
    except Exception:
        pass
    # Declarative comparison statements (true/false eval).
    if any(p in q for p in ("compared to", "smaller than", "larger than", "superior", "direct competitor")):
        matched.add("INTERNAL_COMPARISON")
        matched.add("PRODUCT_INFO")
        if "competitor" in q or "competes" in q:
            matched.add("COMPETITOR_COMPARISON")
        matched.discard("GENERAL")
    # "Compare A and B" / vs: fetch flipbook + mapping + internal PIS + warranty comparison together (do not pick only INTERNAL).
    compare_two_entities = _query_compare_two_entities(q)
    comparison_intents = comparison_set
    if compare_two_entities:
        matched |= comparison_set
    # At most one comparison subtype when NOT a generic two-entity compare.
    if len(matched & comparison_intents) > 1 and not compare_two_entities:
        if _query_asks_equivalent(q):
            matched = (matched - comparison_intents) | {"COMPETITOR_COMPARISON"}
        elif _query_mentions_competitor_brand(q) and any(c in q for c in ("compare", "vs", "versus", "and", "with", "against")):
            matched = (matched - comparison_intents) | {"COMPETITOR_COMPARISON"}
        else:
            for c in ("WARRANTY_COMPARISON", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON"):
                if c in matched:
                    matched = (matched - comparison_intents) | {c}
                    break
    ordered = [i for i in INTENT_PRIORITY if i in matched]
    if not ordered:
        ordered = ["GENERAL"]
    # When both PRODUCT_INFO and WARRANTY matched, prefer PRODUCT_INFO first for PIS-style questions
    if "PRODUCT_INFO" in ordered and "WARRANTY" in ordered and (
        LX.APPLICATION_PROCESS in q
        or ("application" in q and LX.HOW_TO_APPLY in q)
        or _wants_pis_first(q)
    ):
        ordered = ["PRODUCT_INFO"] + [i for i in ordered if i != "PRODUCT_INFO"]
    # "How much" can mean price (rupees) or quantity (liters/coverage). Only add PRODUCT_INFO when query
    # suggests quantity (paint/room/coverage/etc.) so we don't run extra RAG for every "how much does it cost".
    _quantity_signals = (
        "paint", "required", "room", "liter", "litre", "coverage", "area",
        "sq ft", "sqft", "sq.ft", "sq. ft", "square feet", "square foot", "feet room",
        "interior wall", "interior walls", "wall area",
    )
    _quantity_hint = any(s in q for s in _quantity_signals) or bool(re.search(r"\bneed\b", q))
    if "PRICING" in matched and LX.HOW_MUCH in q and _quantity_hint:
        matched.add("PRODUCT_INFO")
        ordered = [i for i in INTENT_PRIORITY if i in matched]
        if ordered and ordered[0] == "PRICING":
            ordered = ["PRODUCT_INFO"] + [i for i in ordered if i != "PRODUCT_INFO"]
    # Quantity/coverage ("how much paint for 100 sq ft") is not a dealer price request — drop PRICING so PIS/RAG dominates context
    requests_monetary = _query_requests_monetary_prices(q)
    if "PRICING" in matched and _quantity_hint and not requests_monetary and not _query_needs_pricing_for_pack_sizes(q):
        matched.discard("PRICING")
        ordered = [i for i in INTENT_PRIORITY if i in matched]
        if not ordered:
            ordered = ["GENERAL"]
    # When user asks for comparison output format (table, structured, headers, bullets), prefer INTERNAL_COMPARISON first
    # so we retrieve PIS for both products and use comparison instructions instead of warranty/product_info.
    comparison_format_cues = (
        "structured comparison", "comparison table", "in a table", "tabular", "table format",
        "headers", "bullets", "with headers", "with table", "comparison with headers",
    )
    q_for_cue = q.lower()
    if compare_two_entities:
        # detect_intents_rule runs before product resolution — prefer PIS/internal when no competitor brand.
        if not _query_mentions_competitor_brand(q):
            comp_order = ["INTERNAL_COMPARISON", "PRODUCT_INFO", "WARRANTY_COMPARISON"]
        else:
            comp_order = ["COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "WARRANTY_COMPARISON"]
        ordered = comp_order + [i for i in ordered if i not in comparison_set]
    elif "INTERNAL_COMPARISON" in ordered and any(c in q_for_cue for c in comparison_format_cues):
        ordered = ["INTERNAL_COMPARISON"] + [i for i in ordered if i != "INTERNAL_COMPARISON"]
    # Bare GENERAL with PIS/technical cues or Prime-style codes (I10 / I30) — promote PRODUCT_INFO first
    if len(ordered) >= 1 and ordered[0] == "GENERAL":
        if _wants_pis_first(q) or re.search(r"\bi\s{0,4}-?\s{0,4}(10|20|30|40|50|60|70|80|90)\b", q):
            ordered = ["PRODUCT_INFO"] + [i for i in ordered if i != "PRODUCT_INFO"]
    if "PITCH" in ordered:
        ordered = ["PITCH"] + [i for i in ordered if i != "PITCH"]
    return ordered


def _pricing_type_from_query(query: str) -> Optional[str]:
    """Return 'MRP', 'DPL', or None (both) based on query."""
    q = query.lower()
    # Treat 'dlp' as typo for 'dpl'
    q = re.sub(r"(?<![a-z0-9])dlp(?![a-z0-9])", "dpl", q)
    if "both" in q or ("dpl" in q and "mrp" in q) or ("mrp" in q and "dpl" in q):
        return None
    if any(w in q for w in ["mrp", "m.r.p", "retail price", "market price"]):
        return "MRP"
    if any(w in q for w in ["dpl", LX.DEALER_PRICE, "dealer price list", "dealer list price"]):
        return "DPL"
    return None  # both


def _ids_for_product(
    product: Optional[Any],
    name_to_ids: Dict[str, List[str]],
) -> List[str]:
    """Return all baseproduct_ids for this product (same name can have multiple IDs in data)."""
    if not product:
        return []
    pid = getattr(product, "baseproduct_id", None) or (product.get("baseproduct_id") if isinstance(product, dict) else None)
    pname = getattr(product, "product_name", None) or (product.get("product_name") if isinstance(product, dict) else None)
    if not pid:
        return []
    if not name_to_ids or not pname:
        return [str(pid)]
    ids = name_to_ids.get(pname, [str(pid)])
    return ids if ids else [str(pid)]


def _merge_json_rows_for_ids(
    ids: List[str],
    getter_fn: Any,
    **getter_kw: Any,
) -> List[Dict[str, Any]]:
    """Call getter_fn(baseproduct_id=id, **getter_kw) for each id and merge row lists."""
    out: List[Dict[str, Any]] = []
    for product_id in ids:
        out.extend(getter_fn(baseproduct_id=product_id, **getter_kw) or [])
    return out


def _fetch_shades_bases_json(
    json_store: Any,
    *,
    ids: List[str],
    pid: Optional[str],
    pname: Optional[str],
    user_query: str,
) -> Dict[str, Any]:
    """Populate json_results for SHADES_BASES: PIS facts, CSM summary, and shade-name lookup."""
    out: Dict[str, Any] = {}
    if is_colorant_formulation_query(user_query or ""):
        out["colorant_tinting_redirect"] = True
        return out

    out[f"shades_bases_{pid or 'all'}"] = _merge_json_rows_for_ids(ids, json_store.get_shades_bases)
    fact_types = _structured_fact_types_for_query(user_query or "") or ["shades", "bases"]
    fact_rows: List[Dict[str, Any]] = []
    for product_id in ids:
        fact_rows.extend(
            json_store.get_product_structured_facts(
                baseproduct_id=product_id,
                product_name=pname,
                fact_types=fact_types,
            )
            or []
        )
    if fact_rows:
        out[f"structured_facts_{pid or 'all'}"] = fact_rows

    shade_name = extract_shade_name_from_query(user_query or "")
    collection_filter = extract_collection_filter_from_query(user_query or "")
    if shade_name:
        shade_rows = lookup_shades_by_name(
            shade_name,
            product_codes=ids,
            product_name=pname,
        )
        out[f"shade_lookup_{pid or 'all'}"] = build_shade_lookup_result(
            shade_name,
            shade_rows,
            collection_filter=collection_filter,
        )

    q_lower = (user_query or "").lower()
    asks_shades = any(w in q_lower for w in ("shade", "shades", "collection", "colour", "color"))
    asks_bases_only = ("base" in q_lower or "bases" in q_lower) and not asks_shades
    if not asks_bases_only:
        _list_req = user_asks_for_shade_list(user_query or "")
        _overview_req = user_asks_for_shade_overview(user_query or "")
        _csm = get_merged_shade_summary(product_codes=ids, product_name=pname)
        if collection_filter and _csm.get("found"):
            _csm = filter_shade_summary_by_collection(_csm, collection_filter)
        if _csm.get("found"):
            _csm["list_requested"] = _list_req
            _csm["overview_requested"] = _overview_req
            if collection_filter:
                _csm["collection_filter"] = collection_filter
            out[f"collection_shades_{pid or 'all'}"] = _csm
    return out


# Intents where we fetch JSON (and optionally RAG) per product; parallelize when multiple products.
_PARALLEL_PER_PRODUCT_INTENTS = frozenset({
    "PRICING", "REWARDS", "SHADES_BASES", "INTERNAL_COMPARISON",
    "COMPETITOR_COMPARISON", "WARRANTY_COMPARISON",
})


def _build_rag_search_query(
    user_query: str,
    intent: str,
    resolved_products: Optional[List[Any]] = None,
) -> str:
    """Retrieval-only query enrichment (usage directions, loyalty program, resolved SKU names)."""
    from backend.app.query_signals import (
        enrich_rag_query,
        query_asks_loyalty_program,
        query_asks_usage_or_application_instructions,
    )

    usage = intent in ("PRODUCT_INFO", "PIS") or query_asks_usage_or_application_instructions(user_query or "")
    loyalty = intent == "REWARDS" and query_asks_loyalty_program(user_query or "")
    return enrich_rag_query(
        user_query or "",
        resolved_products=resolved_products,
        usage_context=usage,
        loyalty_context=loyalty,
    )


def _fetch_loyalty_program_rag(
    rag: Any,
    user_query: str,
    *,
    top_k: int = 18,
) -> List[Any]:
    """RAG for loyalty program collateral (Colour Stars etc.) — often indexed as pis PDFs, not reward doc_type."""
    from backend.app.query_signals import filter_loyalty_program_chunks, query_asks_loyalty_program

    if not query_asks_loyalty_program(user_query or ""):
        return []
    rag_q = _build_rag_search_query(user_query, "REWARDS", resolved_products=None)
    try:
        # No doc_type filter: loyalty PDFs may be stored as document_type=pis.
        chunks = rag.retrieve(query=rag_q, intent="GENERAL", baseproduct_id=None, product_name=None, top_k=top_k)
        return filter_loyalty_program_chunks(list(chunks or []))
    except Exception as e:
        import logging

        logging.getLogger(__name__).warning("RAG loyalty program retrieve skipped: %s", e)
        return []


def _fetch_one_product_intent(
    intent: str,
    product: Optional[ResolvedProduct],
    json_store: Any,
    rag: Any,
    user_query: str,
    pricing_type: Optional[str],
    rewards_category: Optional[str],
    comparison_rag_done: bool,
    name_to_ids: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Any]]:
    """Fetch JSON and optional RAG for one product for a given intent. Returns (plan_entries, json_results, rag_chunks).
    When name_to_ids is provided, merges rows from all baseproduct_ids for the same product name."""
    import logging
    log = logging.getLogger(__name__)
    pid = product.baseproduct_id if product else None
    pname = getattr(product, "product_name", None) if product else None
    plan: List[Dict[str, Any]] = []
    json_results: Dict[str, Any] = {}
    rag_chunks: List[Any] = []
    ids = _ids_for_product(product, name_to_ids or {})

    if intent == "PRICING":
        plan.append({
            "intent": "PRICING",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
            "filters": {"pricing_type": pricing_type},
        })
        if pricing_type is None:
            rows_dpl = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="DPL")
            rows_mrp = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="MRP")
            json_results[f"pricing_dpl_{pid or 'all'}"] = rows_dpl
            json_results[f"pricing_mrp_{pid or 'all'}"] = rows_mrp
        else:
            rows = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type=pricing_type)
            json_results[f"pricing_{pid or 'all'}"] = rows

    elif intent == "REWARDS":
        plan.append({
            "intent": "REWARDS",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
            "category": rewards_category,
        })
        if rewards_category:
            rows = json_store.get_rewards(baseproduct_id=None, category=rewards_category) or []
        else:
            rows = []
            for product_id in ids:
                rows.extend(json_store.get_rewards(baseproduct_id=product_id, category=rewards_category) or [])
        key = f"rewards_{pid or 'all'}" if not rewards_category else "rewards_interior_economy"
        json_results[key] = rows

    elif intent == "SHADES_BASES":
        plan.append({
            "intent": "SHADES_BASES",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
        })
        json_results.update(
            _fetch_shades_bases_json(
                json_store,
                ids=ids,
                pid=pid,
                pname=pname,
                user_query=user_query or "",
            )
        )

    elif intent == "INTERNAL_COMPARISON":
        plan.append({
            "intent": "INTERNAL_COMPARISON",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
            "keys": ["internal_comparison"],
        })
        rows = _merge_json_rows_for_ids(ids, json_store.get_internal_comparison)
        json_results[f"internal_comparison_{pid or 'all'}"] = rows

    elif intent == "COMPETITOR_COMPARISON":
        plan.append({
            "intent": "COMPETITOR_COMPARISON",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
            "keys": ["competitor_mapping", "competitor_comparison"],
        })
        comp_map, comp_comp = [], []
        for product_id in ids:
            comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
            comp_comp.extend(json_store.get_competitor_comparison(product_id, pname) or [])
        json_results[f"competitor_mapping_{pid or 'all'}"] = comp_map
        json_results[f"competitor_comparison_{pid or 'all'}"] = comp_comp

    elif intent == "WARRANTY_COMPARISON":
        plan.append({
            "intent": "WARRANTY_COMPARISON",
            "source": "JSON",
            "product_id": pid,
            "product_name": pname,
            "keys": ["warranty_comparison", "competitor_mapping"],
        })
        warr, comp_map = [], []
        for product_id in ids:
            warr.extend(json_store.get_warranty_comparison(baseproduct_id=product_id, product_name=pname) or [])
            comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
        json_results[f"warranty_comparison_{pid or 'all'}"] = warr
        json_results[f"competitor_mapping_{pid or 'all'}"] = comp_map
        if not comparison_rag_done:
            try:
                more_chunks = rag.retrieve(
                    query=user_query,
                    intent="WARRANTY_COMPARISON",
                    baseproduct_id=pid,
                    product_name=pname,
                    top_k=16,
                )
                rag_chunks.extend(more_chunks)
            except Exception as e:
                log.warning("RAG WARRANTY_COMPARISON retrieve skipped: %s", e)

    elif intent in ("PRODUCT_INFO", "PIS"):
        fact_types = _structured_fact_types_for_query(user_query or "")
        if fact_types:
            plan.append({
                "intent": intent,
                "source": "JSON",
                "product_id": pid,
                "product_name": pname,
                "keys": ["structured_facts"],
                "fact_types": fact_types,
            })
            fact_rows = []
            for product_id in ids:
                fact_rows.extend(
                    json_store.get_product_structured_facts(
                        baseproduct_id=product_id,
                        product_name=pname,
                        fact_types=fact_types,
                    )
                    or []
                )
            json_results[f"structured_facts_{pid or 'all'}"] = fact_rows

    return (plan, json_results, rag_chunks)


def _dedupe_rag_chunks_preserve_order(chunks: List[Any]) -> List[Any]:
    """Drop duplicate chunks (same chunk_id or same file+page+text prefix)."""
    seen: set = set()
    out: List[Any] = []
    for c in chunks or []:
        cid = str(getattr(c, "chunk_id", None) or "").strip()
        if cid:
            key = ("id", cid)
        else:
            fn = str(getattr(c, "file_name", None) or "")
            ps = getattr(c, "page_start", None) or getattr(c, "page_number", None)
            tx = (getattr(c, "text", None) or "")[:80]
            key = ("fp", fn, ps, tx)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _product_ids_from_brochure_chunks(chunks: List[Any], limit: int = 5) -> List[str]:
    """Collect baseproduct_id / product_id from top-scoring brochure chunks (for follow-up PIS/warranty retrieval)."""
    scored = sorted(
        chunks or [],
        key=lambda x: -float(getattr(x, "score", 0) or 0),
    )
    seen: set = set()
    out: List[str] = []
    for c in scored:
        payload = getattr(c, "payload", None) or {}
        pid = str(payload.get("baseproduct_id") or payload.get("product_id") or "").strip()
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
        if len(out) >= limit:
            break
    return out


def _needs_brochure_first_advisory(
    user_query: str,
    products_deduped: List[Any],
    intents: List[str],
) -> bool:
    """True when query looks like environmental/advisory scenario and product is unspecified or very broad."""
    if not user_query or not intents:
        return False
    if not any(i in intents for i in ("GENERAL", "PRODUCT_INFO", "PIS", "WARRANTY")):
        return False
    ql = user_query.lower()
    scenario_markers = (
        "coastal", "humidity", "humid", "monsoon", "fungal", "fungus", "damp",
        "seepage", "salt air", "salt spray", "which product", "best product", "best paint",
        "suitable", "right choice", "recommend", "right product", "which paint",
        "home renovation", "exterior and interior", "interior and exterior",
        "premium quality", "peeling", "discoloration", "waterproof", "anti-fungal",
        "anti fungal", "high humidity", "climate", "moisture",
    )
    if not any(m in ql for m in scenario_markers):
        return False
    n = len(products_deduped or [])
    if n == 0:
        return True
    if n > 6:
        return True
    return False


def _run_brochure_first_advisory_retrieval(
    user_query: str,
    intents: List[str],
    rag: Any,
    catalog: Any,
) -> List[RAGChunk]:
    """Brochure chunks for range overview + targeted PIS/warranty for products implied by top brochure hits."""
    import logging

    log = logging.getLogger(__name__)
    out: List[RAGChunk] = []
    try:
        brochure_chunks = rag.retrieve(
            query=user_query,
            intent="BROCHURE",
            baseproduct_id=None,
            product_name=None,
            top_k=14,
        )
    except Exception as e:
        log.warning("BROCHURE-first retrieve skipped: %s", e)
        return out
    nonempty_b = [c for c in (brochure_chunks or []) if (getattr(c, "text", None) or "").strip()]
    out.extend(nonempty_b[:6])
    ids = _product_ids_from_brochure_chunks(nonempty_b, limit=5)
    by_id = getattr(catalog, "_by_id", {}) or {}
    for pid in ids:
        ent = by_id.get(pid) if isinstance(by_id, dict) else None
        pname = ""
        if isinstance(ent, dict):
            pname = (ent.get("baseProductName") or ent.get("product_name") or "").strip()
        rq = ((user_query or "").strip() + " " + pname).strip()
        if any(i in intents for i in ("PRODUCT_INFO", "PIS", "GENERAL")):
            try:
                out.extend(
                    rag.retrieve(
                        query=rq,
                        intent="PIS",
                        baseproduct_id=pid,
                        product_name=pname or None,
                        top_k=7,
                    )
                    or []
                )
            except Exception as e:
                log.debug("BROCHURE-first PIS retrieve for %s: %s", pid, e)
        if "WARRANTY" in intents:
            try:
                out.extend(
                    rag.retrieve(
                        query=rq,
                        intent="WARRANTY",
                        baseproduct_id=pid,
                        product_name=pname or None,
                        top_k=5,
                    )
                    or []
                )
            except Exception as e:
                log.debug("BROCHURE-first WARRANTY retrieve for %s: %s", pid, e)
    return _dedupe_rag_chunks_preserve_order(out)


def route(
    user_query: str,
    state: ConversationState,
    intent_override: Optional[List[str]] = None,
    pre_resolved_products: Optional[List[Any]] = None,
    original_user_query: Optional[str] = None,
) -> Tuple[ConversationState, Dict[str, Any]]:
    """
    Resolve products, detect intents (or use intent_override), run retrievers, and fill state.
    When intent_override is provided (e.g. from LLM refinement), use it instead of keyword detection.
    When pre_resolved_products is provided, skip product resolution (caller ran it in parallel).
    original_user_query: if set, used only for generic paint-quantity detection (user did not name a product);
      user_query may be a merged follow-up string while this stays the raw latest user message.
    Returns (updated_state, resolved) where resolved has retrieval_plan, json_results, rag_chunks,
    and metadata for composer.
    """
    catalog = get_product_catalog()
    json_store = get_json_store()
    rag = get_rag_retriever()

    # FIB eval rows: strip blank underscores so aliases and intents match (keep raw query in resolved output).
    _raw_user_query = user_query
    try:
        from backend.app.kb.eval_query_resolver import is_fill_in_blank_query, normalize_eval_query

        if is_fill_in_blank_query(user_query or ""):
            user_query = normalize_eval_query(user_query or "")
    except Exception:
        pass

    # Simple greetings: skip retrieval and return immediately with GREETING intent
    if _is_greeting_only(user_query):
        state.detected_intents = ["GREETING"]
        state.last_intent = "GREETING"
        state.last_query_type = "GREETING"
        state.retrieval_plan = []
        state.json_results = {}
        state.rag_chunks = []
        resolved = {
            "intents": ["GREETING"],
            "resolved_products": [],
            "retrieval_plan": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        return state, resolved

    # "Who are you?" / "Who am I?" / identity or meta: fixed intro, skip RAG so we don't mix in previous product context
    if _is_identity_or_meta_query(user_query):
        state.detected_intents = ["IDENTITY"]
        state.last_intent = "IDENTITY"
        state.last_query_type = "IDENTITY"
        state.retrieval_plan = []
        state.json_results = {}
        state.rag_chunks = []
        resolved = {
            "intents": ["IDENTITY"],
            "resolved_products": [],
            "retrieval_plan": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        return state, resolved

    # Contact/office/reach questions (how to reach Acme office, etc.) — out of scope, return Oops
    if _is_contact_or_office_query(user_query):
        state.detected_intents = ["OUT_OF_SCOPE"]
        state.last_intent = "OUT_OF_SCOPE"
        state.last_query_type = "OUT_OF_SCOPE"
        state.retrieval_plan = []
        state.json_results = {}
        state.rag_chunks = []
        resolved = {
            "intents": ["OUT_OF_SCOPE"],
            "resolved_products": [],
            "retrieval_plan": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        return state, resolved

    # Tax / generic finance — out of product-assistant scope (UAT: no tax advice)
    if _is_tax_or_financial_out_of_scope(user_query):
        state.detected_intents = ["OUT_OF_SCOPE"]
        state.last_intent = "OUT_OF_SCOPE"
        state.last_query_type = "OUT_OF_SCOPE"
        state.retrieval_plan = []
        state.json_results = {}
        state.rag_chunks = []
        resolved = {
            "intents": ["OUT_OF_SCOPE"],
            "resolved_products": [],
            "retrieval_plan": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        return state, resolved

    try:
        from backend.app.query_signals import query_asks_official_document_portal

        doc_portal = query_asks_official_document_portal(user_query)
        if doc_portal:
            state.detected_intents = ["DOCUMENT_PORTAL"]
            state.last_intent = "DOCUMENT_PORTAL"
            state.last_query_type = "DOCUMENT_PORTAL"
            state.retrieval_plan = []
            state.json_results = {}
            state.rag_chunks = []
            resolved = {
                "intents": ["DOCUMENT_PORTAL"],
                "document_portal_kind": doc_portal,
                "resolved_products": [],
                "retrieval_plan": [],
                "json_results": {},
                "rag_chunks": [],
                "hierarchy_data": None,
            }
            return state, resolved
    except Exception:
        pass

    # Resolve ALL relevant products first
    # When pre_resolved_products provided, skip resolution (caller ran in parallel with intent refinement).
    if pre_resolved_products is not None:
        resolved_products = list(pre_resolved_products) if pre_resolved_products else []
    else:
        resolved_products = catalog.resolve_all_relevant_products(user_query, state)
    state.resolved_products = resolved_products
    if resolved_products:
        # Store catalog baseproduct_id so follow-ups use canonical IDs; names resolved when building context/effective_query
        state.last_products = [
            p.baseproduct_id for p in resolved_products if getattr(p, "baseproduct_id", None)
        ][:8]
        if not state.last_products:
            state.last_products = [getattr(p, "product_name", None) or str(p) for p in resolved_products][:8]

    # Intent detection (use expanded query for short follow-ups so we inherit last intent)
    # When intent_override is provided (e.g. from LLM + conversation history), use it instead of keywords.
    intent_query = _query_for_intent_detection(user_query, getattr(state, "last_intent", None))
    if intent_override:
        intents = [i for i in intent_override if i]
        if not intents:
            intents = detect_intents_rule(intent_query)
    else:
        # Use stripped query (without "For Product: " prefix) for intent so product names don't trigger wrong intents
        # e.g. "For NEO FLOOR SHADE: who are their competition" -> intent from "who are their competition" -> COMPETITOR not SHADES_BASES
        stripped_for_intent = _strip_product_scope_prefix(intent_query)
        intents = detect_intents_rule(stripped_for_intent if stripped_for_intent != intent_query else intent_query)
    # "Acme equivalent for/of/to [competitor product]" must use competitor mapping. LLM intent refinement
    # often returns INTERNAL_COMPARISON and drops COMPETITOR_COMPARISON, so mapping lookup never runs.
    _equiv_q = (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").strip()
    _equiv_prod = _extract_equivalent_of_product(
        _equiv_q
    ) or _extract_leading_competitor_for_acme_equivalent_question(_equiv_q)
    # If the user asks for "Acme equivalent" as a follow-up and we have pending competitor terms
    # from session memory (e.g. Weathercoat range), force COMPETITOR_COMPARISON even if the competitor
    # product isn't re-stated in this turn.
    _pending_comp = (getattr(state, "session_memory", None) or {}).get("pending_competitor_terms")
    if (
        isinstance(_pending_comp, list)
        and _pending_comp
        and re.search(LX.RE_ACME_EQUIVALENT, _equiv_q.lower())
        and "COMPETITOR_COMPARISON" not in intents
    ):
        intents = ["COMPETITOR_COMPARISON"] + [i for i in intents if i != "COMPETITOR_COMPARISON"]
    if _equiv_prod and re.search(
        LX.RE_ACME_EQUIVALENT,
        _equiv_q.lower(),
    ):
        intents = ["COMPETITOR_COMPARISON"] + [i for i in intents if i != "COMPETITOR_COMPARISON"]
    # "What products compete with Weathercoat?" — LLM refinement often picks GENERAL/INTERNAL; force competitor path.
    _cq_comp = (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").lower()
    if any(
        p in _cq_comp
        for p in (
            LX.COMPETE_WITH,
            LX.COMPETES_WITH,
            LX.COMPETING_WITH,
            LX.COMPETE_AGAINST,
            LX.COMPETING_AGAINST,
        )
    ) and not _query_compare_two_entities(
        (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").strip()
    ):
        intents = ["COMPETITOR_COMPARISON"] + [i for i in intents if i != "COMPETITOR_COMPARISON"]
    # Compare A and B: always retrieve flipbook + internal + warranty (intent refinement often drops COMPETITOR).
    _cq_cmp = (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").strip()
    if _query_compare_two_entities(_cq_cmp):
        _cmp3s = frozenset({"WARRANTY_COMPARISON", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "PRODUCT_INFO"})
        if _compare_two_is_internal_acme_only(user_query or "", resolved_products):
            intents = [
                "INTERNAL_COMPARISON",
                "PRODUCT_INFO",
                "WARRANTY_COMPARISON",
            ] + [i for i in intents if i not in _cmp3s]
        else:
            intents = [
                "COMPETITOR_COMPARISON",
                "INTERNAL_COMPARISON",
                "WARRANTY_COMPARISON",
            ] + [i for i in intents if i not in _cmp3s]
    state.detected_intents = intents
    if intents:
        state.last_intent = intents[0]
        state.last_query_type = intents[0]

    # Vague "which product is better?" / "what's the best?" with no category or specific products → ask for clarification first
    if _is_vague_recommendation(user_query, resolved_products):
        state.detected_intents = ["VAGUE_RECOMMENDATION"]
        state.last_intent = "VAGUE_RECOMMENDATION"
        state.last_query_type = "VAGUE_RECOMMENDATION"
        state.retrieval_plan = []
        state.json_results = {}
        state.rag_chunks = []
        resolved = {
            "intents": ["VAGUE_RECOMMENDATION"],
            "resolved_products": [],
            "retrieval_plan": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        return state, resolved

    # Broad general questions (e.g. "tell me about metallic coat") → leading disambiguation before RAG
    try:
        from backend.app.query_signals import build_general_topic_clarification

        _gtc_q = (_strip_product_scope_prefix(user_query or "") or user_query or "").strip()
        general_topic_clarification = build_general_topic_clarification(
            _gtc_q, resolved_products, catalog
        )
        if general_topic_clarification:
            state.detected_intents = ["GENERAL_CLARIFICATION"]
            state.last_intent = "GENERAL_CLARIFICATION"
            state.last_query_type = "GENERAL_CLARIFICATION"
            state.retrieval_plan = []
            state.json_results = {}
            state.rag_chunks = []
            resolved = {
                "intents": ["GENERAL_CLARIFICATION"],
                "general_topic_clarification": general_topic_clarification,
                "resolved_products": [],
                "retrieval_plan": [],
                "json_results": {},
                "rag_chunks": [],
                "hierarchy_data": None,
                "user_query": _raw_user_query or user_query or "",
            }
            return state, resolved
    except Exception:
        pass

    # Build retrieval plan and execute
    plan: List[Dict[str, Any]] = []
    json_results: Dict[str, List[Dict]] = {}
    _cq2 = (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").strip()
    if _query_compare_two_entities(_cq2):
        json_results["compare_two_full_retrieval"] = True
        if _compare_two_is_internal_acme_only(user_query or "", resolved_products):
            json_results["compare_two_internal_acme_only"] = True
    rag_chunks: List[RAGChunk] = []
    used_pending_competitor_terms = False

    products_to_use = resolved_products or []
    fallback_ids = []
    if not products_to_use:
        try:
            from backend.app.kb.product_catalog import _explicit_product_phrase_from_query

            _named_phrase = _explicit_product_phrase_from_query(user_query or "")
            if _named_phrase:
                _phrase_hits = catalog.resolve_products(_named_phrase, None) or []
                if _phrase_hits:
                    products_to_use = _phrase_hits
        except Exception:
            pass
    if not products_to_use and state.last_products:
        # For competitor-only / market queries, do not carry over prior Acme Paints product context.
        # Otherwise short follow-ups like "weathercoat competitors" can wrongly pull last discussed Acme SKUs.
        try:
            from backend.src.search.web_search import query_requests_competitor_brand_web_search

            if not query_requests_competitor_brand_web_search(user_query or ""):
                from backend.app.memory import recent_product_tokens

                _qf = (user_query or "").lower()
                _singular_fb = any(
                    p in _qf for p in (" its ", " it ", " it?", " it.", " it,")
                )
                if _singular_fb:
                    fallback_ids = recent_product_tokens(state.last_products, 1)
                else:
                    fallback_ids = state.last_products[-5:]
        except Exception:
            from backend.app.memory import recent_product_tokens

            _qf = (user_query or "").lower()
            _singular_fb = any(
                p in _qf for p in (" its ", " it ", " it?", " it.", " it,")
            )
            if _singular_fb:
                fallback_ids = recent_product_tokens(state.last_products, 1)
            else:
                fallback_ids = state.last_products[-5:]
    # Normalise fallback entries: stored format may be "baseproduct_id|product_name"; use id for lookup
    if fallback_ids:
        _normalised = []
        for pid in fallback_ids:
            s = str(pid).strip()
            if "|" in s:
                s = s.split("|", 1)[0].strip()
            _normalised.append(s)
        fallback_ids = _normalised

    # When using fallback (e.g. "who are their competitors"), resolve ids through catalog so JSON lookup gets baseproduct_id
    if fallback_ids and not products_to_use:
        by_id = getattr(catalog, "_by_id", {})
        resolved_fallback: List[Any] = []
        for pid in fallback_ids:
            pid_str = str(pid).strip()
            entry = by_id.get(pid_str)
            if entry:
                resolved_fallback.append(ResolvedProduct(
                    baseproduct_id=pid_str,
                    product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                    subbrand=entry.get("subBrandName"),
                    category=entry.get("categoryName"),
                    subcategory=entry.get("p_subcategoryname"),
                    confidence=0.6,
                    matched_alias=None,
                ))
            else:
                # last_products may store names; resolve name -> baseproduct_id for JSON lookup
                found = None
                for bid, ent in by_id.items():
                    name = (ent.get("baseProductName") or ent.get("product_name") or "").strip().upper()
                    pid_upper = pid_str.upper()
                    if name and (pid_upper == name or pid_upper in name or name in pid_upper):
                        found = (bid, ent)
                        break
                if found:
                    bid, ent = found
                    resolved_fallback.append(ResolvedProduct(
                        baseproduct_id=bid,
                        product_name=ent.get("baseProductName") or ent.get("product_name", ""),
                        subbrand=ent.get("subBrandName"),
                        category=ent.get("categoryName"),
                        subcategory=ent.get("p_subcategoryname"),
                        confidence=0.55,
                        matched_alias=None,
                    ))
                else:
                    resolved_fallback.append(type("_P", (), {"baseproduct_id": pid_str, "product_name": None})())
        if resolved_fallback:
            products_to_use = resolved_fallback
            fallback_ids = []

    # Map product_name -> all baseproduct_ids (same product can have multiple IDs in JSON/DPL)
    name_to_ids: Dict[str, List[str]] = {}
    for p in (products_to_use or []):
        name = getattr(p, "product_name", None) or (p.get("product_name") if isinstance(p, dict) else None)
        pid = getattr(p, "baseproduct_id", None) or (p.get("baseproduct_id") if isinstance(p, dict) else None)
        if name and pid:
            pid_str = str(pid).strip()
            if pid_str not in name_to_ids.setdefault(name, []):
                name_to_ids[name].append(pid_str)
    # One entry per display name when names exist; otherwise dedupe by baseproduct_id so PRICING/WARRANTY
    # loops still run (nameless fallback products were previously dropped entirely).
    products_deduped: List[Any] = []
    seen_names: set = set()
    seen_ids: set = set()
    for p in (products_to_use or []):
        name = getattr(p, "product_name", None) or (p.get("product_name") if isinstance(p, dict) else None)
        pid = getattr(p, "baseproduct_id", None) or (p.get("baseproduct_id") if isinstance(p, dict) else None)
        pid_s = str(pid).strip() if pid is not None and str(pid).strip() else ""
        if name:
            if name in seen_names:
                continue
            seen_names.add(name)
            products_deduped.append(p)
        elif pid_s:
            if pid_s in seen_ids:
                continue
            seen_ids.add(pid_s)
            products_deduped.append(p)

    q_lower = (user_query or "").lower()

    # Internal "similar/equivalent in other subbrand/category/subcategory" guidance from product master.
    # Uses productGrp + substrate (or inferred equivalents) with hierarchy fields to return rough candidates.
    if products_deduped and _query_requests_internal_similar_products(user_query or ""):
        try:
            prefer_other_subbrand = "other subbrand" in q_lower or "another subbrand" in q_lower
            prefer_other_category = "other category" in q_lower or "another category" in q_lower
            prefer_other_subcategory = "other subcategory" in q_lower or "another subcategory" in q_lower
            anchor_ids = [
                str(getattr(p, "baseproduct_id", "") or "").strip()
                for p in products_deduped
                if getattr(p, "baseproduct_id", None)
            ][:4]
            if anchor_ids:
                sim_rows = catalog.get_similar_products_from_master(
                    anchor_product_ids=anchor_ids,
                    prefer_other_subbrand=prefer_other_subbrand,
                    prefer_other_category=prefer_other_category,
                    prefer_other_subcategory=prefer_other_subcategory,
                    max_results_per_anchor=8,
                )
                if sim_rows:
                    json_results["product_master_similar_products"] = sim_rows
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("product-master similar lookup skipped: %s", e)

    # Category/subbrand expansion is done in resolve_all_relevant_products; products_to_use already has all relevant products.

    try:
        from backend.src.config.settings import settings as _s_adv

        _adv_on = getattr(_s_adv, "ENABLE_BROCHURE_FIRST_ADVISORY", True)
    except Exception:
        _adv_on = True
    if _adv_on and _needs_brochure_first_advisory(user_query, products_deduped, intents):
        _bf_chunks = _run_brochure_first_advisory_retrieval(user_query, intents, rag, catalog)
        if _bf_chunks:
            rag_chunks.extend(_bf_chunks)

    # Parallel prefetch when both PRODUCT_INFO and PRICING are needed (e.g. "how much paint for room") to avoid sequential RAG + JSON.
    if products_to_use:
        base_product_list = list(products_deduped)
    elif not fallback_ids:
        base_product_list = [None]
    else:
        base_product_list = [
            type("_P", (), {"baseproduct_id": pid, "product_name": None})() for pid in fallback_ids
        ]
    prefetched_intents: set = set()
    if "PRODUCT_INFO" in intents and "PRICING" in intents and len(base_product_list) <= 1:
        product = base_product_list[0] if base_product_list else None
        pid = product.baseproduct_id if product else None
        pname = getattr(product, "product_name", None) if product else None
        pricing_type = _pricing_type_from_query(user_query)

        def _prefetch_pis() -> Tuple[List[Dict], List[Any]]:
            pe: List[Dict] = []
            try:
                chunks = rag.retrieve(query=user_query, intent="PIS", baseproduct_id=pid, product_name=pname, top_k=14)
                pe.append({"intent": "PRODUCT_INFO", "source": "RAG", "product_id": pid, "product_name": pname})
                return pe, list(chunks)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("RAG prefetch PIS skipped: %s", e)
                return pe, []

        def _prefetch_pricing() -> Tuple[List[Dict], Dict[str, List[Dict]]]:
            pe: List[Dict] = []
            jr: Dict[str, List[Dict]] = {}
            pe.append({"intent": "PRICING", "source": "JSON", "product_id": pid, "product_name": pname, "filters": {"pricing_type": pricing_type}})
            ids = _ids_for_product(product, name_to_ids)
            if not ids:
                return pe, jr
            if pricing_type is None:
                jr[f"pricing_dpl_{pid or 'all'}"] = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="DPL")
                jr[f"pricing_mrp_{pid or 'all'}"] = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="MRP")
            else:
                jr[f"pricing_{pid or 'all'}"] = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type=pricing_type)
            return pe, jr

        try:
            plan_pis, chunks_pis = _prefetch_pis()
            plan_pricing, jr_pricing = _prefetch_pricing()
            plan.extend(plan_pis)
            plan.extend(plan_pricing)
            json_results.update(jr_pricing)
            rag_chunks.extend(chunks_pis)
            prefetched_intents = {"PRODUCT_INFO", "PRICING"}
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("PRODUCT_INFO+PRICING prefetch failed: %s", e)

    # Named competitor (e.g. Apex Ultima): which Acme Paints SKUs sit in that segment — flipbook rows list that competitor
    _compete_target = _extract_compete_with_phrase(user_query or "")
    if _compete_target and "COMPETITOR_COMPARISON" in intents:
        try:
            fb = json_store.get_flipbook_by_competitor_product_names([_compete_target.strip()])
            if fb:
                json_results["flipbook_named_competitor_acme_skus"] = fb[:28]
            _probes = {_compete_target.strip()}
            if "apex" in _compete_target.lower() and "ultima" in _compete_target.lower():
                _probes.add(re.sub(r"^apex\s{1,64}", "ap ", _compete_target.lower(), flags=re.I).strip())
                _probes.add("ap ultima")
            for probe in _probes:
                if not probe:
                    continue
                mr = json_store.get_competitor_mapping_by_competitor(None, probe, max_results=10)
                if not mr:
                    continue
                ex = json_results.get("competitor_mapping_by_competitor") or []
                seen_rid = {r.get("row_json", {}).get("row_id") for r in ex}
                for r in mr:
                    rid = r.get("row_json", {}).get("row_id")
                    if rid and rid in seen_rid:
                        continue
                    if rid:
                        seen_rid.add(rid)
                    ex.append(r)
                json_results["competitor_mapping_by_competitor"] = ex
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("compete-with phrase lookup failed: %s", e)

    loyalty_rag_done = False
    for intent in intents:
        if intent in prefetched_intents:
            continue
        # COMPETITOR_COMPARISON / INTERNAL_COMPARISON: reverse lookup by competitor product name when "compare X and Y"
        # and one of X,Y might be a competitor product name without brand (e.g. "compare true look and ultima")
        if intent in ("COMPETITOR_COMPARISON", "INTERNAL_COMPARISON") and _query_compare_two_entities(user_query):
            if json_results.get("compare_two_internal_acme_only") and len(products_deduped) >= 2:
                pair = []
            else:
                pair = _extract_compare_pair(user_query)
            resolved_names = set()
            for p in (products_deduped or []):
                nm = getattr(p, "product_name", None) or (p.get("product_name") if isinstance(p, dict) else None)
                if nm and str(nm).strip():
                    resolved_names.add(str(nm).strip().lower())
            compare_competitor_names = []
            for part in pair:
                part_clean = part.strip().lower()
                if len(part_clean) < 2:
                    continue
                # If this part didn't resolve as an Acme product, try as competitor product name (any brand)
                if not any(part_clean in rn or rn in part_clean for rn in resolved_names):
                    try:
                        reverse_rows = json_store.get_competitor_mapping_by_competitor(None, part.strip())
                        if reverse_rows:
                            compare_competitor_names.append(part.strip())
                            existing = json_results.get("competitor_mapping_by_competitor") or []
                            seen = {r.get("row_json", {}).get("row_id") for r in existing}
                            for r in reverse_rows:
                                if r.get("row_json", {}).get("row_id") not in seen:
                                    existing.append(r)
                                    seen.add(r.get("row_json", {}).get("row_id"))
                            json_results["competitor_mapping_by_competitor"] = existing
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).debug("Competitor mapping by product name failed for %s: %s", part, e)
            if compare_competitor_names:
                json_results["compare_competitor_product_names"] = compare_competitor_names
        # COMPETITOR_COMPARISON: reverse lookup for "Acme equivalent of [competitor product]" (mapping must be used)
        if intent == "COMPETITOR_COMPARISON" and _query_asks_equivalent(user_query):
            # 1) "acme equivalent of X" / "X - which is the acme equivalent?" -> mapping lookup
            equivalent_product = _extract_equivalent_of_product(
                user_query
            ) or _extract_leading_competitor_for_acme_equivalent_question(user_query)
            # Generic placeholders ("said products", "these products") are not usable product names.
            if equivalent_product:
                ep = str(equivalent_product).strip().lower()
                if ep in (
                    "said product",
                    "said products",
                    "the said product",
                    "the said products",
                    "these",
                    "these products",
                    "those",
                    "those products",
                    "them",
                    "it",
                    "this",
                    "this product",
                    "that",
                    "that product",
                ):
                    equivalent_product = None
            if equivalent_product:
                try:
                    _equiv_probes = {equivalent_product.strip()}
                    _el = equivalent_product.lower()
                    if "apex" in _el and "ultima" in _el:
                        _equiv_probes.add(re.sub(r"^apex\s{1,64}", "ap ", _el).strip())
                        _equiv_probes.add("ap ultima")
                    reverse_rows = []
                    for _probe in _equiv_probes:
                        if not _probe:
                            continue
                        reverse_rows.extend(json_store.get_competitor_mapping_by_competitor(None, _probe, max_results=10) or [])
                    # Dedupe by competition row_id
                    if reverse_rows:
                        _seen_eq: set = set()
                        _dedup: List[Dict[str, Any]] = []
                        for r in reverse_rows:
                            rid = (r.get("row_json") or {}).get("row_id")
                            key = rid or r.get("baseproduct_id") or id(r)
                            if key in _seen_eq:
                                continue
                            _seen_eq.add(key)
                            _dedup.append(r)
                        reverse_rows = _dedup
                    if reverse_rows:
                        existing = json_results.get("competitor_mapping_by_competitor") or []
                        seen = {r.get("row_json", {}).get("row_id") for r in existing}
                        for r in reverse_rows:
                            if r.get("row_json", {}).get("row_id") not in seen:
                                existing.append(r)
                                seen.add(r.get("row_json", {}).get("row_id"))
                        json_results["competitor_mapping_by_competitor"] = existing
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).debug("Competitor mapping by product name failed: %s", e)
            # 2) Brand + product in query (e.g. "Rival Paints Apcolite equivalent")
            if _query_mentions_competitor_brand(user_query):
                comp_brand, comp_product = _extract_competitor_from_query(user_query)
                if comp_brand:
                    try:
                        reverse_rows = json_store.get_competitor_mapping_by_competitor(comp_brand, comp_product)
                        if reverse_rows:
                            existing = json_results.get("competitor_mapping_by_competitor") or []
                            existing.extend(reverse_rows)
                            json_results["competitor_mapping_by_competitor"] = existing
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).debug("Competitor reverse mapping lookup failed: %s", e)
            # 3) Follow-up without explicit competitor product: use pending competitor terms from session memory.
            if not equivalent_product and not _query_mentions_competitor_brand(user_query):
                pending = (getattr(state, "session_memory", None) or {}).get("pending_competitor_terms")
                if isinstance(pending, list) and pending:
                    try:
                        existing = json_results.get("competitor_mapping_by_competitor") or []
                        seen = {r.get("row_json", {}).get("row_id") for r in existing if isinstance(r, dict)}
                        used_terms = []
                        for term in [str(t).strip() for t in pending if str(t).strip()][:3]:
                            used_terms.append(term)
                            rows = json_store.get_competitor_mapping_by_competitor(None, term, max_results=10) or []
                            for r in rows:
                                rid = (r.get("row_json") or {}).get("row_id") if isinstance(r, dict) else None
                                if rid and rid in seen:
                                    continue
                                if rid:
                                    seen.add(rid)
                                existing.append(r)
                        if existing:
                            json_results["competitor_mapping_by_competitor"] = existing
                        if used_terms and not json_results.get("compare_competitor_product_names"):
                            json_results["compare_competitor_product_names"] = used_terms
                        used_pending_competitor_terms = True
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).debug("Pending competitor-term mapping lookup failed: %s", e)
        # Iterate over resolved products, or once with None, or over fallback ids
        if products_to_use:
            product_list = list(products_deduped)
        elif fallback_ids:
            by_id = getattr(catalog, "_by_id", {})
            product_list = []
            for pid in fallback_ids:
                pid_str = str(pid).strip()
                entry = by_id.get(pid_str)
                if entry:
                    product_list.append(ResolvedProduct(
                        baseproduct_id=pid_str,
                        product_name=entry.get("baseProductName") or entry.get("product_name", ""),
                        subbrand=entry.get("subBrandName"),
                        category=entry.get("categoryName"),
                        subcategory=entry.get("p_subcategoryname"),
                        confidence=0.5,
                        matched_alias=None,
                    ))
                else:
                    product_list.append(type("_P", (), {"baseproduct_id": pid_str, "product_name": None})())
        else:
            product_list = [None]
        # For REWARDS with general program question, use no product so we fetch program summary + RAG only
        from backend.app.query_signals import query_asks_loyalty_program as _q_loyalty_prog

        if intent == "REWARDS" and (
            _q_loyalty_prog(user_query or "")
            or any(
                p in q_lower
                for p in (
                    LX.PROGRAM_SUMMARY,
                    "heroes reward",
                    "scheme reward",
                    "how does the reward",
                    LX.SCHEME_REWARDS_DEALERS,
                    "reward program work",
                )
            )
        ):
            product_list = [None]
        # For REWARDS with category (e.g. "interior economy"), use no product so we get all in category
        if intent == "REWARDS" and "interior economy" in q_lower:
            product_list = [None]
        # For SHADES_BASES with category (e.g. "interior emulsions"), use all products in that category
        if intent == "SHADES_BASES" and ("interior emulsions" in q_lower or "interior emulsion" in q_lower):
            cat_products = catalog.get_products_by_category("interior emulsions")
            if cat_products:
                product_list = cat_products

        # When many products: one RAG call instead of N (avoids N× embed + N× Qdrant; huge speedup)
        RAG_PRODUCT_CAP = 8
        batch_rag_done = False
        # Comparison subtypes: each has its own RAG doc types; one batch call per subtype
        comparison_rag_done = False
        _loyalty_program_q = intent == "REWARDS" and _q_loyalty_prog(user_query or "")
        if _loyalty_program_q and not loyalty_rag_done:
            try:
                rag_chunks.extend(_fetch_loyalty_program_rag(rag, user_query, top_k=20))
                loyalty_rag_done = True
                batch_rag_done = True
            except Exception as e:
                import logging

                logging.getLogger(__name__).warning("RAG REWARDS loyalty batch skipped: %s", e)

        if intent in ("WARRANTY", "PRODUCT_INFO", "PIS", "PITCH", "CERTIFICATION", "GENERAL") and len(product_list) > RAG_PRODUCT_CAP:
            _general_skip_phrases = (
                LX.PRIME_RANGE,
                LX.TELL_ME_ABOUT_PRIME,
                LX.WHAT_PRODUCTS,
                LX.WHICH_PRODUCTS,
                LX.PRODUCTS_DOES_ACME_PAINTS_HAVE,
                LX.PRODUCT_RANGE,
                LX.PRODUCT_RANGE_FOR,
                "subbrand",
                "subbrands",
                LX.SUBBRAND_OVERVIEW,
                LX.WHAT_SUBBRANDS,
                LX.WHICH_SUBBRANDS,
                LX.LIST_OF_SUBBRANDS,
                LX.HOW_MANY_SUBBRANDS,
                LX.MAJOR_SUBBRANDS,
                LX.PRODUCT_RANGE_OVERVIEW,
                LX.CATEGORIES_UNDER,
                LX.SUBCATEGORIES_UNDER,
                LX.CATEGORIES_AND_SUBCATEGORIES,
                LX.WHAT_ARE_THE_CATEGORIES,
            )
            if intent == "GENERAL" and any(p in q_lower for p in _general_skip_phrases):
                batch_rag_done = True  # skip RAG (use catalog only)
            else:
                _doc_map = {"WARRANTY": "WARRANTY", "PRODUCT_INFO": "PRODUCT_INFO", "PIS": "PIS", "PITCH": "PITCH", "CERTIFICATION": "CERTIFICATION", "GENERAL": "GENERAL"}
                _rag_intent = _doc_map.get(intent, "GENERAL")
                if intent in ("PRODUCT_INFO", "PIS"):
                    _rag_intent = "PIS"
                try:
                    chunks_batch = rag.retrieve(query=user_query, intent=_rag_intent, baseproduct_id=None, product_name=None, top_k=40)
                    rag_chunks.extend(chunks_batch)
                    if intent == "WARRANTY":
                        try:
                            extra_batch = rag.retrieve(query=user_query, intent="GENERAL", baseproduct_id=None, product_name=None, top_k=20)
                            rag_chunks.extend(extra_batch)
                        except Exception:
                            pass
                    batch_rag_done = True
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning("RAG batch retrieve skipped: %s", e)

        # INTERNAL_COMPARISON: RAG (PIS + brochure for both products) + JSON (flipbook_prime, flipbook, brochure_*)
        if intent == "INTERNAL_COMPARISON" and not comparison_rag_done:
            try:
                if json_results.get("compare_two_internal_acme_only") and len(product_list) >= 2:
                    for p in product_list[:4]:
                        if not p:
                            continue
                        pid = getattr(p, "baseproduct_id", None)
                        pname = getattr(p, "product_name", None)
                        if not pid:
                            continue
                        rq = f"{pname or ''} {user_query or ''}".strip()
                        comp_chunks = rag.retrieve(
                            query=rq,
                            intent="PIS",
                            baseproduct_id=pid,
                            product_name=pname,
                            top_k=14,
                        )
                        rag_chunks.extend(comp_chunks)
                else:
                    # Enrich query with product names so RAG finds PIS/brochure chunks when follow-up doesn't mention products
                    rag_query = user_query
                    if len(product_list) >= 2 and product_list:
                        names = []
                        for p in product_list[:4]:
                            nm = None
                            if hasattr(p, "product_name"):
                                nm = getattr(p, "product_name", None)
                            elif isinstance(p, dict):
                                nm = p.get("product_name")
                            uq_l = (user_query or "").lower()
                            if nm and str(nm).strip() and str(nm).lower() not in uq_l:
                                names.append(str(nm).strip())
                        if names:
                            rag_query = ((user_query or "").strip() + " " + " ".join(names)).strip()
                    comp_chunks = rag.retrieve(
                        query=rag_query,
                        intent="INTERNAL_COMPARISON",
                        baseproduct_id=None,
                        product_name=None,
                        top_k=32,
                    )
                    rag_chunks.extend(comp_chunks)
                comparison_rag_done = True
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("RAG INTERNAL_COMPARISON batch retrieve skipped: %s", e)
        # COMPETITOR_COMPARISON: JSON only (competitor_mapping, flipbook) — no RAG
        if intent == "COMPETITOR_COMPARISON" and not comparison_rag_done:
            comparison_rag_done = True
        # WARRANTY_COMPARISON: RAG (warranty docs + warranty_comparison) + JSON warranty_comparison, competitor_mapping
        if intent == "WARRANTY_COMPARISON" and not comparison_rag_done:
            try:
                comp_chunks = rag.retrieve(
                    query=user_query,
                    intent="WARRANTY_COMPARISON",
                    baseproduct_id=None,
                    product_name=None,
                    top_k=32,
                )
                rag_chunks.extend(comp_chunks)
                comparison_rag_done = True
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("RAG WARRANTY_COMPARISON batch retrieve skipped: %s", e)

        pricing_type_parallel = _pricing_type_from_query(user_query) if intent == "PRICING" else None
        rewards_category_parallel = "interior economy" if (intent == "REWARDS" and "interior economy" in (user_query or "").lower()) else None
        use_parallel = (
            intent in _PARALLEL_PER_PRODUCT_INTENTS
            and len(product_list) > 1
            and (intent != "REWARDS" or not rewards_category_parallel)
        )

        if use_parallel:
            for p in product_list:
                plan_entries, jr, rc = _fetch_one_product_intent(
                    intent, p, json_store, rag, user_query,
                    pricing_type_parallel, rewards_category_parallel,
                    comparison_rag_done, name_to_ids,
                )
                plan.extend(plan_entries)
                json_results.update(jr)
                rag_chunks.extend(rc)
            if intent == "REWARDS":
                if (
                    _q_loyalty_prog(user_query or "")
                    or any(
                        p in q_lower
                        for p in (
                            "program summary",
                            "heroes reward program",
                            "how does the reward program work",
                            "scheme rewards for dealers",
                        )
                    )
                ) and "rewards_program_summary" not in json_results:
                    json_results["rewards_program_summary"] = json_store.get_rewards_program_summary()
                if _q_loyalty_prog(user_query or "") and not loyalty_rag_done:
                    rag_chunks.extend(_fetch_loyalty_program_rag(rag, user_query, top_k=20))
                    loyalty_rag_done = True
        else:
            for product in product_list:
                pid = product.baseproduct_id if product else None
                pname = product.product_name if product else None

                if intent == "PRICING":
                    pricing_type = _pricing_type_from_query(user_query)
                    plan.append({
                        "intent": "PRICING",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                        "filters": {"pricing_type": pricing_type},
                    })
                    ids = _ids_for_product(product, name_to_ids)
                    if ids:
                        if pricing_type is None:
                            rows_dpl = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="DPL")
                            rows_mrp = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type="MRP")
                            json_results[f"pricing_dpl_{pid or 'all'}"] = rows_dpl
                            json_results[f"pricing_mrp_{pid or 'all'}"] = rows_mrp
                        else:
                            rows = _merge_json_rows_for_ids(ids, json_store.get_pricing, pricing_type=pricing_type)
                            json_results[f"pricing_{pid or 'all'}"] = rows

                elif intent == "REWARDS":
                    # When query is about category (e.g. "interior economy"), get all products in that category
                    rewards_category = None
                    if "interior economy" in (user_query or "").lower():
                        rewards_category = "interior economy"
                    plan.append({
                        "intent": "REWARDS",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                        "category": rewards_category,
                    })
                    if rewards_category:
                        rows = json_store.get_rewards(baseproduct_id=None, category=rewards_category) or []
                    else:
                        ids = _ids_for_product(product, name_to_ids)
                        rows = []
                        for product_id in ids:
                            rows.extend(json_store.get_rewards(baseproduct_id=product_id, category=rewards_category) or [])
                    key = f"rewards_{pid or 'all'}" if not rewards_category else "rewards_interior_economy"
                    json_results[key] = rows
                    # Program overview from JSON when available (Heroes / schemes); loyalty PDFs may be RAG-only.
                    from backend.app.query_signals import query_asks_loyalty_program

                    _prog_summary_phrases = (
                        "program summary",
                        "heroes reward program",
                        "how does the reward program work",
                        "scheme rewards for dealers",
                    )
                    if (
                        any(p in q_lower for p in _prog_summary_phrases)
                        or query_asks_loyalty_program(user_query or "")
                    ) and "rewards_program_summary" not in json_results:
                        json_results["rewards_program_summary"] = json_store.get_rewards_program_summary()

                elif intent == "SHADES_BASES":
                    plan.append({
                        "intent": "SHADES_BASES",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                    })
                    ids = _ids_for_product(product, name_to_ids)
                    json_results.update(
                        _fetch_shades_bases_json(
                            json_store,
                            ids=ids,
                            pid=pid,
                            pname=pname,
                            user_query=user_query or "",
                        )
                    )

                elif intent == "INTERNAL_COMPARISON":
                    # Internal (our products): JSON only — internal_comparison
                    plan.append({
                        "intent": "INTERNAL_COMPARISON",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                        "keys": ["internal_comparison"],
                    })
                    ids = _ids_for_product(product, name_to_ids)
                    rows = _merge_json_rows_for_ids(ids, json_store.get_internal_comparison)
                    json_results[f"internal_comparison_{pid or 'all'}"] = rows
                    # "Compare X and Y" (e.g. true look and ultima): fetch competitor data in parallel so we have both
                    if _query_compare_two_entities(user_query):
                        comp_map, comp_comp = [], []
                        for product_id in ids:
                            comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
                            comp_comp.extend(json_store.get_competitor_comparison(product_id, pname) or [])
                        json_results.setdefault(f"competitor_mapping_{pid or 'all'}", []).extend(comp_map)
                        json_results.setdefault(f"competitor_comparison_{pid or 'all'}", []).extend(comp_comp)

                elif intent == "COMPETITOR_COMPARISON":
                    # Competitor: JSON (competitor_mapping, flipbook/flipbook_prime)
                    plan.append({
                        "intent": "COMPETITOR_COMPARISON",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                        "keys": ["competitor_mapping", "competitor_comparison"],
                    })
                    ids = _ids_for_product(product, name_to_ids)
                    comp_map, comp_comp = [], []
                    for product_id in ids:
                        comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
                        comp_comp.extend(json_store.get_competitor_comparison(product_id, pname) or [])
                    json_results[f"competitor_mapping_{pid or 'all'}"] = comp_map
                    json_results[f"competitor_comparison_{pid or 'all'}"] = comp_comp
                    # "Compare X and Y": fetch internal comparison in parallel so we have both
                    if _query_compare_two_entities(user_query):
                        internal_rows = _merge_json_rows_for_ids(ids, json_store.get_internal_comparison)
                        json_results.setdefault(f"internal_comparison_{pid or 'all'}", []).extend(internal_rows)

                elif intent == "WARRANTY_COMPARISON":
                    # Warranty comparison: JSON (warranty_comparison, competitor_mapping) + RAG (warranty docs)
                    plan.append({
                        "intent": "WARRANTY_COMPARISON",
                        "source": "JSON",
                        "product_id": pid,
                        "product_name": pname,
                        "keys": ["warranty_comparison", "competitor_mapping"],
                    })
                    ids = _ids_for_product(product, name_to_ids)
                    warr, comp_map = [], []
                    for product_id in ids:
                        warr.extend(json_store.get_warranty_comparison(baseproduct_id=product_id, product_name=pname) or [])
                        comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
                    json_results[f"warranty_comparison_{pid or 'all'}"] = warr
                    json_results[f"competitor_mapping_{pid or 'all'}"] = comp_map
                    if not comparison_rag_done:
                        try:
                            more_chunks = rag.retrieve(
                                query=user_query,
                                intent="WARRANTY_COMPARISON",
                                baseproduct_id=pid,
                                product_name=pname,
                                top_k=16,
                            )
                            rag_chunks.extend(more_chunks)
                        except Exception as e:
                            import logging
                            logging.getLogger(__name__).warning("RAG WARRANTY_COMPARISON retrieve skipped: %s", e)

                elif intent in ("WARRANTY", "PRODUCT_INFO", "PIS", "PITCH", "CERTIFICATION", "GENERAL"):
                    # For WARRANTY intent, also fetch warranty from JSON (warranty comparison) so we have period even when no dedicated RAG doc (e.g. Calista Ever Stay)
                    if intent == "WARRANTY" and pid:
                        plan.append({
                            "intent": "WARRANTY",
                            "source": "JSON",
                            "product_id": pid,
                            "product_name": pname,
                            "keys": ["warranty_comparison"],
                        })
                        try:
                            ids = _ids_for_product(product, name_to_ids)
                            warr_rows = []
                            for product_id in ids:
                                warr_rows.extend(json_store.get_warranty_comparison(baseproduct_id=product_id, product_name=pname) or [])
                            json_results[f"warranty_comparison_{pid}"] = warr_rows or []
                        except Exception as e:
                            import logging
                            logging.getLogger(__name__).debug("WARRANTY JSON fetch failed: %s", e)
                            json_results[f"warranty_comparison_{pid}"] = []
                        # Prefer supplement structured facts for warranty period/years (tables are often missed by RAG).
                        try:
                            ids = _ids_for_product(product, name_to_ids)
                            fact_rows = []
                            for product_id in ids:
                                fact_rows.extend(
                                    json_store.get_product_structured_facts(
                                        baseproduct_id=product_id,
                                        product_name=pname,
                                        fact_types=["warranty"],
                                    )
                                    or []
                                )
                            if fact_rows:
                                json_results[f"structured_facts_{pid}"] = fact_rows
                                plan.append({
                                    "intent": "WARRANTY",
                                    "source": "JSON",
                                    "product_id": pid,
                                    "product_name": pname,
                                    "keys": ["structured_facts"],
                                    "fact_types": ["warranty"],
                                })
                        except Exception as e:
                            import logging
                            logging.getLogger(__name__).debug("WARRANTY structured facts fetch failed: %s", e)
                    if intent in ("PRODUCT_INFO", "PIS") and pid:
                        fact_types = _structured_fact_types_for_query(user_query or "")
                        if fact_types:
                            plan.append({
                                "intent": intent,
                                "source": "JSON",
                                "product_id": pid,
                                "product_name": pname,
                                "keys": ["structured_facts"],
                                "fact_types": fact_types,
                            })
                            try:
                                ids = _ids_for_product(product, name_to_ids)
                                fact_rows = []
                                for product_id in ids:
                                    fact_rows.extend(
                                        json_store.get_product_structured_facts(
                                            baseproduct_id=product_id,
                                            product_name=pname,
                                            fact_types=fact_types,
                                        )
                                        or []
                                    )
                                json_results[f"structured_facts_{pid}"] = fact_rows
                            except Exception as e:
                                import logging
                                logging.getLogger(__name__).debug("Structured JSON facts fetch failed: %s", e)
                                json_results[f"structured_facts_{pid}"] = []
                    if intent in ("WARRANTY", "PRODUCT_INFO", "PIS", "SHADES_BASES", "COMPETITOR_COMPARISON") and pid:
                        try:
                            corr_rows = json_store.get_corrections_faq(user_query, pname)
                            if corr_rows:
                                json_results[f"corrections_faq_{pid}"] = corr_rows
                        except Exception as e:
                            import logging
                            logging.getLogger(__name__).debug("Corrections FAQ fetch failed: %s", e)
                    # No direct RAG for product-range/subbrand queries: use catalog hierarchy only
                    if intent == "GENERAL":
                        range_phrases = (
                            LX.PRIME_RANGE,
                            LX.TELL_ME_ABOUT_PRIME,
                            LX.WHAT_PRODUCTS,
                            LX.WHICH_PRODUCTS,
                            LX.PRODUCTS_DOES_ACME_PAINTS_HAVE,
                            LX.PRODUCT_RANGE,
                            LX.PRODUCT_RANGE_FOR,
                            "subbrand",
                            "subbrands",
                            LX.SUBBRAND_OVERVIEW,
                            LX.WHAT_SUBBRANDS,
                            LX.WHICH_SUBBRANDS,
                            "your subbrands",
                            LX.LIST_OF_SUBBRANDS,
                            LX.HOW_MANY_SUBBRANDS,
                            LX.MAJOR_SUBBRANDS,
                            "acme paints subbrands",
                            LX.PRODUCT_RANGE_OVERVIEW,
                            "range overview",
                            "offer a variety",
                            LX.CATEGORIES_UNDER,
                            LX.SUBCATEGORIES_UNDER,
                            LX.CATEGORIES_AND_SUBCATEGORIES,
                            LX.WHAT_ARE_THE_CATEGORIES,
                        )
                        if any(p in q_lower for p in range_phrases):
                            plan.append({"intent": "GENERAL", "source": "catalog", "skip_rag": True})
                            continue
                    # Same for PRODUCT_INFO: "what products do we offer" etc. should use catalog hierarchy, not RAG
                    if intent == "PRODUCT_INFO":
                        range_phrases = (
                            LX.WHAT_PRODUCTS,
                            LX.WHICH_PRODUCTS,
                            "products do we",
                            "products do you",
                            LX.DO_WE_OFFER,
                            LX.DO_YOU_OFFER,
                            LX.WHAT_DO_WE_OFFER,
                            LX.WHAT_DO_YOU_OFFER,
                            LX.PRODUCT_RANGE,
                            LX.LIST_OF_PRODUCTS,
                            LX.PRODUCTS_DOES_ACME_PAINTS_HAVE,
                            "subbrand",
                            "subbrands",
                            LX.WHAT_SUBBRANDS,
                            LX.WHICH_SUBBRANDS,
                            LX.LIST_OF_SUBBRANDS,
                        )
                        if any(p in q_lower for p in range_phrases):
                            plan.append({"intent": "PRODUCT_INFO", "source": "catalog", "skip_rag": True})
                            continue
                    # Skip per-product RAG when we already did one batch call (many products)
                    if batch_rag_done:
                        continue
                    doc_type_map = {
                        "WARRANTY": "WARRANTY",
                        "PRODUCT_INFO": "PRODUCT_INFO",
                        "PIS": "PIS",
                        "PITCH": "PITCH",
                        "CERTIFICATION": "CERTIFICATION",
                        "GENERAL": "GENERAL",
                    }
                    # For PRODUCT_INFO/PIS with a resolved product, retrieve PIS only (no brochure) so I10 gets PIS not Prime brochure
                    rag_intent = doc_type_map.get(intent, "GENERAL")
                    if intent in ("PRODUCT_INFO", "PIS") and pid:
                        rag_intent = "PIS"
                    plan.append({
                        "intent": intent,
                        "source": "RAG",
                        "product_id": pid,
                        "product_name": pname,
                        "doc_type": rag_intent,
                        "top_k": 8,
                    })
                    try:
                        if intent == "WARRANTY" and pid:
                            ex = get_parallel_executor()

                            def _warranty_chunks(
                                _uq: str = user_query,
                                _ri: str = rag_intent,
                                _pid: Optional[str] = pid,
                                _pn: Optional[str] = pname,
                            ):
                                return rag.retrieve(_uq, _ri, _pid, _pn, 8)

                            def _general_chunks(
                                _uq: str = user_query,
                                _pid: Optional[str] = pid,
                                _pn: Optional[str] = pname,
                            ):
                                return rag.retrieve(_uq, "GENERAL", _pid, _pn, 5)

                            fw = ex.submit(_warranty_chunks)
                            fg = ex.submit(_general_chunks)
                            _w_raw = fw.result()
                            if pname and _w_raw:
                                _pn_norm = re.sub(r"[^a-z0-9 ]", " ", pname.lower()).strip()

                                def _chunk_matches_product(_c, _pn=_pn_norm):
                                    cn = re.sub(r"[^a-z0-9 ]", " ", (_c.product_name or "").lower()).strip()
                                    fn = re.sub(r"[^a-z0-9 ]", " ", (_c.file_name or "").lower()).strip()
                                    if not cn or cn == "unknown":
                                        return True
                                    # Phrase-substring check correctly rejects same-family variants
                                    # (e.g. "alldry wall n roof 10" ≠ "alldry wall n roof 12") where
                                    # word-set overlap would incorrectly accept both.
                                    return _pn in cn or cn in _pn or _pn in fn

                                rag_chunks.extend(c for c in _w_raw if _chunk_matches_product(c))
                            else:
                                rag_chunks.extend(_w_raw)
                            try:
                                rag_chunks.extend(fg.result())
                            except Exception:
                                pass
                        else:
                            rag_query = _build_rag_search_query(
                                user_query or "",
                                intent,
                                resolved_products=[product] if product else products_deduped,
                            )
                            if intent in ("PRODUCT_INFO", "PIS") and pname and pname.lower() not in rag_query.lower():
                                rag_query = f"{rag_query} {pname}".strip()
                            chunks = rag.retrieve(
                                query=rag_query,
                                intent=rag_intent,
                                baseproduct_id=pid,
                                product_name=pname,
                                top_k=8,
                            )
                            rag_chunks.extend(chunks)
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).warning("RAG retrieve skipped: %s", e)

        # INTERNAL_COMPARISON fallback: when 2+ products but no product-specific comparison data, fetch all so LLM has context when 2+ products but no product-specific comparison data, fetch all so LLM has context
        if intent == "INTERNAL_COMPARISON" and len(product_list) >= 2:
            has_any = any(
                k.startswith("internal_comparison_") and v
                for k, v in json_results.items()
            )
            if not has_any:
                try:
                    json_results["internal_comparison_all"] = json_store.get_internal_comparison(baseproduct_id=None)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).debug("INTERNAL_COMPARISON fallback failed: %s", e)

    # "Compare X and Y" where both X and Y are competitor product names (e.g. ultima stretch vs weathercoat long life flexo):
    # use flipbook as primary source and treat as COMPETITOR_COMPARISON so the answer is from flipbook, not generic PIS.
    compare_competitor_names = json_results.get("compare_competitor_product_names") or []
    if len(compare_competitor_names) >= 2 and not json_results.get("compare_two_internal_acme_only"):
        try:
            flipbook_rows = json_store.get_flipbook_by_competitor_product_names(compare_competitor_names)
            if flipbook_rows:
                json_results["competitor_comparison_by_competitor_names"] = flipbook_rows
                # Prefer COMPETITOR_COMPARISON so composer uses flipbook as primary source
                if "COMPETITOR_COMPARISON" not in intents:
                    intents = ["COMPETITOR_COMPARISON"] + [i for i in intents if i != "COMPETITOR_COMPARISON"]
                else:
                    intents = [i for i in intents if i == "COMPETITOR_COMPARISON"] + [i for i in intents if i != "COMPETITOR_COMPARISON"]
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("Flipbook by competitor names failed: %s", e)

    # Compare [competitor product] with Acme Paints: best mapping row + flipbook (feature/warranty comparison)
    if _query_compare_two_entities(user_query or ""):
        pair = _extract_compare_pair(user_query or "")
        if len(pair) == 2:
            a, b = pair[0].strip(), pair[1].strip()
            al, bl = a.lower(), b.lower()
            comp_side = None
            if any(p in bl for p in ("acme", "acme paints")) or bl.startswith("acme ") or " acme" in bl:
                if not (any(p in al for p in ("acme", "acme paints")) and "nerolac" not in al):
                    comp_side = a
            elif any(p in al for p in ("acme", "acme paints")) or al.startswith("acme "):
                comp_side = b
            if comp_side and len(comp_side) > 2:
                try:
                    rows = json_store.get_competitor_mapping_by_competitor(
                        None, comp_side, max_results=1
                    )
                    if rows:
                        r0 = rows[0]
                        rj = r0.get("row_json") or {}
                        acme = (
                            (rj.get("acme_paints_display_name") or "").strip()
                            or (rj.get("acme_paints_product_name_raw") or "").strip()
                            or (r0.get("product_name") or "").strip()
                        )
                        if acme:
                            flip = json_store.get_competitor_comparison(
                                None, acme, None
                            ) or []
                            json_results["competitor_mapping_by_competitor"] = rows
                            json_results["compare_competitor_product_names"] = [comp_side]
                            if flip:
                                json_results["primary_flipbook_comparison"] = flip
                            json_results["compare_competitor_vs_acme_full"] = True
                            if "COMPETITOR_COMPARISON" not in intents:
                                intents = (
                                    ["COMPETITOR_COMPARISON"]
                                    + [i for i in intents if i != "COMPETITOR_COMPARISON"]
                                )
                            else:
                                intents = [i for i in intents if i == "COMPETITOR_COMPARISON"] + [
                                    i for i in intents if i != "COMPETITOR_COMPARISON"
                                ]
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).debug(
                        "Compare competitor vs Acme flipbook failed: %s", e
                    )

    # Query-text fallback for option-style eval questions or weak product resolution:
    # fetch authoritative JSON rows by question terms, not by the answer key.
    try:
        if "WARRANTY" in intents:
            warr_rows = json_store.search_warranty_comparison(user_query or "")
            if warr_rows:
                json_results = {"warranty_comparison_query": warr_rows, **json_results}
                plan.append({"intent": "WARRANTY", "source": "JSON", "keys": ["warranty_comparison"], "match": "query"})
        if "COMPETITOR_COMPARISON" in intents and not any(k.startswith("competitor_mapping_") and v for k, v in json_results.items()):
            comp_rows = json_store.search_competitor_mapping(user_query or "")
            if comp_rows:
                json_results["competitor_mapping_query"] = comp_rows
                plan.append({"intent": "COMPETITOR_COMPARISON", "source": "JSON", "keys": ["competitor_mapping"], "match": "query"})
        fact_intents = {"PRODUCT_INFO", "PIS", "SHADES_BASES", "GENERAL", "CERTIFICATION"} & set(intents)
        fact_types = _structured_fact_types_for_query(user_query or "")
        _has_pid_structured_facts = any(
            k.startswith("structured_facts_") and v and not k.endswith("_all")
            for k, v in json_results.items()
        )
        from backend.app.kb.json_store import resolved_products_align_with_query

        _products_align = resolved_products_align_with_query(products_deduped, user_query or "")
        from backend.app.kb.mcq_resolver import parse_mcq_option_pairs
        from backend.app.kb.eval_query_resolver import extract_subject_product

        _has_mcq_options = bool(parse_mcq_option_pairs(_raw_user_query or user_query or ""))
        _named_product = extract_subject_product(user_query or "") or extract_subject_product(
            _raw_user_query or ""
        )
        if fact_intents and fact_types and (
            not _has_pid_structured_facts
            or len(products_deduped) != 1
            or not _products_align
            or _has_mcq_options
        ):
            fact_rows = json_store.search_product_structured_facts(user_query or "", fact_types=fact_types)
            if _named_product:
                named_rows = json_store.search_product_structured_facts(
                    f"{_named_product} {user_query or ''}",
                    fact_types=fact_types,
                    max_results=8,
                )
                if named_rows:
                    seen_named: set[str] = set()
                    merged: List[Dict[str, Any]] = []
                    for row in named_rows + fact_rows:
                        sig = f"{row.get('dataset')}|{row.get('product_name')}"
                        if sig in seen_named:
                            continue
                        seen_named.add(sig)
                        merged.append(row)
                    fact_rows = merged
            if fact_rows and products_deduped and _products_align and not _named_product:
                from backend.app.kb.json_store import filter_json_rows_for_resolved_products

                fact_rows = filter_json_rows_for_resolved_products(
                    fact_rows, products_deduped, user_query=user_query or ""
                )
            if fact_rows:
                json_results = {"structured_facts_query": fact_rows, **json_results}
                plan.append({"intent": next(iter(fact_intents)), "source": "JSON", "keys": ["structured_facts"], "match": "query", "fact_types": fact_types})
                if "PRODUCT_INFO" not in intents and not ({"WARRANTY", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "WARRANTY_COMPARISON"} & set(intents)):
                    intents = ["PRODUCT_INFO"] + [i for i in intents if i != "PRODUCT_INFO"]
        if is_reverse_product_lookup_query(user_query or ""):
            reverse_rows = json_store.search_products_by_feature_query(user_query or "", max_results=10)
            if reverse_rows:
                json_results = {"reverse_feature_lookup_query": reverse_rows, **json_results}
                plan.append(
                    {
                        "intent": "PRODUCT_INFO",
                        "source": "JSON",
                        "keys": ["reverse_feature_lookup"],
                        "match": "query",
                    }
                )
                if "PRODUCT_INFO" not in intents:
                    intents = ["PRODUCT_INFO"] + [i for i in intents if i != "PRODUCT_INFO"]
        from backend.app.kb.mcq_resolver import (
            extract_target_product_phrase,
            is_negative_feature_mcq,
            is_primer_recommendation_query,
            normalize_product_phrase,
        )

        style_rows = json_store.search_style_waterproofing_products(user_query or "", max_results=5)
        if style_rows:
            json_results = {"style_waterproofing_query": style_rows, **json_results}
            plan.append(
                {
                    "intent": "PRODUCT_INFO",
                    "source": "JSON",
                    "keys": ["style_waterproofing"],
                    "match": "query",
                }
            )
            if "PRODUCT_INFO" not in intents:
                intents = ["PRODUCT_INFO"] + [i for i in intents if i != "PRODUCT_INFO"]
        if is_primer_recommendation_query(user_query or "") or is_negative_feature_mcq(user_query or ""):
            target = normalize_product_phrase(extract_target_product_phrase(user_query or "") or "")
            if is_negative_feature_mcq(user_query or ""):
                feat_rows = json_store.search_product_structured_facts(
                    target or user_query or "",
                    fact_types=["features"],
                    max_results=10,
                )
                if feat_rows:
                    json_results = {"negative_feature_mcq_context": feat_rows, **json_results}
                    plan.append(
                        {
                            "intent": "PRODUCT_INFO",
                            "source": "JSON",
                            "keys": ["negative_feature_mcq"],
                            "match": "query",
                        }
                    )
                    if "PRODUCT_INFO" not in intents:
                        intents = ["PRODUCT_INFO"] + [i for i in intents if i != "PRODUCT_INFO"]
        try:
            from backend.app.kb.eval_query_resolver import (
                enrich_json_results_for_eval_query,
                is_eval_training_query,
            )

            if is_eval_training_query(_raw_user_query or user_query or ""):
                enrich_json_results_for_eval_query(
                    _raw_user_query or user_query or "",
                    json_results,
                    user_query=user_query or "",
                )
                plan.append(
                    {
                        "intent": "PRODUCT_INFO",
                        "source": "JSON",
                        "keys": ["eval_training"],
                        "match": "query",
                    }
                )
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("Eval query JSON enrich skipped: %s", e)
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("Query-text JSON fallback failed: %s", e)

    # When intent is PRODUCT_INFO or PIS, put PIS doc chunks first so we use full PIS before brochures
    if rag_chunks and any(i in ("PRODUCT_INFO", "PIS") for i in intents):
        rag_chunks = sorted(
            rag_chunks,
            key=lambda c: (0 if (getattr(c, "document_type", "") or "").lower() == "pis" else 1),
        )
    # When we have resolved product and intent is PRODUCT_INFO or PIS, use only that product's PIS (no brochure)
    # Prefer PIS when we have it; when we have a product, never show brochure for product info (use PIS only or nothing)
    if products_to_use and rag_chunks and any(i in ("PRODUCT_INFO", "PIS") for i in intents):
        _rag_before_pis_filter = list(rag_chunks)
        product_names_upper = set()
        product_ids_set = set()
        for p in products_to_use:
            nm = (getattr(p, "product_name", None) or "").upper()
            if nm:
                product_names_upper.add(nm)
            pid = getattr(p, "baseproduct_id", None)
            if pid:
                product_names_upper.add(str(pid).upper())
                product_ids_set.add(str(pid).strip())
            # So chunks with product_id/short_code "I10", "N10" etc. match when resolved product is "I10 PRIMER" (910110)
            if nm and len(nm) <= 8:
                product_ids_set.add(nm.strip())
            if nm:
                lead = (nm.split() or [""])[0]
                if len(lead) >= 2 and lead.isalnum():
                    product_ids_set.add(lead)
            # Variants so RAG chunks with "Alldry Wall N Roof 10" / "WALL N ROOF 10" match resolved "WALLNROOF 10"
            if nm and ("WALLNROOF" in nm or "WALL N ROOF" in nm):
                product_names_upper.add("WALL N ROOF")
                for suffix in ("10", "12", "14", "7"):
                    if suffix in nm.split():
                        product_names_upper.add("WALL N ROOF " + suffix)
                        product_names_upper.add("ALLDRY WALL N ROOF " + suffix)
                        break
                else:
                    product_names_upper.add("WALL N ROOF 10")
                    product_names_upper.add("ALLDRY WALL N ROOF 10")
        def _pis_chunk_matches_product(c):
            if (getattr(c, "document_type", "") or "").lower() != "pis":
                return False
            payload = getattr(c, "payload", None) or {}
            pid = str(payload.get("baseproduct_id") or payload.get("product_id") or "").strip()
            if pid and pid in product_ids_set:
                return True
            # Name match: avoid loose substring hits like "GLOSS" pulling unrelated Allwood gloss products.
            try:
                from backend.app.kb.json_store import _product_name_matches

                cname = (getattr(c, "product_name", None) or "").strip()
                # Variant stem match (e.g. "Softtouch Gloss" should match PIS named "Allwood Softtouch")
                if cname:
                    stem_stop = {"gloss", "matte", "matt", "base", "hardener", "sealer", "clear", "white", "kit", "interior", "exterior", "pu", "1k", "2k"}
                    stems = {
                        t
                        for nm in (display_names or [])
                        for t in re.findall(r"[a-z0-9]{2,32}", (nm or "").lower())
                        if len(t) >= 4 and t not in stem_stop
                    }
                    if stems and any(t in cname.lower() for t in stems):
                        return True
                if cname and any(_product_name_matches(nm, {"product_name": cname}) for nm in display_names if nm):
                    return True
            except Exception:
                ch_name = (getattr(c, "product_name", None) or "").upper()
                if ch_name and any(n in ch_name or ch_name in n for n in product_names_upper if n):
                    return True
            # Match by file_name (e.g. "alldry-wall-n-roof-10-pis.pdf" or "alldry_wall_n_roof_10")
            try:
                from backend.app.kb.json_store import _product_name_matches

                file_name = (getattr(c, "file_name", None) or "").replace("-", " ").replace("_", " ").strip()
                if file_name and any(_product_name_matches(nm, {"product_name": file_name}) for nm in display_names if nm):
                    return True
            except Exception:
                pass
            file_name = (getattr(c, "file_name", None) or "").upper().replace("-", " ").replace("_", " ")
            return bool(file_name and any(n in file_name or file_name in n for n in product_names_upper if n))

        def _pis_or_brochure_matches_product(c):
            """Same product matching as PIS-only, but allow brochure chunks when PIS payload is missing/mismatched."""
            dt = (getattr(c, "document_type", "") or "").lower()
            if dt not in ("pis", "brochure"):
                return False
            payload = getattr(c, "payload", None) or {}
            pid = str(payload.get("baseproduct_id") or payload.get("product_id") or "").strip()
            if pid and pid in product_ids_set:
                return True
            try:
                from backend.app.kb.json_store import _product_name_matches

                cname = (getattr(c, "product_name", None) or "").strip()
                if cname:
                    stem_stop = {"gloss", "matte", "matt", "base", "hardener", "sealer", "clear", "white", "kit", "interior", "exterior", "pu", "1k", "2k"}
                    stems = {
                        t
                        for nm in (display_names or [])
                        for t in re.findall(r"[a-z0-9]{2,32}", (nm or "").lower())
                        if len(t) >= 4 and t not in stem_stop
                    }
                    if stems and any(t in cname.lower() for t in stems):
                        return True
                if cname and any(_product_name_matches(nm, {"product_name": cname}) for nm in display_names if nm):
                    return True
            except Exception:
                ch_name = (getattr(c, "product_name", None) or "").upper()
                if ch_name and any(n in ch_name or ch_name in n for n in product_names_upper if n):
                    return True
            try:
                from backend.app.kb.json_store import _product_name_matches

                file_name = (getattr(c, "file_name", None) or "").replace("-", " ").replace("_", " ").strip()
                if file_name and any(_product_name_matches(nm, {"product_name": file_name}) for nm in display_names if nm):
                    return True
            except Exception:
                pass
            file_name = (getattr(c, "file_name", None) or "").upper().replace("-", " ").replace("_", " ")
            return bool(file_name and any(n in file_name or file_name in n for n in product_names_upper if n))

        _rag_snap = list(rag_chunks)
        pis_only = [c for c in rag_chunks if _pis_chunk_matches_product(c)]
        if not pis_only:
            pis_only = [c for c in rag_chunks if _pis_or_brochure_matches_product(c)]
        if not pis_only and products_to_use and any(i in ("PRODUCT_INFO", "PIS") for i in intents):
            try:
                for p in products_to_use[:2]:
                    pid = getattr(p, "baseproduct_id", None)
                    pname = getattr(p, "product_name", None)
                    if not pid:
                        continue
                    rq = f"{pname or ''} {user_query or ''}".strip()
                    extra = rag.retrieve(
                        query=rq,
                        intent="PIS",
                        baseproduct_id=pid,
                        product_name=pname,
                        top_k=20,
                    )
                    rag_chunks.extend(list(extra or []))
                pis_only = [c for c in rag_chunks if _pis_chunk_matches_product(c)]
                if not pis_only:
                    pis_only = [c for c in rag_chunks if _pis_or_brochure_matches_product(c)]
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug("PIS retry retrieve skipped: %s", e)
        if pis_only:
            # When multiple variants are resolved (e.g. Softtouch Gloss + Softtouch Matte),
            # tighten by shared stem tokens so we don't pull unrelated "Gloss/Matte" Allwood SKUs.
            if products_to_use and len(products_to_use) >= 2:
                try:
                    stop = {"gloss", "matte", "matt", "base", "hardener", "sealer", "clear", "white", "kit", "interior", "exterior", "pu", "1k", "2k"}
                    names = [
                        str(getattr(p, "product_name", "") or "").lower()
                        for p in products_to_use
                        if getattr(p, "product_name", None)
                    ]
                    toks = []
                    for nm in names:
                        toks.append({t for t in re.findall(r"[a-z0-9]{2,32}", nm) if len(t) >= 4 and t not in stop})
                    common = set.intersection(*toks) if toks else set()
                    if common:
                        filtered = []
                        for c in pis_only:
                            blob = " ".join(
                                [
                                    str(getattr(c, "product_name", "") or ""),
                                    str(getattr(c, "file_name", "") or ""),
                                ]
                            ).lower()
                            if all(t in blob for t in common):
                                filtered.append(c)
                        if filtered:
                            pis_only = filtered
                except Exception:
                    pass
            rag_chunks = pis_only
        elif products_to_use and any(i in ("PRODUCT_INFO", "PIS") for i in intents):
            names_upper_fb = set()
            ids_set_fb = set()
            for p in products_to_use:
                nm = (getattr(p, "product_name", None) or "") or ""
                if nm:
                    names_upper_fb.add(nm.upper())
                pidx = getattr(p, "baseproduct_id", None)
                if pidx:
                    s = str(pidx).strip()
                    ids_set_fb.add(s)
                    names_upper_fb.add(s.upper())
            filtered_fb = []
            for c in _rag_snap:
                ch_name = (getattr(c, "product_name", None) or "").upper()
                payload = getattr(c, "payload", None) or {}
                payload_id = str(payload.get("baseproduct_id") or payload.get("product_id") or "").strip()
                if payload_id and payload_id in ids_set_fb:
                    filtered_fb.append(c)
                    continue
                if ch_name and names_upper_fb and any(
                    n in ch_name or ch_name in n for n in names_upper_fb if n
                ):
                    filtered_fb.append(c)
            rag_chunks = filtered_fb
            if _wants_pis_first(user_query or "") and any(
                i in ("PRODUCT_INFO", "PIS") for i in intents
            ):
                non_warranty = [
                    c
                    for c in rag_chunks
                    if "warranty" not in (getattr(c, "document_type", None) or "").lower()
                ]
                if non_warranty:
                    rag_chunks = non_warranty

    # When we have resolved products and intent was warranty/PIS/product_info, prefer chunks for those products only
    if products_to_use and rag_chunks:
        product_intents = {"WARRANTY", "PRODUCT_INFO", "PIS", "CERTIFICATION", "PITCH"}
        if any(i in product_intents for i in intents):
            names_upper = set()
            ids_set = set()
            for p in products_to_use:
                nm = (getattr(p, "product_name", None) or "") or ""
                if nm:
                    names_upper.add(nm.upper())
                pid = getattr(p, "baseproduct_id", None)
                if pid:
                    names_upper.add(str(pid).upper())
                    ids_set.add(str(pid).strip())
            if names_upper or ids_set:
                filtered = []
                for c in rag_chunks:
                    ch_name = (getattr(c, "product_name", None) or "").upper()
                    payload = getattr(c, "payload", None) or {}
                    payload_id = str(payload.get("baseproduct_id") or payload.get("product_id") or "").strip()
                    # Match by payload baseproduct_id/product_id (e.g. warranty doc of Pure Elegance Soft 941014) or by product name
                    if payload_id and payload_id in ids_set:
                        filtered.append(c)
                        continue
                    if not ch_name:
                        continue
                    if any(n in ch_name or ch_name in n for n in names_upper if n):
                        filtered.append(c)
                if filtered:
                    rag_chunks = filtered

    # Short Prime product names (I50 vs E50 vs D20): drop PIS/brochure/warranty chunks whose metadata
    # refers to a different named product than the user asked for — vector similarity alone is not enough.
    if rag_chunks and products_to_use and any(
        i in {"WARRANTY", "PRODUCT_INFO", "PIS", "CERTIFICATION"} for i in intents
    ):
        from backend.app.kb.prime_product_name import filter_rag_chunks_by_prime_product_name

        rag_chunks = filter_rag_chunks_by_prime_product_name(
            rag_chunks,
            user_query or "",
            products_to_use,
        )

    # Multi-variant (same stem) cleanup: for queries like "Soft Touch 1K PU products",
    # retrieval can pull other Allwood "Gloss/Matte" PIS docs due to shared tokens.
    # Keep only chunks that contain the shared stem token(s) across resolved products (e.g. "softtouch").
    if rag_chunks and products_to_use and len(products_to_use) >= 2 and any(i in {"PRODUCT_INFO", "PIS"} for i in intents):
        try:
            stop = {"gloss", "matte", "matt", "base", "hardener", "sealer", "clear", "white", "kit", "interior", "exterior", "pu", "1k", "2k"}
            names = [
                str(getattr(p, "product_name", "") or "").lower()
                for p in products_to_use
                if getattr(p, "product_name", None)
            ]
            toks = []
            for nm in names:
                toks.append({t for t in re.findall(r"[a-z0-9]{2,32}", nm) if len(t) >= 4 and t not in stop})
            common = set.intersection(*toks) if toks else set()
            if common:
                filtered = []
                for c in rag_chunks:
                    payload = getattr(c, "payload", None) or {}
                    doc_id = payload.get("document_id") if isinstance(payload, dict) else ""
                    blob = " ".join(
                        [
                            str(getattr(c, "product_name", "") or ""),
                            str(getattr(c, "file_name", "") or ""),
                            str(doc_id or ""),
                        ]
                    ).lower()
                    if all(t in blob for t in common):
                        filtered.append(c)
                if filtered:
                    rag_chunks = filtered
        except Exception:
            pass

    # Certification intent: prioritize chunks from cert docs we have (certification, tds, msds)
    if rag_chunks and "CERTIFICATION" in intents:
        cert_doc_types = {"certification", "tds", "msds"}
        rag_chunks = sorted(
            rag_chunks,
            key=lambda c: (0 if (getattr(c, "document_type", "") or "").lower() in cert_doc_types else 1),
        )

    # Fallback: when comparison intent got little or no data, try the other comparison source so the LLM can still answer.
    if products_deduped:
        has_internal = any(k.startswith("internal_comparison_") and v for k, v in json_results.items())
        has_competitor = (
            any(k.startswith("competitor_mapping_") and v for k, v in json_results.items())
            or json_results.get("competitor_mapping_by_competitor")
            or json_results.get("flipbook_named_competitor_acme_skus")
        )
        has_flipbook = (
            any(k.startswith("competitor_comparison_") and v for k, v in json_results.items())
            or bool(json_results.get("flipbook_named_competitor_acme_skus"))
        )
        if "INTERNAL_COMPARISON" in intents and not has_internal:
            for p in products_deduped[:3]:
                pid = getattr(p, "baseproduct_id", None)
                pname = getattr(p, "product_name", None)
                if not pid:
                    continue
                ids = _ids_for_product(p, name_to_ids)
                comp_map = []
                for product_id in ids:
                    comp_map.extend(json_store.get_competitor_mapping(product_id, pname) or [])
                if comp_map:
                    json_results.setdefault(f"competitor_mapping_{pid}", []).extend(comp_map)
                    comp_comp = []
                    for product_id in ids:
                        comp_comp.extend(json_store.get_competitor_comparison(product_id, pname) or [])
                    if comp_comp:
                        json_results.setdefault(f"competitor_comparison_{pid}", []).extend(comp_comp)
                    break
        if "COMPETITOR_COMPARISON" in intents and not (has_competitor or has_flipbook):
            for p in products_deduped[:3]:
                pid = getattr(p, "baseproduct_id", None)
                pname = getattr(p, "product_name", None)
                if not pid:
                    continue
                ids = _ids_for_product(p, name_to_ids)
                internal = _merge_json_rows_for_ids(ids, json_store.get_internal_comparison)
                if internal:
                    json_results.setdefault(f"internal_comparison_{pid}", []).extend(internal)
                    break

    # Flipbook rows include specs/coverage — use when Qdrant returns nothing or strict PIS post-filter clears all chunks
    if any(i in ("PRODUCT_INFO", "PIS") for i in intents) and products_deduped:
        import logging
        _log_fb = logging.getLogger(__name__)
        for p in products_deduped[:2]:
            pid = getattr(p, "baseproduct_id", None)
            pname = getattr(p, "product_name", None)
            if not pid:
                continue
            key = f"product_specs_flipbook_{pid}"
            if json_results.get(key):
                continue
            try:
                fb_rows = json_store.get_competitor_comparison(str(pid), pname)
                if fb_rows:
                    json_results[key] = fb_rows[:2]
            except Exception as e:
                _log_fb.debug("product_specs_flipbook prefetch: %s", e)

    if (
        any(i in ("PRODUCT_INFO", "PIS") for i in intents)
        and products_deduped
        and not rag_chunks
    ):
        import logging
        _log_r = logging.getLogger(__name__)
        try:
            p0 = products_deduped[0]
            pid = getattr(p0, "baseproduct_id", None)
            pname = getattr(p0, "product_name", None)
            from backend.app.query_signals import enrich_rag_query, query_asks_usage_or_application_instructions

            if query_asks_usage_or_application_instructions(user_query or ""):
                rq = enrich_rag_query(
                    user_query or "",
                    resolved_products=products_deduped,
                    usage_context=True,
                )
            else:
                rq = ((user_query or "").strip() + " " + (pname or "") + " coverage spread PIS").strip()
            extra_gen = rag.retrieve(
                query=rq,
                intent="GENERAL",
                baseproduct_id=pid,
                product_name=pname,
                top_k=12,
            )
            nonempty = [c for c in (extra_gen or []) if (getattr(c, "text", None) or "").strip()]
            rag_chunks.extend(nonempty)
            if nonempty:
                _log_r.info(
                    "RAG fallback: GENERAL added %d chunk(s) for PRODUCT_INFO (no chunks after PIS/brochure filter).",
                    len(nonempty),
                )
        except Exception as e:
            _log_r.debug("GENERAL RAG fallback skipped: %s", e)

    rag_chunks = _dedupe_rag_chunks_preserve_order(rag_chunks)
    state.retrieval_plan = plan
    state.json_results = json_results
    state.rag_chunks = rag_chunks

    # General hierarchy from product catalog (what products, how many subbrands, list products, etc.)
    # Use stripped query so "For CALISTA EVER WASH: which shades" does not widen to whole subbrand.
    hierarchy_data = None
    q_for_hierarchy = _strip_product_scope_prefix(user_query or "") or (user_query or "")
    q_for_hierarchy_lower = q_for_hierarchy.lower()
    if hasattr(catalog, "get_products_for_query_criteria"):
        _catalog_criteria_for_hierarchy = catalog.get_products_for_query_criteria(q_for_hierarchy)
    else:
        _catalog_criteria_for_hierarchy = {
            "criteria_type": "all",
            "criteria_label": "all products",
            "products": [],
            "count": 0,
        }
    _hierarchy_from_catalog_criteria = (
        _catalog_criteria_for_hierarchy.get("criteria_type") in ("subbrand", "category", "subcategory")
        and int(_catalog_criteria_for_hierarchy.get("count") or 0) > 0
    )
    general_phrases = (
        LX.WHAT_PRODUCTS,
        LX.WHICH_PRODUCTS,
        LX.LIST_OF_PRODUCTS,
        "how many products",
        "products do we have",
        LX.PRODUCTS_DOES_ACME_PAINTS_HAVE,
        "products do you have",
        "products do we offer",
        "products do you offer",
        LX.DO_WE_OFFER,
        LX.DO_YOU_OFFER,
        LX.WHAT_DO_WE_OFFER,
        LX.WHAT_DO_YOU_OFFER,
        "what does acme paints offer",
        "does acme offer",
        "acme offer",
        "what does acme offer",
        "products does acme",
        "products under",
        "what are the products under",
        "list products under",
        LX.HOW_MANY_SUBBRANDS,
        LX.LIST_OF_SUBBRANDS,
        LX.PRODUCT_RANGE,
        "general product",
        LX.PRIME_RANGE,
        LX.TELL_ME_ABOUT_PRIME,
        LX.PRODUCT_RANGE_FOR,
        "subbrand",
        "subbrands",
        LX.SUBBRAND_OVERVIEW,
        LX.WHAT_SUBBRANDS,
        LX.WHICH_SUBBRANDS,
        "your subbrands",
        "offer subbrands",
        "variety of subbrands",
        "range of subbrands",
        "acme paints subbrands",
        LX.MAJOR_SUBBRANDS,
        "tell me about subbrands",
        LX.PRODUCT_RANGE_OVERVIEW,
        "range overview",
        "acme paints range",
        "offer a variety",
        LX.CATEGORIES_UNDER,
        LX.SUBCATEGORIES_UNDER,
        LX.CATEGORIES_AND_SUBCATEGORIES,
        LX.WHAT_ARE_THE_CATEGORIES,
    )
    _compete_named = _extract_compete_with_phrase(user_query or "")
    # Comparison + vague "product range" without a pinned subbrand: skip hierarchy (avoids Prime/catalog bleed on One-range asks).
    _comparison_intents = frozenset({"COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "WARRANTY_COMPARISON"})
    if (
        not _compete_named
        and (
            "GENERAL" in intents
            or any(p in q_for_hierarchy_lower for p in general_phrases)
            or _hierarchy_from_catalog_criteria
        )
    ):
        if any(p in q_for_hierarchy_lower for p in general_phrases) or _hierarchy_from_catalog_criteria:
            # Detect what user is asking about (subbrand/category/subcategory) and get matching products
            criteria = _catalog_criteria_for_hierarchy
            subbrand_for_hierarchy = None
            if criteria.get("criteria_type") == "subbrand" and criteria.get("criteria_label"):
                subbrand_for_hierarchy = criteria["criteria_label"]
            elif LX.PRIME_RANGE in q_for_hierarchy_lower or LX.TELL_ME_ABOUT_PRIME in q_for_hierarchy_lower:
                subbrand_for_hierarchy = "Prime"
            _comp_only_vague = (
                bool(set(intents) & _comparison_intents)
                and subbrand_for_hierarchy is None
                and criteria.get("criteria_type") != "subbrand"
            )
            if not _comp_only_vague:
                hierarchy_data = catalog.get_product_hierarchy(subbrand=subbrand_for_hierarchy)
                # Attach criteria so composer can list "products that fall into their criteria"
                if hierarchy_data is not None:
                    hierarchy_data["criteria_type"] = criteria.get("criteria_type", "all")
                    hierarchy_data["criteria_label"] = criteria.get("criteria_label", "all products")
                    hierarchy_data["criteria_products"] = criteria.get("products", [])
                    hierarchy_data["criteria_count"] = criteria.get("count", 0)

    # Final compare-two pass (typo-normalized) so intent order + flag stay correct even if earlier step missed
    _fnq = _normalize_compare_query(user_query or "")
    if _query_compare_two_entities(_fnq):
        json_results["compare_two_full_retrieval"] = True
        if _compare_two_is_internal_acme_only(user_query or "", resolved_products):
            json_results["compare_two_internal_acme_only"] = True
        _cmp3s = frozenset({"WARRANTY_COMPARISON", "COMPETITOR_COMPARISON", "INTERNAL_COMPARISON", "PRODUCT_INFO"})
        if json_results.get("compare_two_internal_acme_only"):
            intents = [
                "INTERNAL_COMPARISON",
                "PRODUCT_INFO",
                "WARRANTY_COMPARISON",
            ] + [i for i in intents if i not in _cmp3s]
        else:
            intents = [
                "COMPETITOR_COMPARISON",
                "INTERNAL_COMPARISON",
                "WARRANTY_COMPARISON",
            ] + [i for i in intents if i not in _cmp3s]

    _pack_intent_q = (_strip_product_scope_prefix(intent_query) or intent_query or user_query or "").strip().lower()
    if (
        _query_needs_pricing_for_pack_sizes(_pack_intent_q)
        and (resolved_products or state.last_products)
        and "PRICING" not in intents
    ):
        intents = ["PRICING"] + [i for i in intents if i != "PRICING"]

    state.detected_intents = intents
    if intents:
        state.last_intent = intents[0]

    # Paint quantity question with no product named in the query (catalog used a default sample SKU)
    generic_paint_quantity_example = False
    multi_part_paint_query = False
    category_product_clarification = False
    try:
        q_flags = (original_user_query if original_user_query is not None else user_query) or ""
        _gq = q_flags.lower()
        if is_paint_quantity_or_area_query(_gq):
            explicit_products = catalog.resolve_products(q_flags, state)
            if not explicit_products:
                generic_paint_quantity_example = True
        from backend.app.query_signals import query_has_paint_quantity_and_coats

        multi_part_paint_query = query_has_paint_quantity_and_coats(q_flags)
    except Exception:
        pass

    # Catalog resolution alone can be empty on anaphoric follow-ups ("its warranty") while
    # `products_deduped` already contains session `last_products` fallback used for RAG.
    # Composer and session memory must see those products — do not leave `resolved_products` empty.
    effective_resolved_products: List[Any] = (
        list(products_deduped) if products_deduped else list(resolved_products or [])
    )

    try:
        from backend.app.query_signals import query_needs_category_product_clarification

        q_flags = (original_user_query if original_user_query is not None else user_query) or ""
        q_for_clarification = _strip_product_scope_prefix(user_query or "") or q_flags
        category_product_clarification = query_needs_category_product_clarification(
            q_for_clarification,
            effective_resolved_products,
            _catalog_criteria_for_hierarchy,
        )
    except Exception:
        category_product_clarification = False

    if category_product_clarification:
        _jr = json_results or {}
        _has_shade_json = any(
            (k.startswith("collection_shades_") or k.startswith("shade_lookup_"))
            and isinstance(v, dict)
            and v.get("found")
            for k, v in _jr.items()
        )
        if _has_shade_json and "SHADES_BASES" in intents:
            category_product_clarification = False
        else:
            effective_resolved_products = []
            products_deduped = []
            rag_chunks = []

    state.resolved_products = effective_resolved_products

    from backend.app.warranty_query import warranty_query_summary_only

    _warranty_summary_only = (
        "WARRANTY" in intents
        and len(intents) == 1
        and _explicit_warranty_ask(user_query or "")
        and warranty_query_summary_only(user_query or "", explicit_warranty=True)
    )
    if _warranty_summary_only and rag_chunks:
        try:
            from backend.app.warranty_query import rag_warranty_chunk_is_schedule_table

            rag_chunks = [
                c
                for c in rag_chunks
                if not rag_warranty_chunk_is_schedule_table(getattr(c, "text", None) or "")
            ]
        except Exception:
            pass

    if products_deduped and len(products_deduped) == 1:
        from backend.app.kb.json_store import filter_json_rows_for_resolved_products, resolved_products_align_with_query

        _filter_by_product = resolved_products_align_with_query(products_deduped, user_query or "")
        for key in list(json_results.keys()):
            if not isinstance(json_results.get(key), list):
                continue
            if key == "structured_facts_query" and not _filter_by_product:
                continue
            if key.startswith(
                ("structured_facts_", "shades_bases_", "product_specs_flipbook_")
            ) or (key == "structured_facts_query" and _filter_by_product):
                json_results[key] = filter_json_rows_for_resolved_products(
                    json_results[key], products_deduped, user_query=user_query or ""
                )
        if rag_chunks:
            from backend.app.kb.json_store import _product_name_matches

            filtered_rag = []
            display_names = [
                (getattr(p, "product_name", None) or "").strip()
                for p in products_deduped
                if getattr(p, "product_name", None)
            ]
            for c in rag_chunks:
                cname = (getattr(c, "product_name", None) or "").strip()
                if not cname:
                    filtered_rag.append(c)
                    continue
                if any(_product_name_matches(nm, {"product_name": cname}) for nm in display_names):
                    filtered_rag.append(c)
            if filtered_rag:
                rag_chunks = filtered_rag

    # Final safeguard for multi-variant queries (e.g. "Soft Touch 1K PU products"):
    # keep only chunks that contain the shared stem token(s) across resolved products (usually the family name).
    if rag_chunks and products_deduped and len(products_deduped) >= 2 and any(i in ("PRODUCT_INFO", "PIS") for i in intents):
        try:
            stop = {"gloss", "matte", "matt", "base", "hardener", "sealer", "clear", "white", "kit", "interior", "exterior", "pu", "1k", "2k"}
            names = [
                (getattr(p, "product_name", None) or "").lower()
                for p in products_deduped
                if getattr(p, "product_name", None)
            ]
            toks = []
            for nm in names:
                toks.append({t for t in re.findall(r"[a-z0-9]{2,32}", nm) if len(t) >= 4 and t not in stop})
            common = set.intersection(*toks) if toks else set()
            if common:
                filtered = []
                for c in rag_chunks:
                    payload = getattr(c, "payload", None) or {}
                    doc_id = payload.get("document_id") if isinstance(payload, dict) else ""
                    blob = " ".join(
                        [
                            str(getattr(c, "product_name", "") or ""),
                            str(getattr(c, "file_name", "") or ""),
                            str(doc_id or ""),
                        ]
                    ).lower()
                    if all(t in blob for t in common):
                        filtered.append(c)
                if filtered:
                    rag_chunks = filtered
        except Exception:
            pass

    resolved = {
        "intents": intents,
        "resolved_products": effective_resolved_products,
        "retrieval_plan": plan,
        "json_results": json_results,
        "rag_chunks": rag_chunks,
        "hierarchy_data": hierarchy_data,
        "user_query": _raw_user_query or user_query or "",
        "generic_paint_quantity_example": generic_paint_quantity_example,
        "multi_part_paint_query": multi_part_paint_query,
        "category_product_clarification": category_product_clarification,
        "category_product_criteria": (
            _catalog_criteria_for_hierarchy if category_product_clarification else None
        ),
        "used_pending_competitor_terms": used_pending_competitor_terms,
        "warranty_summary_only": _warranty_summary_only,
        "pricing_availability_only": bool(
            _query_needs_pricing_for_pack_sizes(_pack_intent_q) and not _query_requests_monetary_prices(_pack_intent_q)
        ),
        "reverse_feature_lookup": bool(json_results.get("reverse_feature_lookup_query")),
    }
    # When user asked about a specific product but nothing matched, signal composer to say "not in catalog"
    # even if generic RAG returned unrelated chunks.
    if (
        ("PRODUCT_INFO" in intents or "GENERAL" in intents)
        and not effective_resolved_products
        and hierarchy_data is None
        and _query_asks_about_specific_product(user_query)
        and not is_reverse_product_lookup_query(user_query or "")
        and not (json_results.get("reverse_feature_lookup_query") or [])
    ):
        resolved["product_not_found"] = True
        try:
            frag = _extract_requested_product_phrase(user_query or "")
            suggestions = catalog.suggest_similar_product_names(frag or (user_query or ""), max_results=5)
            if suggestions:
                resolved["product_not_found_suggestions"] = suggestions
        except Exception:
            pass
    return state, resolved
