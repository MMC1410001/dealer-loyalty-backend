# backend/app/intent_refinement.py
"""
LLM-based intent refinement for comparison-type queries.
Uses conversation history so the model can resolve nuance (e.g. "compare to competitors" vs "compare our products").
Keyword detection is kept as the first pass; this step optionally refines when comparison intent is ambiguous.
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)

COMPARISON_INTENTS = {"INTERNAL_COMPARISON", "COMPETITOR_COMPARISON", "WARRANTY_COMPARISON"}

# Phrases that mean "list/who are the competitors" -> always COMPETITOR_COMPARISON (no LLM override).
COMPETITOR_LIST_PHRASES = (
    "who are its competition", "who are the competitors", "who are their competitors",
    "who are their competition", "who are their competition in the market", "competition in the market",
    "list competitors", "name the competitors", "name competitors", "list the competitors",
    "what are the competitors", "who is the competition", "who is its competition",
    "its competition", "their competition", "market competition who", "competition in market",
)


def is_explicit_competitor_list_query(query: str) -> bool:
    """True if the query clearly asks for competitor names/list (use current-query intent, not context)."""
    if not query or not query.strip():
        return False
    q = query.lower().strip()
    return any(p in q for p in COMPETITOR_LIST_PHRASES)


def _early_competitor_list_intent(q_lower: str, keyword_intents: List[str]) -> Optional[str]:
    if any(p in q_lower for p in COMPETITOR_LIST_PHRASES) and "COMPETITOR_COMPARISON" in keyword_intents:
        logger.info("Intent refinement: COMPETITOR_COMPARISON (who/list competitors phrase)")
        return "COMPETITOR_COMPARISON"
    return None


def _early_acme_equivalent_intent(query: str, q_lower: str) -> Optional[str]:
    if not re.search(r"\b(acme|acme\s+acme)\s+equivalent\b", q_lower):
        return None
    try:
        from backend.app.router import (
            _extract_equivalent_of_product,
            _extract_leading_competitor_for_acme_equivalent_question,
        )

        if _extract_equivalent_of_product(query) or _extract_leading_competitor_for_acme_equivalent_question(query):
            logger.info("Intent refinement: COMPETITOR_COMPARISON (acme equivalent of competitor product)")
            return "COMPETITOR_COMPARISON"
    except Exception:
        pass
    return None


def _comparison_refinement_allowed(keyword_intents: List[str], q_lower: str) -> bool:
    has_compare_word = "compare" in q_lower or "comparison" in q_lower or "vs " in q_lower or " versus " in q_lower
    comparison_in_keywords = bool(set(keyword_intents) & COMPARISON_INTENTS)
    return comparison_in_keywords or has_compare_word


def refine_comparison_intent_with_llm(
    query: str,
    keyword_intents: List[str],
    conversation_history_text: Optional[str] = None,
    *,
    enabled: bool = True,
) -> Optional[str]:
    """
    Use LLM + conversation context to pick the single best comparison intent when the query is comparison-related.
    Returns one of INTERNAL_COMPARISON, COMPETITOR_COMPARISON, WARRANTY_COMPARISON, or None (keep keyword result).
    """
    if not enabled or not query or not query.strip():
        return None

    try:
        from backend.app.router import _query_compare_two_entities

        if _query_compare_two_entities(query.strip()):
            return None
    except Exception:
        pass

    q_lower = query.lower().strip()
    early = _early_competitor_list_intent(q_lower, keyword_intents)
    if early:
        return early

    early = _early_acme_equivalent_intent(query, q_lower)
    if early:
        return early

    if not _comparison_refinement_allowed(keyword_intents, q_lower):
        return None

    try:
        from backend.src.config.settings import settings
        if not getattr(settings, "GOOGLE_API_KEY", "") or not getattr(settings, "USE_LLM_INTENT_REFINEMENT", True):
            return None
    except Exception:
        return None

    history_block = ""
    if conversation_history_text and conversation_history_text.strip():
        history_block = (
            "\n\nRecent conversation (use this to resolve follow-ups and references like 'their', 'its', 'that product'):\n"
            + conversation_history_text.strip()[:1500]
        )

    prompt = (
        "You are an intent classifier for a paint/products assistant. The user may be comparing:\n"
        "(1) Our own products (e.g. Calista vs Style, One Pure Elegance vs another Acme Paints product) -> internal_comparison\n"
        "(2) Our product to competitors (e.g. Rival Paints equivalent, vs competitors, who are the competitors) -> competitor_comparison\n"
        "(3) Warranty comparison (warranty period vs others, compare warranty terms only) -> warranty_comparison\n\n"
        "Given the user query and any recent conversation, output exactly one label: internal_comparison, competitor_comparison, or warranty_comparison.\n"
        "The user's CURRENT query is the primary signal. Do NOT choose an intent based on the previous conversation topic if the current query clearly asks for something different (e.g. if the current query asks who are the competitors or list competitors -> competitor_comparison even if the previous turn was about product comparison or warranty).\n"
        "Rules:\n"
        "- 'Who are its competition', 'who are the competitors', 'list competitors', 'name the competitors' -> ALWAYS competitor_comparison (user wants competitor NAMES, not warranty).\n"
        "- If the user asks how OUR product compares to COMPETITORS or equivalent/alternatives from other brands, choose competitor_comparison.\n"
        "- If the user compares two or more of OUR products (Acme Paints only), choose internal_comparison.\n"
        "- ONLY if the focus is specifically on warranty PERIOD or warranty TERMS (e.g. warranty vs competitors, compare warranty years), choose warranty_comparison.\n"
        "- Do NOT choose warranty_comparison when the user is asking who the competitors are or to list competitor brands.\n"
        "- Phrases like 'compare to its competitors', 'vs competitors', 'competitor equivalent', 'Rival Paints equivalent' -> competitor_comparison.\n"
        "- Phrases like 'compare Calista and Style', 'difference between One and Prime' (our products) -> internal_comparison.\n\n"
        f"User query: \"{query}\"{history_block}\n\n"
        "Output only one label (internal_comparison, competitor_comparison, or warranty_comparison), nothing else:"
    )

    try:
        from backend.src.config.settings import settings as _settings
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_name = getattr(_settings, "SMALLTALK_LLM_MODEL", "gemini-2.5-flash")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=_settings.GOOGLE_API_KEY,
            temperature=0.0,
            max_output_tokens=32,
        )
        response = llm.invoke(prompt)
        text = (response.content if hasattr(response, "content") else str(response)).strip().lower()
    except Exception as e:
        logger.warning("LLM intent refinement failed, using keyword result: %s", e)
        return None

    # Parse label
    if "competitor_comparison" in text or "competitor comparison" in text:
        logger.info("Intent refinement: COMPETITOR_COMPARISON (from LLM)")
        return "COMPETITOR_COMPARISON"
    if "warranty_comparison" in text or "warranty comparison" in text:
        logger.info("Intent refinement: WARRANTY_COMPARISON (from LLM)")
        return "WARRANTY_COMPARISON"
    if "internal_comparison" in text or "internal comparison" in text:
        logger.info("Intent refinement: INTERNAL_COMPARISON (from LLM)")
        return "INTERNAL_COMPARISON"

    return None
