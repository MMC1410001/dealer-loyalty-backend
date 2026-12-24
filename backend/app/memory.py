# backend/app/memory.py
"""
ConversationState for router/composer pipeline.
Holds last_products, last intents, and conversation context for follow-ups.
Supports overwrite guardrails: explicit new product/intent in query overrides context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# User/session preference for reply length (persisted on ConversationMemory).
ANSWER_STYLE_SHORT = "short"
ANSWER_STYLE_DETAILED = "detailed"

_SHORT_STYLE_RE = re.compile(
    r"|".join(
        (
            r"\b(?:give|keep|provide|want|need|prefer)\s+(?:me\s+)?(?:a\s+)?short\b",
            r"\bshort\s+answers?\b",
            r"\b(?:be\s+)?(?:brief|concise)\b",
            r"\b(?:keep|make)\s+it\s+(?:short|brief)\b",
            r"\bin\s+(?:one|two|three)\s+lines?\b",
            r"\b(?:one|two)\s+line\s+(?:answer|reply|response)\b",
            r"\bdon'?t\s+(?:be\s+)?verbose\b",
            r"\bno\s+(?:long|lengthy)\s+(?:answers?|explanations?)\b",
            r"\bonly\s+(?:answer|tell)\s+what\s+(?:i|was)\s+asked\b",
            r"\bstick\s+to\s+(?:the\s+)?question\b",
            r"\bto\s+the\s+point\b",
            r"\bno\s+extra\s+(?:details?|sections?|info)\b",
        )
    ),
    re.I,
)

_DETAILED_STYLE_RE = re.compile(
    r"|".join(
        (
            r"\b(?:give|want|need)\s+(?:me\s+)?(?:a\s+)?detailed\b",
            r"\b(?:in\s+)?(?:full\s+)?detail(?:ed)?\b",
            r"\bexplain\s+(?:in\s+)?detail\b",
            r"\bfull\s+details?\b",
            r"\blonger\s+answers?\b",
            r"\bmore\s+details?\b",
            r"\bcomprehensive\s+answer\b",
        )
    ),
    re.I,
)


def detect_answer_style_preference(query: str) -> Optional[str]:
    """Return ``short`` or ``detailed`` when the user sets or requests answer length."""
    q = (query or "").strip()
    if not q:
        return None
    if _DETAILED_STYLE_RE.search(q):
        return ANSWER_STYLE_DETAILED
    if _SHORT_STYLE_RE.search(q):
        return ANSWER_STYLE_SHORT
    return None


def resolve_answer_style_preference(
    query: str, stored: Optional[str] = None
) -> Optional[str]:
    """Merge explicit request in *query* with persisted session preference."""
    explicit = detect_answer_style_preference(query)
    if explicit:
        return explicit
    if stored in (ANSWER_STYLE_SHORT, ANSWER_STYLE_DETAILED):
        return stored
    return None


def _product_token_key(token: str) -> str:
    """Stable key for deduping id|name tokens."""
    t = (token or "").strip()
    if "|" in t:
        return t.split("|", 1)[0].strip().lower()
    return t.lower()


def recent_product_tokens(last_products: Optional[List[Any]], n: int = 1) -> List[str]:
    """Return up to *n* most-recent product tokens (``baseproduct_id|name``).

    ``last_products`` is append-ordered: the last entry is the most recently discussed SKU.
    """
    if not last_products or n <= 0:
        return []
    seq = [str(p).strip() for p in last_products if str(p).strip()]
    if not seq:
        return []
    # Dedupe by id; keep last occurrence (most recent mention wins).
    by_key: Dict[str, str] = {}
    for t in seq:
        by_key[_product_token_key(t)] = t
    ordered = list(by_key.values())
    return ordered[-n:]


def pair_product_tokens(last_products: Optional[List[Any]]) -> List[str]:
    """Last two distinct products (for compare / difference follow-ups)."""
    return recent_product_tokens(last_products, 2)


def tokens_from_product_history(
    product_history: Optional[List[str]], n: int = 2
) -> List[str]:
    """Name-only history entries (most recent last)."""
    if not product_history or n <= 0:
        return []
    names = [str(p).strip() for p in product_history if str(p).strip()]
    return names[-n:]


@dataclass
class ConversationState:
    """State passed through router and composer; persisted per session."""

    # Resolved entities this turn
    resolved_products: List[Any] = field(default_factory=list)  # List[ResolvedProduct]
    detected_intents: List[str] = field(default_factory=list)

    # For follow-ups: last resolved products (ids or names)
    last_products: List[Any] = field(default_factory=list)

    # Last intent / query type (for "what about pricing?")
    last_intent: Optional[str] = None
    last_query_type: Optional[str] = None

    # Raw conversation memory from session (current_product, product_history, etc.)
    session_memory: Optional[Dict[str, Any]] = None

    # Context summary for LLM: product + intent + follow-up (so model doesn't miss context)
    context_summary: Optional[str] = None

    # Accumulated retrieval results per intent/product (filled by router execution)
    retrieval_plan: List[Dict[str, Any]] = field(default_factory=list)
    json_results: Dict[str, List[Dict]] = field(default_factory=dict)
    rag_chunks: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resolved_products": [
                p.__dict__ if hasattr(p, "__dict__") else p for p in self.resolved_products
            ],
            "detected_intents": self.detected_intents,
            "last_products": self.last_products,
            "last_intent": self.last_intent,
            "last_query_type": self.last_query_type,
            "session_memory": self.session_memory,
            "context_summary": self.context_summary,
        }

    @classmethod
    def from_session_memory(cls, session_memory: Optional[Dict] = None) -> "ConversationState":
        """Build state from stored session memory (e.g. MongoDB conversation_memory)."""
        s = cls()
        if session_memory:
            s.session_memory = session_memory
            # Prefer explicit last_products from memory if set (router persists full list)
            s.last_products = session_memory.get("last_products", [])[-5:] or []
            if not s.last_products:
                s.last_products = session_memory.get("product_history", [])[-3:] or []
            # Keep chronological order (most recent last). ``current_product`` is display-only;
            # do not reorder ``last_products`` from it (stale A was winning over B on follow-ups).
            s.last_intent = session_memory.get("last_intent")
            s.last_query_type = session_memory.get("last_query_type")
            s.context_summary = _build_context_summary(session_memory)
        return s


def _build_context_summary(memory: Dict[str, Any]) -> Optional[str]:
    """Build a structured context summary for LLM to retain cross-turn product/intent context."""
    parts = []
    if memory.get("current_product"):
        parts.append(f"Current product: {memory['current_product']}")
    if memory.get("product_history") and len(memory["product_history"]) > 1:
        recent = memory["product_history"][-4:]
        parts.append(f"Products discussed: {', '.join(recent)}")
    if memory.get("comparison_set"):
        parts.append(f"Comparison set: {', '.join(memory['comparison_set'])}")
    if memory.get("last_intent"):
        parts.append(f"Last topic: {memory['last_intent']}")
    last_q = (memory.get("last_question") or "").strip()
    if last_q:
        parts.append(f"Last question: \"{last_q[:220]}\"")
    last_a = (memory.get("last_answer_snippet") or "").strip()
    if last_a:
        parts.append(f"Your last answer covered: {last_a[:320]}")
    style = memory.get("answer_style_preference")
    if style == ANSWER_STYLE_SHORT:
        parts.append("User prefers SHORT answers: answer only what was asked; no extra sections")
    elif style == ANSWER_STYLE_DETAILED:
        parts.append("User prefers DETAILED answers when the question warrants depth")
    return " | ".join(parts) if parts else None
