"""Coreference resolution for contextual conversation tracking.

Resolves pronouns and implicit references to products using conversation memory.
Uses pattern-based detection (no LLM cost) for common coreference patterns.

Examples:
    - "What about its warranty?" -> resolves "its" to current_product
    - "Compare both" -> resolves "both" to last 2 products in history
    - "How much does it cost?" -> resolves "it" to current_product
    - "Tell me about the other one" -> resolves to previous product
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional, List

from backend.src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)


@dataclass
class ResolvedQuery:
    """Result of coreference resolution.

    Contains the resolved query with product context and metadata
    about what was resolved.
    """

    # Original query from user
    original_query: str

    # Query with product context injected (may be same as original)
    resolved_query: str

    # Product resolved from memory (None if detected in query or no resolution)
    resolved_product: Optional[str] = None

    # Whether this is a comparison query
    is_comparison: bool = False

    # Products to compare (if is_comparison is True)
    comparison_products: List[str] = None

    # Resolution method for logging/debugging
    resolution_method: Optional[str] = None

    def __post_init__(self):
        if self.comparison_products is None:
            self.comparison_products = []


class CoreferenceResolver:
    """Resolves pronouns and implicit references to products.

    Pattern-based resolution (no LLM cost) for:
    - Anaphoric references: "it", "its", "this product", "that one"
    - Comparison references: "both", "compare", "difference between"
    - Topic continuation: "What about...", "Also...", "And the..."
    - Implicit follow-ups: Questions without product but with topic (warranty, pricing, etc.)
    """

    # Patterns that indicate comparison query
    # Note: Includes common typos for "compare" (comapre, compre, comare, etc.)
    COMPARISON_PATTERNS = [
        r"\bboth\b",
        r"\bcompare\b",
        r"\bcomapre\b",  # typo: swapped 'a' and 'p'
        r"\bcompre\b",  # typo: missing 'a'
        r"\bcomare\b",  # typo: missing 'p'
        r"\bcompar\b",  # typo: missing 'e'
        r"\bcomparison\b",
        r"\bdifference\s*(between|of)?\b",
        r"\bvs\.?\b",
        r"\bversus\b",
        r"\bwhich\s+(one\s+)?(is\s+)?(better|best)\b",
        r"\bcompared\s+to\b",
    ]

    # Patterns that indicate anaphoric reference (pronoun referring to product)
    ANAPHORIC_PATTERNS = [
        r"\bit\b",
        r"\bits\b",
        r"\bthis\s+product\b",
        r"\bthat\s+product\b",
        r"\bthe\s+product\b",
        r"\bthis\s+one\b",
        r"\bthat\s+one\b",
    ]

    # Patterns that indicate topic continuation (follow-up question)
    TOPIC_CONTINUATION_PATTERNS = [
        r"^(what\s+about|how\s+about|also|and)\s+",
        r"^(tell\s+me\s+about\s+)?(the\s+)?(warranty|price|pricing|features|specifications|coverage|benefits)",
        r"^(what\s+is|what\'s|whats)\s+(the\s+)?(warranty|price|pricing|cost)",
        # Conditional follow-ups (what if, and if, but if)
        r"^(what\s+if|and\s+if|but\s+if|or\s+if)\s+",
        r"^(and\s+)?(what|how)\s+(should|do|would|can)\s+i\s+",
        r"^(what\s+do\s+i|how\s+do\s+i|how\s+can\s+i)\s+",
        r"^(what\s+if\s+i\s+want\s+to)\s+",
    ]

    # Patterns for "the other one" / previous product
    PREVIOUS_PRODUCT_PATTERNS = [
        r"\bthe\s+other\s+(one|product)\b",
        r"\bprevious\s+(one|product)\b",
        r"\bfirst\s+(one|product)\b",
    ]

    # Intent keywords that suggest a follow-up about current product
    INTENT_KEYWORDS = [
        # Pricing keywords
        "warranty",
        "price",
        "pricing",
        "mrp",  # Maximum Retail Price - common in India
        "cost",
        "rate",  # Common pricing term
        # Feature keywords
        "features",
        "specifications",
        "specs",
        "coverage",
        "benefits",
        "application",
        "usage",
        "how to",
        "where to",
        "availability",
        "pack size",  # Common follow-up about product
        "litre",  # Pack sizes
        "liter",
        # PITCH/Sales keywords (Claude-level context retention)
        "pitch",
        "sell",
        "selling",
        "explain",
        "tell them",
        "tell the",
        "convince",
        "contractor",
        "dealer",
        "client",
        "customer",
        "close",
        "usp",
        "talking points",
        "key points",
    ]

    def __init__(self):
        # Compile patterns for efficiency
        self._comparison_re = re.compile(
            "|".join(self.COMPARISON_PATTERNS), re.IGNORECASE
        )
        self._anaphoric_re = re.compile(
            "|".join(self.ANAPHORIC_PATTERNS), re.IGNORECASE
        )
        self._topic_continuation_re = re.compile(
            "|".join(self.TOPIC_CONTINUATION_PATTERNS), re.IGNORECASE
        )
        self._previous_product_re = re.compile(
            "|".join(self.PREVIOUS_PRODUCT_PATTERNS), re.IGNORECASE
        )

    def resolve(
        self,
        query: str,
        detected_product: Optional[str],
        memory: Optional[ConversationMemory],
    ) -> ResolvedQuery:
        """Resolve query with memory context.

        Args:
            query: User's original query
            detected_product: Product detected by classifier (if any)
            memory: Conversation memory with product history

        Returns:
            ResolvedQuery with resolved product and query context
        """
        query_lower = query.lower().strip()

        # When the query uses anaphoric reference ("its", "it") or topic continuation
        # ("what is the warranty?", "what is its coverage?"), "its" refers to the
        # most recently discussed product. Prefer memory.current_product over
        # classifier-detected product so we don't mix in a wrong product (e.g.
        # classifier fuzzy-matching "its" or "coverage" to Wall N Roof 10 when
        # the user meant Calista Ever Clear).
        if detected_product and memory and memory.current_product:
            has_anaphoric = self._anaphoric_re.search(query_lower)
            has_topic_cont = self._topic_continuation_re.search(query_lower)
            has_implicit = self._is_implicit_followup(query_lower)
            if has_anaphoric or has_topic_cont or has_implicit:
                # Use memory unless the user explicitly mentioned a different product in the query
                product_explicit_in_query = detected_product.lower() in query_lower
                if not product_explicit_in_query:
                    resolved_query = self._inject_product_context(
                        query, memory.current_product
                    )
                    method = (
                        "anaphoric"
                        if has_anaphoric
                        else "topic_continuation"
                        if has_topic_cont
                        else "implicit_followup"
                    )
                    logger.info(
                        "Resolved anaphoric/topic continuation to current product: %s (over classifier %s)",
                        memory.current_product,
                        detected_product,
                    )
                    return ResolvedQuery(
                        original_query=query,
                        resolved_query=resolved_query,
                        resolved_product=memory.current_product,
                        resolution_method=method,
                    )

        # Check for comparison query with anaphoric reference + new product
        # e.g., "compare IT with Calista Neo Star" - "it" refers to current product
        if detected_product:
            is_comparison = self._is_comparison_query(query_lower)
            has_anaphoric = self._anaphoric_re.search(query_lower)

            if is_comparison and has_anaphoric and memory and memory.current_product:
                # User is comparing current product (via "it/this") with a new product
                # e.g., "compare it with Calista" -> compare [current_product, Calista]
                comparison_products = [memory.current_product, detected_product]
                logger.info(
                    "Resolved anaphoric comparison: 'it' = %s, new = %s",
                    memory.current_product,
                    detected_product,
                )
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=query,
                    resolved_product=memory.current_product,  # "it" resolves to current
                    is_comparison=True,
                    comparison_products=comparison_products,
                    resolution_method="anaphoric_comparison",
                )
            elif is_comparison and has_anaphoric and (not memory or not memory.current_product):
                # Comparison with "it/this" but no memory context - can't resolve "it"
                # Still flag as comparison but with only one product
                logger.warning(
                    "Unresolved anaphoric comparison: 'it' has no referent, only have %s",
                    detected_product,
                )
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=query,
                    resolved_product=detected_product,
                    is_comparison=True,
                    comparison_products=[detected_product],  # Only one product known
                    resolution_method="unresolved_anaphoric_comparison",
                )
            elif is_comparison and memory:
                # Comparison without anaphoric - use detected + current from memory
                comparison_products = self._get_comparison_products(
                    detected_product, memory
                )
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=query,
                    resolved_product=detected_product,
                    is_comparison=True,
                    comparison_products=comparison_products,
                    resolution_method="explicit_comparison",
                )
            elif is_comparison:
                # Comparison without memory context - just the detected product
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=query,
                    resolved_product=detected_product,
                    is_comparison=True,
                    comparison_products=[detected_product],
                    resolution_method="partial_comparison",
                )
            return ResolvedQuery(
                original_query=query,
                resolved_query=query,
                resolved_product=detected_product,
                resolution_method="classifier_detected",
            )

        # No product detected - try to resolve from memory
        if not memory or not memory.current_product:
            # No memory context available
            return ResolvedQuery(
                original_query=query,
                resolved_query=query,
                resolution_method="no_memory",
            )

        # Check for comparison query
        if self._is_comparison_query(query_lower):
            comparison_products = memory.get_comparison_products()
            if comparison_products:
                logger.info(
                    "Resolved comparison query to products: %s",
                    comparison_products,
                )
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=query,
                    is_comparison=True,
                    comparison_products=comparison_products,
                    resolution_method="memory_comparison",
                )

        # Check for "the other one" / previous product
        if self._previous_product_re.search(query_lower):
            previous = self._get_previous_product(memory)
            if previous:
                resolved_query = self._inject_product_context(query, previous)
                logger.info(
                    "Resolved 'other/previous' to: %s", previous
                )
                return ResolvedQuery(
                    original_query=query,
                    resolved_query=resolved_query,
                    resolved_product=previous,
                    resolution_method="previous_product",
                )

        # Check for anaphoric reference (it, this product, etc.)
        if self._anaphoric_re.search(query_lower):
            resolved_query = self._inject_product_context(
                query, memory.current_product
            )
            logger.info(
                "Resolved anaphoric reference to: %s", memory.current_product
            )
            return ResolvedQuery(
                original_query=query,
                resolved_query=resolved_query,
                resolved_product=memory.current_product,
                resolution_method="anaphoric",
            )

        # Check for topic continuation (what about, also, etc.)
        if self._topic_continuation_re.search(query_lower):
            resolved_query = self._inject_product_context(
                query, memory.current_product
            )
            logger.info(
                "Resolved topic continuation to: %s", memory.current_product
            )
            return ResolvedQuery(
                original_query=query,
                resolved_query=resolved_query,
                resolved_product=memory.current_product,
                resolution_method="topic_continuation",
            )

        # Check for implicit follow-up (intent keyword without product)
        if self._is_implicit_followup(query_lower):
            resolved_query = self._inject_product_context(
                query, memory.current_product
            )
            logger.info(
                "Resolved implicit follow-up to: %s", memory.current_product
            )
            return ResolvedQuery(
                original_query=query,
                resolved_query=resolved_query,
                resolved_product=memory.current_product,
                resolution_method="implicit_followup",
            )

        # No resolution possible
        return ResolvedQuery(
            original_query=query,
            resolved_query=query,
            resolution_method="no_match",
        )

    def _is_comparison_query(self, query_lower: str) -> bool:
        """Check if query is asking for comparison."""
        return bool(self._comparison_re.search(query_lower))

    def _get_comparison_products(
        self, new_product: str, memory: ConversationMemory
    ) -> List[str]:
        """Get products to compare when new product is mentioned.

        If user mentions a new product in comparison context,
        compare with current product from memory.
        """
        if memory.current_product and memory.current_product != new_product:
            return [memory.current_product, new_product]
        return memory.get_comparison_products()

    def _get_previous_product(
        self, memory: ConversationMemory
    ) -> Optional[str]:
        """Get the product before the current one."""
        if len(memory.product_history) >= 2:
            return memory.product_history[-2]
        return None

    def _is_implicit_followup(self, query_lower: str) -> bool:
        """Check if query is an implicit follow-up about current product.

        Detects queries that mention intent keywords (warranty, price, etc.)
        without mentioning a product - suggests follow-up about current product.
        """
        for keyword in self.INTENT_KEYWORDS:
            if keyword in query_lower:
                # Query contains intent keyword but no product
                # Likely a follow-up about current product
                return True
        return False

    def _inject_product_context(self, query: str, product: str) -> str:
        """Inject product context into query for better retrieval.

        Prepends product name to query to help search find relevant documents.

        Args:
            query: Original query
            product: Product to inject

        Returns:
            Query with product context prepended
        """
        # Don't duplicate if product is already in query
        if product.lower() in query.lower():
            return query

        # Prepend product name for better retrieval
        return f"{product}: {query}"
