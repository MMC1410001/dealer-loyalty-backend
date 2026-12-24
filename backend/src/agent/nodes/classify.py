"""Classification node for query intent detection with memory-aware coreference resolution.

Uses the HybridQueryClassifier (Rule + Semantic) for fast, accurate,
cost-efficient classification WITHOUT LLM calls.

Enhanced with:
- Rule-based small-talk detection (no LLM)
- Pattern-based coreference resolution first (no LLM)
- LLM query rewriting only when pattern resolution cannot attach a product
- Entity memory tracking for product context
- Comparison query detection with product history

Resolution order (minimize latency and cost):
1. Classifier detects intent and product (if any)
2. Pattern coreference injects product from memory when possible
3. LLM rewrite only if step 2 could not resolve the product
"""

import logging
import re
from typing import Optional, List

from backend.src.agent.state import AgentState
from backend.src.retrieval.hybrid_classifier import get_hybrid_classifier, QueryIntent, PRODUCT_FAMILIES
from backend.src.agent.memory.coreference import CoreferenceResolver
from backend.src.agent.memory.query_rewriter import get_query_rewriter
from backend.app.guardrails import looks_like_gibberish, detect_smalltalk_intent
from backend.src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)

# If query contains these, skip small-talk and run classifier (avoids product names → greet).
# So we always try RAG (PIS, warranty, flipbook) first; web search only when RAG has no answer.
_SKIP_SMALLTALK_SIGNALS = frozenset({
    "pitch", "pich", "opicth", "sell", "present", "warranty", "price", "compare", "competitor",
    "feature", "msds", "tds", "certificate", "one", "pure", "elegance", "calista", "style",
    "prime", "alldry", "allwood", "elganc", "neostar", "neo", "variants", "matt", "shine",
    "tell", "more", "hdpe", "i50", "i30", "i20", "e10", "pis", "flipbook", "brochure",
})


def _has_product_or_intent_signal(query_lower: str) -> bool:
    """True if query likely asks about a product or intent; then we skip small-talk and use classifier."""
    probe = (query_lower or "")[:4096]
    words = set(re.findall(r"[a-z0-9]{1,64}", probe))
    return bool(words & _SKIP_SMALLTALK_SIGNALS)


def _detect_smalltalk_intent(query: str) -> tuple[Optional[str], str]:
    """Detect greeting/thanks/goodbye/ack/gibberish using rules only (no LLM)."""
    query_lower = query.lower().strip()
    if _has_product_or_intent_signal(query_lower):
        return None, ""
    return detect_smalltalk_intent(query)


def _convert_products_to_families(product_names: List[str]) -> List[str]:
    """Convert product names to their family names.

    Args:
        product_names: List of product names (e.g., ["Style Power Bright", "Calista Ever Clear"])

    Returns:
        List of unique family names in TITLE CASE (e.g., ["Style", "Calista"])
        to match Qdrant's product_family field format.
    """
    families = []
    for product in product_names:
        product_lower = product.lower()
        for family, products in PRODUCT_FAMILIES.items():
            if any(p in product_lower or product_lower in p for p in products):
                # Convert to title case to match Qdrant's format
                family_title = family.title()
                if family_title not in families:
                    families.append(family_title)
                break
        else:
            # If no exact match found, try to extract family from the start of product name
            # e.g., "Style Power Bright" -> "Style"
            for family_key in PRODUCT_FAMILIES.keys():
                if product_lower.startswith(family_key):
                    family_title = family_key.title()
                    if family_title not in families:
                        families.append(family_title)
                    break
    return families

# Singleton coreference resolver
_resolver: Optional[CoreferenceResolver] = None


def get_resolver() -> CoreferenceResolver:
    """Get or create singleton CoreferenceResolver instance."""
    global _resolver
    if _resolver is None:
        _resolver = CoreferenceResolver()
    return _resolver


def classify_node(state: AgentState) -> dict:
    """Classify the query intent using Hybrid Classifier with memory-aware coreference resolution.

    This node:
    1. Classifies query type (pricing, warranty, pis, brochure, comparison, general)
    2. Detects product name and family
    3. Resolves coreferences using conversation memory (e.g., "its warranty" -> "Calista warranty")
    4. Updates entity memory with new product context

    NO LLM CALLS - uses fast rule-based + semantic router for cost efficiency.

    Args:
        state: Current agent state with query and optional conversation_memory.

    Returns:
        Updated state fields including resolved query and updated memory.
    """
    query = state["query"]
    memory_dict = state.get("conversation_memory")

    # Early heuristic: clearly gibberish input -> greet immediately (no RAG, no override)
    if looks_like_gibberish(query or ""):
        log_entries = [
            "-" * 40,
            "NODE: CLASSIFY (with Memory)",
            "-" * 40,
            f"Input Query: {query}",
            "Gibberish detected (heuristic) -> route to greet",
        ]
        return {
            "query_type": "greeting",
            "query_intent": "gibberish",
            "classification_confidence": 1.0,
            "classification_reasoning": "Gibberish (heuristic)",
            "classification_method": "heuristic",
            "resolved_query": query,
            "detected_product": None,
            "detected_product_family": None,
            "comparison_products": [],
            "is_comparison_query": False,
            "current_node": "classify",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: CLASSIFY (with Memory)",
        "-" * 40,
        f"Input Query: {query}",
    ]

    try:
        # Step 0: Check for confirmation responses (yes/no/ok) with memory context
        # These should continue the previous conversation context, not be treated as out-of-scope
        query_lower = query.lower().strip().rstrip("!?.,")
        is_confirmation = query_lower in {"yes", "no", "ok", "sure", "yeah", "yep", "nope", "correct", "right"}

        if is_confirmation and memory_dict:
            # User is responding to a clarifying question - use memory context
            memory = ConversationMemory.from_dict(memory_dict)
            if memory.current_product or memory.comparison_set:
                # Expand the confirmation to include context
                if memory.comparison_set:
                    # User confirmed a comparison request
                    expanded_query = f"Compare {' and '.join(memory.comparison_set)}"
                    log_entries.append(f"Confirmation detected: '{query}' -> '{expanded_query}'")
                    query = expanded_query
                elif memory.current_product:
                    # User confirmed about current product
                    if memory.last_intent:
                        expanded_query = f"{memory.last_intent} for {memory.current_product}"
                    else:
                        expanded_query = f"Tell me about {memory.current_product}"
                    log_entries.append(f"Confirmation detected: '{query}' -> '{expanded_query}'")
                    query = expanded_query
                logger.info("Expanded confirmation '%s' to '%s' using memory context", state["query"], query)

        # Step 1: Small-talk detection (greeting/thanks/goodbye/gibberish)
        # Skip small-talk routing for confirmation replies so they keep context.
        # When LLM says "gibberish", still try RAG first for short product-like queries.
        if not is_confirmation:
            smalltalk_label, smalltalk_source = _detect_smalltalk_intent(query)
            if smalltalk_label:
                # Don't send to greet if it's "gibberish" but query could be a product name/code
                # (so we search PIS, warranty, flipbook first; web search only if RAG fails).
                # Only override when query has a digit (e.g. product code) or product/intent signal —
                # do NOT override for random character strings with no meaning.
                q_probe = (query or "")[:128]
                is_gibberish_but_product_like = (
                    smalltalk_label == "gibberish"
                    and len(query.strip()) <= 35
                    and re.search(r"[a-zA-Z]{1,64}", q_probe, re.IGNORECASE)
                    and (re.search(r"\d", q_probe) or _has_product_or_intent_signal(query_lower))
                )
                if not is_gibberish_but_product_like:
                    log_entries.extend([
                        f"Small-talk detected: {smalltalk_label} (source={smalltalk_source})",
                    ])
                    return {
                        "query_type": "greeting",
                        "query_intent": smalltalk_label,
                        "classification_confidence": 1.0,
                        "classification_reasoning": f"Small-talk: {smalltalk_label}",
                        "classification_method": smalltalk_source or "rule",
                        "resolved_query": query,
                        "detected_product": None,
                        "detected_product_family": None,
                        "comparison_products": [],
                        "is_comparison_query": False,
                        "current_node": "classify",
                        "pipeline_log": state.get("pipeline_log", []) + log_entries,
                    }
                log_entries.append("Gibberish overridden: short product-like query -> RAG first")

        # Step 2: Use HybridQueryClassifier (Rule + Semantic, NO LLM)
        classifier = get_hybrid_classifier()
        result = classifier.classify(query)

        # Map QueryIntent to query_type string for compatibility
        intent_to_type = {
            QueryIntent.PRICING: "pricing",
            QueryIntent.WARRANTY: "warranty",
            QueryIntent.TECHNICAL: "technical",
            QueryIntent.PITCH: "pitch",
            QueryIntent.PIS: "product_specific",  # PIS = Product Info Sheet
            QueryIntent.BROCHURE: "brand_overview",  # Brochure = brand overview
            QueryIntent.COMPARISON: "product_comparison",
            QueryIntent.COMPETITOR: "competitor_comparison",
            QueryIntent.GENERAL: "general",
            QueryIntent.NEEDS_CLARIFICATION: "product_clarification",
        }

        query_type = intent_to_type.get(result.intent, "general")
        detected_product = result.product_name
        product_family = result.product_family
        product_candidates = (
            [p[0] for p in result.product_candidates] if result.product_candidates else None
        )
        confidence = result.confidence
        reasoning = result.reasoning
        method = result.source  # "rule", "semantic", or "fallback"

        # Effective intent/type (may be overridden by last_intent for follow-ups)
        effective_intent = result.intent.value
        effective_query_type = query_type

        log_entries.extend([
            f"Classifier Result:",
            f"  Query Type: {query_type}",
            f"  Intent: {result.intent.value}",
            f"  Product Detected: {detected_product or 'None'}",
            f"  Product Family: {product_family or 'None'}",
            f"  Method: {method.upper()} (no LLM cost)",
        ])

        # Step 2: Load conversation memory
        memory = None
        if memory_dict:
            try:
                memory = ConversationMemory.from_dict(memory_dict)
                log_entries.append(f"Memory Loaded: current={memory.current_product}, last_intent={getattr(memory, 'last_intent', None)}, history={memory.product_history}")
            except Exception as e:
                logger.warning("Failed to load memory: %s", e)
                log_entries.append(f"Memory Load Failed: {e}")

        # Competitor/features follow-up about "it" → use memory product (avoid wrong product from fuzzy match in query)
        if memory and memory.current_product and result.intent == QueryIntent.COMPETITOR:
            q = query.lower()
            words = len(q.split())
            if (" it " in q or " that " in q) or (words <= 12 and ("features" in q or "competitors" in q or "competitor" in q)):
                detected_product = memory.current_product
                product_family = getattr(memory, "current_product_family", None) or product_family
                log_entries.append(f"  Using memory product for competitor follow-up: {detected_product}")

        # Patterns for intent retention vs replacement (used below and in explicit-product-info check)
        _FOLLOW_UP_STARTS = re.compile(
            r"^(what\s+about|and\s+for|give\s+me\s+for|how\s+about|same\s+for|for\s+)\s{0,24}.{1,80}$",
            re.IGNORECASE
        )
        _FOLLOW_UP_CONTAINS = re.compile(
            r"(what\s+about|how\s+about)\s{1,64}.{1,512}",
            re.IGNORECASE,
        )
        _EXPLICIT_PRODUCT_INFO_REQUEST = re.compile(
            r"^(tell\s+me\s+about|what\s+is|what\'s|whats|info\s+about|information\s+about|details\s+about|give\s+me\s+info\s+on|tell\s+me\s+more\s+about)\s{1,64}",
            re.IGNORECASE
        )

        # Step 2b: Inherit last_intent when this is a product follow-up (e.g. "give me pitch for X" then "what about Y?")
        # So "pitch" is carried and we still route to pitch docs for product Y.
        # BUT do NOT inherit when the user explicitly asks for product overview/info — e.g. "tell me about wnr10"
        # should route to PIS/product info, not retain previous topic (warranty).
        if memory and getattr(memory, "last_intent", None):
            has_product = bool(detected_product or memory.current_product)
            short_or_followup = len(query.split()) <= 10 or bool(_FOLLOW_UP_STARTS.match(query.strip()))
            # "cool what about one pure elegance" etc.: inherit when "what/how about" + product
            explicit_what_about = bool(has_product and _FOLLOW_UP_CONTAINS.search(query))
            # Weak intent: general or fallback-ish confidence (< 0.75 so 0.65 inherits)
            weak_intent = result.intent == QueryIntent.GENERAL or confidence < 0.75
            # Do NOT inherit when user explicitly asks for product overview ("tell me about wnr10" → PIS, not warranty)
            explicit_product_info_request = bool(
                has_product and _EXPLICIT_PRODUCT_INFO_REQUEST.match(query.strip())
            )
            if has_product and (explicit_what_about or (short_or_followup and weak_intent)) and not explicit_product_info_request:
                effective_intent = memory.last_intent
                intent_str_to_type = {
                    "pitch": "pitch", "warranty": "warranty", "technical": "technical", "pricing": "pricing",
                    "pis": "product_specific", "product_specific": "product_specific",
                    "brochure": "brand_overview", "brand_overview": "brand_overview",
                    "comparison": "product_comparison", "product_comparison": "product_comparison",
                    "competitor": "competitor_comparison", "competitor_comparison": "competitor_comparison",
                    "general": "general",
                }
                effective_query_type = intent_str_to_type.get(effective_intent, "general")
                log_entries.extend([
                    f"  Inherited intent from memory: last_intent={memory.last_intent} -> query_intent={effective_intent}, query_type={effective_query_type}",
                ])
                logger.info(
                    "Inherited last_intent '%s' for follow-up query (product=%s)",
                    effective_intent, detected_product or memory.current_product,
                )
            elif explicit_product_info_request:
                # "Tell me about X" / "What is X?" → product info (PIS), not previous topic
                effective_intent = "pis"
                effective_query_type = "product_specific"
                log_entries.append(
                    f"  Explicit product-info request: routing to PIS (not inheriting last_intent={memory.last_intent})"
                )
                logger.info(
                    "Explicit product-info request '%s' -> PIS (product=%s), not %s",
                    query[:40], detected_product or memory.current_product, memory.last_intent,
                )
        else:
            # No previous intent (e.g. first message): still route "tell me about X" to PIS
            if detected_product and _EXPLICIT_PRODUCT_INFO_REQUEST.match(query.strip()):
                effective_intent = "pis"
                effective_query_type = "product_specific"
                log_entries.append(
                    "  Explicit product-info request (no memory): routing to PIS"
                )
                logger.info(
                    "Explicit product-info request '%s' -> PIS (product=%s)",
                    query[:40], detected_product,
                )

        # Step 3: Pattern-based coreference first (no LLM cost)
        resolved_query = query
        resolution_method = None
        is_comparison = False
        comparison_products = []
        rewrite_cost = 0.0
        rewrite_latency = 0

        resolver = get_resolver()
        resolved = resolver.resolve(query, detected_product, memory)

        if resolved.is_comparison:
            is_comparison = True
            comparison_products = resolved.comparison_products or []

        if (
            resolved.resolved_product
            and resolved.resolution_method not in ("no_memory", "no_match")
        ):
            if not detected_product or resolved.resolved_product != detected_product:
                detected_product = resolved.resolved_product
            if resolved.resolved_query != query:
                resolved_query = resolved.resolved_query
                resolution_method = resolved.resolution_method
                log_entries.extend([
                    "",
                    "Pattern-based Coreference Resolution:",
                    f"  Method: {resolution_method}",
                    f"  Resolved Product: {detected_product}",
                    f"  Resolved Query: {resolved_query}",
                ])
                logger.info(
                    "Pattern coreference resolved: '%s' -> product=%s via %s",
                    query[:30],
                    detected_product,
                    resolution_method,
                )
        if is_comparison and comparison_products:
            log_entries.append(f"  Comparison Products: {comparison_products}")

        # Step 4: LLM rewrite only when pattern resolution could not attach a product
        query_rewriter = get_query_rewriter()
        if query_rewriter.should_rewrite(
            query,
            detected_product,
            memory,
            pattern_resolution_method=resolved.resolution_method,
        ):
            log_entries.append("\nLLM Query Rewriting Triggered:")
            log_entries.append("  Reason: Pattern resolution could not attach product")

            conversation_history = state.get("conversation_history", [])
            rewrite_result = query_rewriter.rewrite(query, memory, conversation_history)

            if rewrite_result.was_rewritten:
                resolved_query = rewrite_result.rewritten_query
                detected_product = rewrite_result.detected_product or detected_product
                resolution_method = "llm_rewrite"
                rewrite_cost = rewrite_result.cost_usd
                rewrite_latency = rewrite_result.latency_ms

                log_entries.extend([
                    f"  Original: '{query}'",
                    f"  Rewritten: '{resolved_query}'",
                    f"  Detected Product: {detected_product}",
                    f"  Reason: {rewrite_result.rewrite_reason}",
                    f"  Cost: ${rewrite_cost:.6f}",
                    f"  Latency: {rewrite_latency}ms",
                ])

                logger.info(
                    "LLM query rewrite: '%s' -> '%s' (product=%s, cost=$%.6f, latency=%dms)",
                    query[:40],
                    resolved_query[:40],
                    detected_product,
                    rewrite_cost,
                    rewrite_latency,
                )
            else:
                log_entries.append(f"  Result: No rewrite needed - {rewrite_result.rewrite_reason}")

        # Step 5: Update memory with new context (use effective intent so follow-ups persist topic)
        updated_memory_dict = memory_dict
        if memory:
            memory.update_product_context(
                product=detected_product,
                product_family=product_family,
                intent=effective_intent,
                query_type=effective_query_type,
            )
            # If there's an incomplete comparison_set (1 product) and user provided a new product,
            # add it to complete the comparison
            if (detected_product and
                memory.comparison_set and
                len(memory.comparison_set) == 1 and
                detected_product not in memory.comparison_set):
                memory.comparison_set.append(detected_product)
                logger.info(
                    "Completed comparison_set: %s", memory.comparison_set
                )
            if is_comparison and comparison_products:
                memory.set_comparison_set(comparison_products)
            updated_memory_dict = memory.to_dict()
            log_entries.append(f"Memory Updated: current={memory.current_product}")
        elif detected_product:
            # No memory yet - create new one
            memory = ConversationMemory(session_id=state.get("session_id", ""))
            memory.update_product_context(
                product=detected_product,
                product_family=product_family,
                intent=effective_intent,
                query_type=effective_query_type,
            )
            # Also set comparison_set if this is a comparison query
            if is_comparison and comparison_products:
                memory.set_comparison_set(comparison_products)
            updated_memory_dict = memory.to_dict()
            log_entries.append(f"Memory Created: current={detected_product}")

        log_entries.extend([
            f"",
            f"Confidence: {confidence:.2%}",
            f"Reasoning: {reasoning}",
            "Status: SUCCESS",
            "",
        ])

        logger.info(
            "Classified query: type=%s, intent=%s, product=%s, confidence=%.2f, method=%s, resolved=%s",
            effective_query_type,
            effective_intent,
            detected_product,
            confidence,
            method,
            resolution_method or "none",
        )

        # Determine comparison_families for filtering
        # Priority: classifier result > convert from comparison_products
        final_comparison_families = result.comparison_families
        if not final_comparison_families and comparison_products:
            # Convert product names to family names for proper filtering
            final_comparison_families = _convert_products_to_families(comparison_products)
            if final_comparison_families:
                logger.info(
                    "Converted comparison_products %s to families %s",
                    comparison_products, final_comparison_families
                )

        return {
            # Classification results (use effective intent/type for routing and retrieval)
            "query_type": effective_query_type,
            "query_intent": effective_intent,
            "detected_product": detected_product,
            "detected_product_family": product_family,
            "product_candidates": product_candidates,
            "comparison_families": final_comparison_families,
            "classification_confidence": confidence,
            "classification_reasoning": reasoning,
            "classification_method": method,
            # Coreference/Query rewriting results
            "resolved_query": resolved_query if resolved_query != query else None,
            "resolution_method": resolution_method,
            "is_comparison_query": is_comparison,
            "comparison_products": comparison_products if comparison_products else None,
            # LLM rewrite analytics
            "rewrite_cost_usd": rewrite_cost if rewrite_cost > 0 else None,
            "rewrite_latency_ms": rewrite_latency if rewrite_latency > 0 else None,
            # Updated memory
            "conversation_memory": updated_memory_dict,
            # Pipeline metadata
            "current_node": "classify",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    except Exception as e:
        logger.error("Classification failed: %s", e)
        log_entries.extend([
            f"ERROR: {e}",
            "Falling back to general query type",
            "",
        ])

        return {
            "query_type": "general",
            "query_intent": "general",
            "detected_product": None,
            "detected_product_family": None,
            "product_candidates": None,
            "classification_confidence": 0.5,
            "classification_reasoning": f"Classification failed: {e}",
            "classification_method": "error_fallback",
            "resolved_query": None,
            "resolution_method": None,
            "is_comparison_query": False,
            "comparison_products": None,
            "current_node": "classify",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }
