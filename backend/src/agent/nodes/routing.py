"""Query-type-based routing for agentic RAG.

Routes queries to specialized RAG nodes based on classification intent.
This enables optimized retrieval for different query types.
"""

import logging
from typing import Literal

from backend.src.agent.state import AgentState

logger = logging.getLogger(__name__)

# Pricing terms that should override comparison routing
PRICING_OVERRIDE_TERMS = ["mrp", "price", "pricing", "cost", "rate", "dpl", "dealer price"]


def _has_pricing_intent(query: str) -> bool:
    """Check if query has pricing-related terms."""
    query_lower = query.lower()
    return any(term in query_lower for term in PRICING_OVERRIDE_TERMS)


def route_by_intent(state: AgentState) -> Literal[
    "brand_rag",
    "product_rag",
    "technical_rag",
    "pricing_rag",
    "comparison_rag",
    "flipbook_rag",
    "general_rag",
    "greet",
    "clarify",
]:
    """Route to specialized RAG node based on query intent.

    This conditional edge function determines which retrieval strategy to use
    based on the classification results.

    Routing Logic:
    - pricing → pricing_rag (boost training/pricing docs)
    - warranty → technical_rag (boost warranty docs)
    - pis/product_specific → product_rag (boost PIS docs)
    - brochure/brand_overview → brand_rag (boost brochure docs)
    - comparison → comparison_rag (combine PIS + brochure)
      - BUT if comparison query has pricing terms (MRP, price, cost) → pricing_rag
    - general → general_rag (search all doc types)

    Args:
        state: Current agent state with classification results.

    Returns:
        Name of the RAG node to route to.
    """
    query_intent = state.get("query_intent", "general")
    query_type = state.get("query_type", "general")
    query = state.get("resolved_query") or state.get("query", "")

    # Log routing decision
    log_entries = [
        "-" * 40,
        "ROUTING DECISION",
        "-" * 40,
        f"Query Intent: {query_intent}",
        f"Query Type: {query_type}",
    ]

    # Route based on intent
    if query_intent in {"greeting", "thanks", "goodbye", "ack", "gibberish"}:
        route = "greet"
        log_entries.append("Route: greet (small-talk)")
    elif query_intent == "product_clarification":
        route = "clarify"
        log_entries.append("Route: clarify (fuzzy match not confident; ask which product)")
    elif query_intent == "pricing":
        route = "pricing_rag"
        log_entries.append(f"Route: {route} (pricing/training docs)")
    elif query_intent == "warranty":
        route = "technical_rag"
        log_entries.append(f"Route: {route} (warranty docs)")
    elif query_intent == "technical":
        route = "technical_rag"
        log_entries.append(f"Route: {route} (MSDS, TDS, Certificates)")
    elif query_intent == "pitch":
        route = "pricing_rag"  # Training docs are in pricing collection
        log_entries.append(f"Route: {route} (pitch/sales training docs)")
    elif query_intent == "pis" or query_type == "product_specific":
        route = "product_rag"
        log_entries.append(f"Route: {route} (PIS docs)")
    elif query_intent == "brochure" or query_type == "brand_overview":
        route = "brand_rag"
        log_entries.append(f"Route: {route} (brochure docs)")
    elif query_intent == "competitor" or query_type == "competitor_comparison":
        route = "flipbook_rag"
        log_entries.append(f"Route: {route} (flipbook competitor comparison)")
    elif query_intent == "comparison" or query_type == "product_comparison":
        # CRITICAL: Check if comparison query has pricing intent
        # "compare MRP of both" should go to pricing_rag, not comparison_rag
        if _has_pricing_intent(query):
            route = "pricing_rag"
            log_entries.append(f"Route: {route} (pricing comparison detected - override)")
            logger.info(
                "Overriding comparison route to pricing_rag due to pricing terms in query: %s",
                query[:50],
            )
        else:
            route = "comparison_rag"
            log_entries.append(f"Route: {route} (PIS + brochure docs)")
    else:
        route = "general_rag"
        log_entries.append(f"Route: {route} (all docs)")

    log_entries.append("")

    logger.info("Routing query to %s (intent=%s)", route, query_intent)

    # Note: We can't update state in a conditional edge, but we log for debugging
    return route
