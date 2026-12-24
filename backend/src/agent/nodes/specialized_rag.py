"""Specialized RAG nodes for different query types.

Each node optimizes retrieval for its specific intent:
- brand_rag: Brand overview, product families → boost brochure docs
- product_rag: Product features, specs → boost PIS docs
- technical_rag: Warranty, technical specs → boost warranty/TDS docs
- pricing_rag: Prices, DPL, MRP → boost pricing/training docs
- comparison_rag: Product comparisons → combine PIS + brochure
- flipbook_rag: Competitor comparisons → flipbook docs only
- general_rag: Fallback for ambiguous queries → search all
"""

import logging
import re
from typing import Optional, List


from backend.src.agent.state import AgentState
from backend.src.config.settings import settings
from backend.src.retrieval.hybrid_search import get_hybrid_search

logger = logging.getLogger(__name__)

_CERT_QUERY_HINTS = re.compile(
    r"\b("
    r"certificate|certification|certified|test\s*report|"
    r"sri|solar\s*reflective\s*index|solar\s*reflectance|reflectance|"
    r"voc|volatile\s+organic|"
    r"greenpro|griha|flame\s+resistance|"
    r"nth|scrub\s+resistance|waterproof|"
    r"anti[-\s]?algal|anti[-\s]?bacterial|anti[-\s]?carbonation|anti[-\s]?fungal|"
    r"colour\s+fading|color\s+fading"
    r")\b",
    re.IGNORECASE,
)


def _should_include_certifications(state: AgentState, query: str) -> bool:
    """Include certificate corpus when the query suggests technical certification metrics."""
    if not query:
        return False
    if _CERT_QUERY_HINTS.search(query):
        return True
    fam = (state.get("detected_product_family") or "").strip().lower()
    if fam == "prime":
        return True
    prod = (state.get("detected_product") or "").strip()
    # Prime SKUs often look like E90/I6/B30/T15 etc.
    if prod and re.search(r"\b([eibt]{1,2}\d{1,3}\+?)\b", prod, re.IGNORECASE):
        return True
    return False


def _create_base_log(node_name: str, state: AgentState) -> List[str]:
    """Create base log entries for a RAG node."""
    original_query = state.get("query", "")
    resolved_query = state.get("resolved_query")
    log_entries = [
        "-" * 40,
        f"NODE: {node_name}",
        "-" * 40,
        f"Query: {original_query}",
    ]
    if resolved_query and resolved_query != original_query:
        log_entries.append(f"Resolved Query: {resolved_query}")
    log_entries.extend([
        f"Persona: {state.get('persona', 'dealer')}",
        f"Detected Product: {state.get('detected_product') or 'None'}",
        f"Product Family: {state.get('detected_product_family') or 'None'}",
    ])
    return log_entries


def _execute_search(
    state: AgentState,
    doc_type_filter: Optional[List[str]],
    strategy_name: str,
    log_entries: List[str],
) -> dict:
    """Execute search with optional document type filtering.

    Args:
        state: Current agent state.
        doc_type_filter: List of document types to filter (e.g., ["pis", "brochure"]).
        strategy_name: Name of the retrieval strategy for logging.
        log_entries: Log entries to append to.

    Returns:
        Updated state fields.
    """
    # Use resolved query for search if coreference resolution was applied
    original_query = state.get("query", "")
    query = state.get("resolved_query") or original_query
    persona = state.get("persona", settings.PERSONA_DEALER)
    query_type = state.get("query_type", "general")

    # Get comparison families from classification (for comparison or multi-product queries)
    comparison_families = state.get("comparison_families")

    try:
        search = get_hybrid_search()

        # Execute search with optional document type override
        # HybridSearch handles intent-based filtering internally via HybridQueryClassifier
        # If doc_type_filter is provided, it overrides the classifier's doc type selection
        # comparison_families is used to filter results to specific product families
        results, search_metrics = search.search(
            query=query,
            persona=persona,
            limit=settings.TOP_K_RESULTS,
            override_doc_types=doc_type_filter,  # Pass doc type filter to search
            comparison_families=comparison_families,  # Pass comparison families for multi-product queries
            return_metrics=True,
        )

        # Calculate confidence
        retrieval_confidence = search.get_retrieval_confidence(
            results, query=query, query_type=query_type
        )

        # Convert to dicts
        chunks = []
        for r in results:
            chunks.append({
                "chunk_id": r.chunk_id,
                "text": r.text,
                "score": r.score,
                "product_name": r.product_name,
                "document_type": r.document_type,
                "page_number": r.page_number,
                "access_level": r.access_level,
                "product_family": r.product_family,
                "version": r.version,
            })

        # Log results
        log_entries.extend([
            f"Strategy: {strategy_name}",
            f"Doc Type Filter: {doc_type_filter or 'None (all types)'}",
            f"Comparison Families: {comparison_families or 'None'}",
            f"Results Found: {len(chunks)}",
            f"Retrieval Confidence: {retrieval_confidence:.2%}",
            f"Embedding Tokens: {search_metrics.embedding_tokens}",
            f"Embedding Cost: ${search_metrics.embedding_cost_usd:.8f}",
            f"Embedding Latency: {search_metrics.embedding_latency_ms}ms",
            "",
            "Top Results:",
        ])

        for i, chunk in enumerate(chunks[:3], 1):
            log_entries.append(
                f"  {i}. {chunk['product_name']} ({chunk['document_type']}, pg {chunk['page_number']}) "
                f"Score: {chunk['score']:.4f}"
            )

        log_entries.extend(["", "Status: SUCCESS", ""])

        logger.info(
            "%s: Retrieved %d chunks with confidence %.2f, embedding_cost=$%.8f",
            strategy_name,
            len(chunks),
            retrieval_confidence,
            search_metrics.embedding_cost_usd,
        )

        return {
            "retrieved_chunks": chunks,
            "retrieval_confidence": retrieval_confidence,
            "retrieval_strategy": strategy_name,
            "current_node": strategy_name.lower().replace(" ", "_"),
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
            # Embedding metrics for cost tracking
            "embedding_tokens": search_metrics.embedding_tokens,
            "embedding_cost_usd": search_metrics.embedding_cost_usd,
            "embedding_latency_ms": search_metrics.embedding_latency_ms,
            "retrieval_latency_ms": search_metrics.total_latency_ms,
        }

    except Exception as e:
        logger.error("%s failed: %s", strategy_name, e)
        log_entries.extend([f"ERROR: {e}", "Status: FAILED", ""])

        return {
            "retrieved_chunks": [],
            "retrieval_confidence": 0.0,
            "retrieval_strategy": strategy_name,
            "should_escalate": True,
            "current_node": strategy_name.lower().replace(" ", "_"),
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }


def brand_rag_node(state: AgentState) -> dict:
    """Retrieve brand/overview information - prioritizes brochure docs.

    Best for:
    - "What products does Acme Paints have?"
    - "Tell me about the product families"
    - "What interior paints are available?"

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("BRAND_RAG", state)
    log_entries.append("Focus: Brochure documents for brand overview")

    return _execute_search(
        state=state,
        doc_type_filter=["brochure"],
        strategy_name="brand_focused",
        log_entries=log_entries,
    )


def product_rag_node(state: AgentState) -> dict:
    """Retrieve product-specific information - prioritizes PIS docs.

    Best for:
    - "What are the features of Calista Ever Clear?"
    - "How to apply Style Power Bright?"
    - "Coverage area for One Pure Elegance"

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("PRODUCT_RAG", state)
    log_entries.append("Focus: PIS documents for product details")

    query = state.get("resolved_query") or state.get("query", "")
    doc_types = ["pis", "brochure"]
    if _should_include_certifications(state, query):
        doc_types.append("certification")
        log_entries.append("Prime technical cues detected: including certification documents")

    return _execute_search(
        state=state,
        doc_type_filter=doc_types,
        strategy_name="product_focused",
        log_entries=log_entries,
    )


def technical_rag_node(state: AgentState) -> dict:
    """Retrieve technical/warranty information - prioritizes warranty/TDS docs.

    Best for:
    - "What is the warranty period?"
    - "What does the warranty cover?"
    - "Warranty claim process"

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("TECHNICAL_RAG", state)
    log_entries.append("Focus: Warranty, TDS/MSDS, and certificates (SRI/VOC/etc.)")

    query = state.get("resolved_query") or state.get("query", "")
    doc_types = ["warranty", "tds", "msds"]
    if _should_include_certifications(state, query):
        doc_types.append("certification")
        log_entries.append("Including certification documents (Prime certificates corpus)")

    return _execute_search(
        state=state,
        doc_type_filter=doc_types,
        strategy_name="technical_focused",
        log_entries=log_entries,
    )


def pricing_rag_node(state: AgentState) -> dict:
    """Retrieve pricing information - prioritizes pricing/training docs.

    Best for:
    - "What is the dealer price?"
    - "DPL for Calista"
    - "MRP of Style Power Bright"

    Note: Pricing info is often in training documents.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("PRICING_RAG", state)
    log_entries.append("Focus: Pricing and training documents")

    return _execute_search(
        state=state,
        doc_type_filter=["pricing", "training", "flipbook"],
        strategy_name="pricing_focused",
        log_entries=log_entries,
    )


def comparison_rag_node(state: AgentState) -> dict:
    """Retrieve comparison information - uses PIS + brochure docs.

    Best for:
    - "Compare Calista vs Style"
    - "Difference between One and Calista"
    - "Which is better for interior walls?"

    Note: Price comparisons (MRP, DPL) are routed to pricing_rag_node by the router.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("COMPARISON_RAG", state)
    log_entries.append("Focus: PIS + Brochure for product feature comparison")

    return _execute_search(
        state=state,
        doc_type_filter=["pis", "brochure"],
        strategy_name="comparison_focused",
        log_entries=log_entries,
    )


def flipbook_rag_node(state: AgentState) -> dict:
    """Retrieve competitor comparison information from flipbook docs only."""
    log_entries = _create_base_log("FLIPBOOK_RAG", state)
    log_entries.append("Focus: Flipbook documents for competitor comparisons")

    result = _execute_search(
        state=state,
        doc_type_filter=["flipbook_competitor"],
        strategy_name="flipbook_focused",
        log_entries=log_entries,
    )

    # Reduce prompt size for competitor comparisons by narrowing chunks to the target product
    chunks = result.get("retrieved_chunks", [])
    detected_product = (state.get("detected_product") or "").strip()
    if chunks:
        filtered = []
        if detected_product:
            name = re.sub(r"\s+", " ", detected_product.lower()).strip()
            aliases = {name}

            # Drop common trailing finish terms to match flipbook naming (e.g., "matt" -> "one pure elegance")
            finish_terms = {"matt", "matte", "gloss", "sheen", "satin", "shine"}
            tokens = name.split()
            while tokens and tokens[-1] in finish_terms:
                tokens = tokens[:-1]
            if tokens:
                aliases.add(" ".join(tokens))

            # Drop leading "acme paints" if present
            if name.startswith("acme paints "):
                aliases.add(name.replace("acme paints ", "", 1))

            for c in chunks:
                text = (c.get("text") or "").lower()
                if any(a for a in aliases if len(a) >= 4 and a in text):
                    filtered.append(c)

        # If we matched, keep only the top 2 relevant chunks; else keep top 2 overall
        if filtered:
            filtered.sort(key=lambda x: x.get("score", 0), reverse=True)
            result["retrieved_chunks"] = filtered[:2]
            result["pipeline_log"] = result.get("pipeline_log", []) + [
                f"Flipbook filter: kept {len(result['retrieved_chunks'])} chunks matching '{detected_product}'"
            ]
        else:
            chunks.sort(key=lambda x: x.get("score", 0), reverse=True)
            result["retrieved_chunks"] = chunks[:2]
            result["pipeline_log"] = result.get("pipeline_log", []) + [
                "Flipbook filter: no direct product match; kept top 2 chunks"
            ]

    return result


def general_rag_node(state: AgentState) -> dict:
    """General retrieval for ambiguous queries - searches all doc types.

    Fallback for queries that don't fit other categories.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    log_entries = _create_base_log("GENERAL_RAG", state)
    log_entries.append("Focus: All document types (general search)")

    return _execute_search(
        state=state,
        doc_type_filter=None,  # No filter - search all
        strategy_name="general_hybrid",
        log_entries=log_entries,
    )
