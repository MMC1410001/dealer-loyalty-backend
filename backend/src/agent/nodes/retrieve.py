"""Retrieval node for hybrid search.

Uses existing HybridSearch to retrieve relevant chunks with RBAC filtering.
Supports progressive filter broadening on retry.
"""

import logging

from backend.src.agent.state import AgentState
from backend.src.config.settings import settings
from backend.src.retrieval.hybrid_search import get_hybrid_search

logger = logging.getLogger(__name__)


def retrieve_node(state: AgentState) -> dict:
    """Retrieve relevant chunks using hybrid search.

    This node:
    - Executes hybrid search (dense + sparse with RRF fusion)
    - Applies RBAC filtering based on persona
    - Applies doc type filtering (may be broadened on retry)
    - Passes comparison_families for comparison query filtering
    - Calculates retrieval confidence

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    original_query = state["query"]
    # Use resolved query for search if coreference resolution was applied
    query = state.get("resolved_query") or original_query
    persona = state.get("persona", settings.PERSONA_DEALER)
    query_type = state.get("query_type", "general")

    # Get broadened filter if on retry, otherwise None
    broadened_doc_types = state.get("broadened_doc_types", None)
    filter_attempt = state.get("filter_attempt", 0)

    # Get comparison families from classification (for comparison queries)
    comparison_families = state.get("comparison_families", None)

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: RETRIEVE",
        "-" * 40,
        f"Original Query: {original_query}",
        f"Search Query: {query}" if query != original_query else "",
        f"Query: {query}" if query == original_query else "",
        f"Persona: {persona}",
        f"Query Type: {query_type}",
        f"Strategy: {state.get('retrieval_strategy', 'hybrid')}",
        f"Filter Attempt: {filter_attempt}",
        f"Broadened Filter: {broadened_doc_types or 'default (intent-based)'}",
        f"Comparison Families: {comparison_families or 'None'}",
    ]

    try:
        search = get_hybrid_search()

        strategy = state.get('retrieval_strategy', 'hybrid')
        
        if strategy == 'semantic_boost':
             # HyDE search (Semantic Boost)
             results = search.hyde_search(
                query=query,
                persona=persona,
                limit=settings.TOP_K_RESULTS,
             )
             # HyDE doesn't return metrics yet, use empty placeholder
             from backend.src.retrieval.hybrid_search import SearchMetrics
             search_metrics = SearchMetrics(search_latency_ms=0)
             
        elif strategy == 'keyword_boost':
            # Multi-Query search (Keyword Boost)
             results = search.multi_query_search(
                query=query,
                persona=persona,
                limit=settings.TOP_K_RESULTS,
             )
             from backend.src.retrieval.hybrid_search import SearchMetrics
             search_metrics = SearchMetrics(search_latency_ms=0)

        else:
            # Default Hybrid Search
            results, search_metrics = search.search(
                query=query,
                persona=persona,
                limit=settings.TOP_K_RESULTS,
                override_doc_types=broadened_doc_types,
                comparison_families=comparison_families,
                return_metrics=True,
            )

        # Calculate confidence (pass query_type for bonus)
        retrieval_confidence = search.get_retrieval_confidence(
            results, query=query, query_type=query_type
        )

        # Convert to dicts for state serialization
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
                "file_name": getattr(r, "file_name", "") or "",
            })

        log_entries.extend([
            f"Results Found: {len(chunks)}",
            f"Retrieval Confidence: {retrieval_confidence:.2%}",
            f"Embedding Tokens: {search_metrics.embedding_tokens}",
            f"Embedding Cost: ${search_metrics.embedding_cost_usd:.8f}",
            f"Embedding Latency: {search_metrics.embedding_latency_ms}ms",
            f"Search Latency: {search_metrics.search_latency_ms}ms",
            "",
            "Top Results:",
        ])

        for i, chunk in enumerate(chunks[:3], 1):
            log_entries.append(
                f"  {i}. {chunk['product_name']} ({chunk['document_type']}, {chunk['product_family']}) "
                f"Score: {chunk['score']:.4f}"
            )

        log_entries.extend([
            "",
            "Status: SUCCESS",
            "",
        ])

        logger.info(
            "Retrieved %d chunks with confidence %.2f (filter_attempt=%d), embedding_cost=$%.8f",
            len(chunks),
            retrieval_confidence,
            filter_attempt,
            search_metrics.embedding_cost_usd,
        )

        return {
            "retrieved_chunks": chunks,
            "retrieval_confidence": retrieval_confidence,
            "retrieved_chunks": chunks,
            "retrieval_confidence": retrieval_confidence,
            "retrieval_strategy": strategy,
            "current_node": "retrieve",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
            # Embedding metrics for cost tracking
            "embedding_tokens": search_metrics.embedding_tokens,
            "embedding_cost_usd": search_metrics.embedding_cost_usd,
            "embedding_latency_ms": search_metrics.embedding_latency_ms,
            "retrieval_latency_ms": search_metrics.total_latency_ms,
        }

    except Exception as e:
        logger.error("Retrieval failed: %s", e)
        log_entries.extend([
            f"ERROR: {e}",
            "Status: FAILED",
            "",
        ])

        return {
            "retrieved_chunks": [],
            "retrieval_confidence": 0.0,
            "retrieval_confidence": 0.0,
            "retrieval_strategy": state.get('retrieval_strategy', 'hybrid'),
            "should_escalate": True,
            "current_node": "retrieve",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }
