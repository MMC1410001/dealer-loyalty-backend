"""Output node for final response formatting.

Prepares the final response with combined confidence scoring.
When about to escalate (low confidence or 0 chunks), try web search first; only then show "no answer".
"""

import logging
from datetime import datetime

from backend.src.agent.state import AgentState
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

_ESCALATE_PHRASES = (
    "i don't have",
    "i don't have enough",
    "oops, it seems like i don't have",
)


def _try_web_search_answer(state: AgentState) -> tuple[str, float, list[str]] | None:
    """If Brave is configured, search acmepaints.com and get LLM answer. Return (response, confidence, citations) or None."""
    if not (settings.BRAVE_SEARCH_API_KEY or "").strip():
        return None
    query = (state.get("original_query") or state.get("query") or "").strip()
    if not query:
        return None
    try:
        from backend.src.search.web_search import (
            search_whitelisted_web,
            result_to_llm_dict,
            web_search_domains_for_user_query,
        )
        from backend.src.generation.llm_service import LLMService

        results = search_whitelisted_web(
            query,
            domains=web_search_domains_for_user_query(query),
            max_results=settings.WEB_SEARCH_MAX_RESULTS,
        )
        if not results:
            return None
        llm = LLMService()
        web_dicts = [result_to_llm_dict(r) for r in results]
        out = llm.generate_response_from_web_context(query, web_dicts)
        answer = (out.get("response") or "").strip()
        if not answer or len(answer) < 40:
            return None
        lower = answer.lower()
        if any(lower.startswith(p) for p in _ESCALATE_PHRASES):
            return None
        citations = out.get("citations") or []
        return (answer, out.get("confidence", 0.55), citations)
    except Exception as e:
        logger.warning("Output node web search fallback failed: %s", e)
        return None


def _pis_link_for_product(detected_product: str) -> str:
    """Single Product Information Sheet / paint products URL (one place for product info)."""
    base = (settings.PRODUCT_INFO_BASE_URL or "https://api.example.com/paint-products").strip().rstrip("/")
    return base


def output_node(state: AgentState) -> dict:
    """Prepare final response for the user.

    This node:
    - Calculates combined confidence score
    - Formats final response
    - Handles escalation (I don't know) responses
    - Adds metadata for observability

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    retrieval_confidence = state.get("retrieval_confidence", 0.0)
    llm_confidence = state.get("llm_confidence", 0.0)
    generated_response = state.get("generated_response", "")
    should_escalate = state.get("should_escalate", False)
    citations = state.get("citations", [])

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: OUTPUT",
        "-" * 40,
    ]

    # Calculate combined confidence
    # Weight: 40% retrieval, 60% LLM (LLM can compensate for lower retrieval)
    combined_confidence = (retrieval_confidence * 0.4) + (llm_confidence * 0.6)
    confidence_threshold = getattr(
        settings, "RETRIEVAL_CONFIDENCE_THRESHOLD", 0.60
    )
    confidence_low = round(combined_confidence, 2) < confidence_threshold

    # Try web search when we would escalate OR when confidence is low (e.g. RAG had chunks but poor match)
    try_web_search = should_escalate or confidence_low

    escalated_used = should_escalate
    if try_web_search:
        web_result = _try_web_search_answer(state)
        if web_result is not None:
            final_response, combined_confidence, web_citations = web_result
            citations = web_citations
            escalated_used = False
            log_entries.extend([
                "Mode: WEB FALLBACK (low confidence -> site search answered)",
                f"Confidence: {combined_confidence:.2%}",
                f"Web sources: {len(citations)}",
            ])
        elif should_escalate:
            final_response = (
                "Oops, it seems like I don't have information about that. Please reach out to your respective ASM / RTM / AT or head on to Acme FLEX for more information. "
                "You may also try:\n"
                "- Rephrasing your question\n"
                "- Asking about a specific Acme Paints product"
            )
            detected_product = state.get("detected_product")
            if detected_product:
                product_name = str(detected_product).strip()
                if product_name:
                    pis_url = _pis_link_for_product(product_name)
                    final_response += f"\n\nYou can find the Product Information Sheet here: [Product Information Sheet]({pis_url}) (<{pis_url}>)"
                    log_entries.append(f"Added PIS link for product: {product_name}")
            combined_confidence = 0.0
            log_entries.extend([
                "Mode: ESCALATION",
                "Reason: Low confidence / 0 chunks, web search had no answer",
            ])
        else:
            # Confidence low but not escalating: keep RAG response (web search had no better answer)
            final_response = generated_response
            log_entries.extend([
                "Mode: NORMAL RESPONSE (low confidence, web search had no answer)",
                f"Retrieval Confidence: {retrieval_confidence:.2%}",
                f"LLM Confidence: {llm_confidence:.2%}",
                f"Combined Confidence: {combined_confidence:.2%}",
            ])
    else:
        final_response = generated_response
        log_entries.extend([
            "Mode: NORMAL RESPONSE",
            f"Retrieval Confidence: {retrieval_confidence:.2%}",
            f"LLM Confidence: {llm_confidence:.2%}",
            f"Combined Confidence: {combined_confidence:.2%}",
        ])

    log_entries.extend([
        f"Response Length: {len(final_response)} chars",
        f"Citations: {len(citations)}",
        "",
        "=" * 60,
        "PIPELINE COMPLETE",
        "=" * 60,
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ])

    # Compile metadata
    metadata = {
        "query_type": state.get("query_type", "unknown"),
        "detected_product": state.get("detected_product"),
        "retrieval_strategy": state.get("retrieval_strategy", "hybrid"),
        "retry_count": state.get("retry_count", 0),
        "citations_valid": state.get("citations_valid", True),
        "escalated": escalated_used,
        "chunks_used": len(state.get("retrieved_chunks", [])),
    }

    logger.info(
        "Output prepared: confidence=%.2f, escalated=%s, citations=%d",
        combined_confidence,
        escalated_used,
        len(citations),
    )

    return {
        "final_response": final_response,
        "final_confidence": combined_confidence,
        "citations": citations,
        "current_node": "output",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
        "metadata": metadata,
    }


def escalate_node(state: AgentState) -> dict:
    """Handle escalation when confidence is too low.

    This is called when retrieval confidence is below threshold
    after all retries have been exhausted.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields with escalation response.
    """
    log_entries = [
        "-" * 40,
        "NODE: ESCALATE",
        "-" * 40,
        "Reason: Confidence below threshold after all retries",
        f"Final Retrieval Confidence: {state.get('retrieval_confidence', 0):.2%}",
        "",
    ]

    return {
        "should_escalate": True,
        "current_node": "escalate",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
    }
