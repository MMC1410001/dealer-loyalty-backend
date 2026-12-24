"""Retry node for query reformulation and progressive filter broadening.

Attempts to improve retrieval by:
1. Broadening document type filters (most effective)
2. Reformulating the query
3. Changing retrieval strategy
"""

import logging
import re
from typing import Optional, List

from backend.src.agent.state import AgentState

logger = logging.getLogger(__name__)


# Progressive filter broadening per intent type
# Each attempt widens the search scope
FILTER_PROGRESSION = {
    "pricing": [
        ["pricing", "training", "flipbook"],        # Attempt 0: strict (include flipbook)
        ["pricing", "training", "flipbook", "brochure"],  # Attempt 1: add brochures
        ["pricing", "training", "flipbook", "brochure", "pis"], # Attempt 2: add PIS
        None,                                        # Attempt 3: no filter (all docs)
    ],
    "warranty": [
        ["warranty"],                               # Attempt 0: strict
        ["warranty", "brochure"],                   # Attempt 1: add brochures
        ["warranty", "brochure", "pis"],            # Attempt 2: add PIS
        None,                                        # Attempt 3: no filter
    ],
    "product_specific": [
        ["pis", "brochure"],                        # Attempt 0: PIS + brochure
        ["pis", "brochure", "warranty"],            # Attempt 1: add warranty
        ["pis", "brochure", "warranty", "training"],# Attempt 2: add training
        None,                                        # Attempt 3: no filter
    ],
    "brand_overview": [
        ["brochure"],                               # Attempt 0: brochure only
        ["brochure", "pis"],                        # Attempt 1: add PIS
        ["brochure", "pis", "warranty"],            # Attempt 2: add warranty
        None,                                        # Attempt 3: no filter
    ],
    "product_comparison": [
        ["pis", "brochure"],                        # Attempt 0: PIS + brochure
        ["pis", "brochure", "warranty"],            # Attempt 1: add warranty
        None,                                        # Attempt 2: no filter
        None,                                        # Attempt 3: no filter
    ],
    "general": [
        None,                                        # Already searches all
        None,
        None,
        None,
    ],
}


def get_broadened_filter(query_intent: str, filter_attempt: int) -> Optional[List[str]]:
    """Get the document type filter for the current broadening attempt.

    Args:
        query_intent: The classified query intent.
        filter_attempt: Current filter broadening attempt (0, 1, 2, 3).

    Returns:
        List of document types to filter by, or None for no filter.
    """
    progression = FILTER_PROGRESSION.get(query_intent, FILTER_PROGRESSION["general"])
    idx = min(filter_attempt, len(progression) - 1)
    return progression[idx]


def reformulate_query(query: str, query_type: str, retry_count: int) -> str:
    """Reformulate query to improve retrieval.

    Different strategies based on retry count:
    - Retry 1: Add context keywords based on query type
    - Retry 2: Simplify query to core terms

    Args:
        query: Original query.
        query_type: Classified query type.
        retry_count: Current retry count.

    Returns:
        Reformulated query.
    """
    if retry_count == 0:
        # First retry: Add domain-specific keywords
        expansions = {
            "brand_overview": "Acme Paints paint products brand families",
            "product_specific": "product information features benefits",
            "technical": "technical specifications drying time coverage",
            "warranty": "warranty guarantee coverage period terms",
            "product_comparison": "compare difference features benefits",
        }
        expansion = expansions.get(query_type, "Acme Paints paint")
        return f"{query} {expansion}"

    elif retry_count == 1:
        # Second retry: Simplify to core terms
        # Remove question words and simplify (bounded input avoids ReDoS noise on pathological queries).
        from backend.src.util.regex_safe import clip_text_for_regex

        qwork = clip_text_for_regex(query.lower(), max_chars=20_000)
        simplified = re.sub(r"^(what|how|when|where|why|which|can|does|do|is|are)\s{1,64}", "", qwork)
        simplified = re.sub(r"\?$", "", simplified)
        simplified = re.sub(r"\s{1,64}(is|are|the|a|an)\s{1,64}", " ", simplified)
        return simplified.strip()

    else:
        # Fallback: Just use original
        return query


def retry_node(state: AgentState) -> dict:
    """Retry retrieval with broadened filters and reformulated query.

    This node implements PROGRESSIVE FILTER BROADENING:
    - On each retry, we widen the document type filter
    - This allows the search to find relevant docs even if classification was slightly off

    This is the KEY fix that makes retries actually work instead of
    just reformulating the query with the same restrictive filter.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    query = state["query"]
    original_query = state.get("original_query", query)  # Keep original for reference
    query_type = state.get("query_type", "general")
    retry_count = state.get("retry_count", 0)
    filter_attempt = state.get("filter_attempt", 0)
    current_strategy = state.get("retrieval_strategy", "hybrid")

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: RETRY (with filter broadening)",
        "-" * 40,
        f"Original Query: {original_query}",
        f"Retry Count: {retry_count} -> {retry_count + 1}",
        f"Filter Attempt: {filter_attempt} -> {filter_attempt + 1}",
        f"Current Strategy: {current_strategy}",
    ]

    # 1. PROGRESSIVE FILTER BROADENING (most important!)
    new_filter_attempt = filter_attempt + 1
    new_doc_types = get_broadened_filter(query_type, new_filter_attempt)

    log_entries.append(f"Broadened Filter: {new_doc_types or 'ALL DOCUMENTS'}")

    # 2. Reformulate query (secondary)
    reformulated = reformulate_query(original_query, query_type, retry_count)

    # 3. Keep hybrid on retry (no HyDE/keyword_boost) to avoid minutes of extra latency
    new_strategy = "hybrid"

    log_entries.extend([
        f"Reformulated Query: {reformulated}",
        f"New Strategy: {new_strategy} (broadened filter only)",
        "",
    ])

    logger.info(
        "Retry %d: filter_attempt=%d, doc_types=%s, query='%s'",
        retry_count + 1,
        new_filter_attempt,
        new_doc_types,
        reformulated[:50],
    )

    return {
        "query": reformulated,
        "original_query": original_query,  # Preserve for next retry
        "retrieval_strategy": new_strategy,
        "retry_count": retry_count + 1,
        "filter_attempt": new_filter_attempt,
        "broadened_doc_types": new_doc_types,  # Used by retrieve_node
        "current_node": "retry",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
    }
