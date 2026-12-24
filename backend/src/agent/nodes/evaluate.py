"""Evaluation node for confidence checking and retry decisions.

Decides whether retrieval quality is sufficient or if retry is needed.
"""

import logging

from backend.src.agent.state import AgentState
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)


def evaluate_node(state: AgentState) -> dict:
    """Evaluate retrieval confidence and decide next action.

    This node:
    - Checks if retrieval confidence meets threshold
    - Decides if retry is needed
    - Determines if we should escalate (give up)

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    retrieval_confidence = state.get("retrieval_confidence", 0.0)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 1)
    threshold = settings.RETRIEVAL_CONFIDENCE_THRESHOLD
    query_intent = state.get("query_intent", "")
    query_type = state.get("query_type", "")

    # Competitor/flipbook queries tend to have lower similarity scores due to OCR noise
    if query_intent == "competitor" or query_type == "competitor_comparison":
        threshold = settings.RETRIEVAL_CONFIDENCE_THRESHOLD_COMPETITOR

    # Round to 2 decimals to avoid floating-point precision issues
    confidence_rounded = round(retrieval_confidence, 2)

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: EVALUATE",
        "-" * 40,
        f"Retrieval Confidence: {confidence_rounded:.2%}",
        f"Threshold: {threshold:.2%}",
        f"Retry Count: {retry_count}/{max_retries}",
    ]

    # Decision logic
    if confidence_rounded >= threshold:
        # Confidence is good, proceed to generation
        log_entries.extend([
            "Decision: PROCEED TO GENERATION",
            f"Reason: Confidence {retrieval_confidence:.2%} >= threshold {threshold:.2%}",
            "",
        ])

        logger.info(
            "Confidence check PASSED: %.2f >= %.2f",
            confidence_rounded,
            threshold,
        )

        return {
            "should_escalate": False,
            "current_node": "evaluate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    elif retry_count < max_retries:
        # Below threshold but can retry
        log_entries.extend([
            "Decision: RETRY RETRIEVAL",
            f"Reason: Confidence {confidence_rounded:.2%} < threshold {threshold:.2%}",
            f"Retries remaining: {max_retries - retry_count}",
            "",
        ])

        logger.info(
            "Confidence check FAILED, will retry: %.2f < %.2f (retry %d)",
            confidence_rounded,
            threshold,
            retry_count + 1,
        )

        return {
            "should_escalate": False,
            "current_node": "evaluate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    else:
        # Below threshold and out of retries - still go to generate so it can try web search + LLM
        log_entries.extend([
            "Decision: PROCEED TO GENERATE (try web search + LLM before escalate)",
            f"Reason: Confidence {confidence_rounded:.2%} < threshold after {retry_count} retries",
            "",
        ])

        logger.warning(
            "Confidence check FAILED after %d retries: %.2f < %.2f (sending to generate for web fallback)",
            retry_count,
            confidence_rounded,
            threshold,
        )

        return {
            "should_escalate": False,
            "current_node": "evaluate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }


def should_retry(state: AgentState) -> str:
    """Conditional edge: determine next node based on evaluation.

    Args:
        state: Current agent state.

    Returns:
        Next node name: "generate", "retry", or "escalate"
    """
    retrieval_confidence = state.get("retrieval_confidence", 0.0)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 1)
    threshold = settings.RETRIEVAL_CONFIDENCE_THRESHOLD
    query_intent = state.get("query_intent", "")
    query_type = state.get("query_type", "")

    if query_intent == "competitor" or query_type == "competitor_comparison":
        threshold = settings.RETRIEVAL_CONFIDENCE_THRESHOLD_COMPETITOR

    # Round to 2 decimals to avoid floating-point precision issues (0.5999 vs 0.60)
    confidence_rounded = round(retrieval_confidence, 2)

    if confidence_rounded >= threshold:
        return "generate"
    elif retry_count < max_retries:
        return "retry"
    else:
        # Out of retries: still go to generate so it can try web search + LLM (no chunks → web fallback)
        return "generate"
