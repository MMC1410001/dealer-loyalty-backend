"""Clarify node: ask user which product they meant when fuzzy match is not confident enough."""

import logging
from typing import Dict, Any

from backend.src.agent.state import AgentState

logger = logging.getLogger(__name__)


def clarify_node(state: AgentState) -> Dict[str, Any]:
    """Build a clarification message listing top product candidates and return state for output.

    Reads product_candidates from state (list of product names from classifier).
    Sets generated_response so the graph can go straight to output (no RAG).
    """
    candidates = state.get("product_candidates") or []
    if not candidates:
        msg = "I wasn't sure which product you meant. Could you specify the product name?"
        logger.warning("Clarify node ran but product_candidates was empty")
    else:
        # Format: "Did you mean one of these? **Product A**, **Product B**. Please specify which product you're asking about."
        listed = ", ".join(f"**{p}**" for p in candidates[:5])
        msg = f"Did you mean one of these? {listed}. Please specify which product you're asking about."
    return {
        "generated_response": msg,
        "current_node": "clarify",
        "pipeline_log": state.get("pipeline_log", []) + [
            "Clarify: asking user which product (fuzzy match not confident enough)",
            "",
        ],
    }
