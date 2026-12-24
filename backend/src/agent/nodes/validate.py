"""Validation node for citation and response verification.

Ensures generated citations match retrieved sources.
"""

import logging

from backend.src.agent.state import AgentState

logger = logging.getLogger(__name__)


def validate_node(state: AgentState) -> dict:
    """Validate generated response and citations.

    This node:
    - Verifies citations match retrieved chunks
    - Checks for hallucinated sources
    - Flags any validation errors

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    citations = state.get("citations", [])
    chunks = state.get("retrieved_chunks", [])
    generated_response = state.get("generated_response", "")

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: VALIDATE",
        "-" * 40,
        f"Citations to validate: {len(citations)}",
        f"Available chunks: {len(chunks)}",
    ]

    errors = []

    # Get list of valid product names from chunks (empty when 0 chunks, e.g. web-sourced answer)
    valid_sources = set()
    for chunk in chunks:
        valid_sources.add(chunk["product_name"].lower())
        # Also add variations
        product_lower = chunk["product_name"].lower()
        if " - " in product_lower:
            valid_sources.add(product_lower.split(" - ")[0])

    log_entries.append(f"Valid sources: {len(valid_sources)}")

    # When no chunks (e.g. web-sourced answer), accept any citations (empty or web links)
    if not chunks:
        log_entries.extend(["Validation: PASSED (web-sourced answer)", ""])
        return {
            "citations_valid": True,
            "validation_errors": [],
            "current_node": "validate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    # Validate each citation
    for citation in citations:
        citation_lower = citation.lower()

        # Check if citation references a valid source
        found_match = False
        for source in valid_sources:
            if source in citation_lower:
                found_match = True
                break

        if not found_match:
            # Check if it's a generic match (e.g., "BROCHURE" or "PIS")
            if any(doc_type in citation_lower for doc_type in ["brochure", "pis", "warranty", "training"]):
                found_match = True  # Accept generic doc type citations

        if not found_match:
            errors.append(f"Unmatched citation: {citation}")

    # Check for response quality
    if len(generated_response) < 20:
        errors.append("Response too short")

    if "I don't know" in generated_response and len(chunks) > 0:
        # LLM said "I don't know" but we had context - might be overly cautious
        log_entries.append("WARNING: LLM declined despite available context")

    # Determine if valid
    citations_valid = len(errors) == 0

    if citations_valid:
        log_entries.extend([
            "Validation: PASSED",
            f"All {len(citations)} citations verified",
            "",
        ])
    else:
        log_entries.extend([
            "Validation: WARNINGS",
            f"Issues found: {len(errors)}",
        ])
        for error in errors:
            log_entries.append(f"  - {error}")
        log_entries.append("")

    logger.info(
        "Citation validation: %s (%d errors)",
        "PASSED" if citations_valid else "WARNINGS",
        len(errors),
    )

    return {
        "citations_valid": citations_valid,
        "validation_errors": errors,
        "current_node": "validate",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
    }


def citations_valid(state: AgentState) -> str:
    """Conditional edge: check if citations are valid.

    Args:
        state: Current agent state.

    Returns:
        Next node: "output" or "regenerate"
    """
    if state.get("citations_valid", True):
        return "output"
    elif state.get("retry_count", 0) < 2:
        return "regenerate"
    else:
        return "output"  # Accept with warnings after retries
