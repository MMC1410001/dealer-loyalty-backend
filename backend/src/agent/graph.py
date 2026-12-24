"""LangGraph RAG Agent workflow definition.

Builds the AGENTIC RAG graph that orchestrates:
- Query classification (Rule + Semantic, NO LLM cost)
- Intent-based routing to specialized RAG nodes
- Retrieval with RBAC and doc-type optimization
- Confidence evaluation with retry logic
- LLM generation with context
- Citation validation
- Final output

Architecture (True Agentic RAG):

                    ┌─────────────┐
                    │  CLASSIFY   │  ← Rule + Semantic (no LLM)
                    │  (no LLM)   │
                    └──────┬──────┘
                           │
                    ┌──────┴──────┐
                    │   ROUTER    │  ← Intent-based routing
                    └──────┬──────┘
                           │
         ┌─────────────────┼─────────────────┐
         │         │       │       │         │
         ▼         ▼       ▼       ▼         ▼
    ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
    │ BRAND  │ │PRODUCT │ │ TECH   │ │PRICING │ │GENERAL │
    │  RAG   │ │  RAG   │ │  RAG   │ │  RAG   │ │  RAG   │
    └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘
         │         │       │       │         │
         └─────────┴───────┼───────┴─────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  EVALUATE   │◄──────┐
                    └──────┬──────┘       │
                           │              │
              ┌────────────┼────────────┐ │
              │            │            │ │
              ▼            ▼            ▼ │
        ┌─────────┐  ┌─────────┐  ┌─────────┐
        │ ESCALATE│  │GENERATE │  │  RETRY  │
        └────┬────┘  └────┬────┘  └────┬────┘
             │            │            │
             │            ▼            │
             │     ┌─────────────┐     │
             │     │  VALIDATE   │     │
             │     └──────┬──────┘     │
             │            │            │
             │       ┌────┴────┐       │
             │       ▼         │       │
             │  ┌─────────┐    │       │
             └──►  OUTPUT  ◄───┘       │
                └─────────┘            │
                                       │
                    └──────────────────┘
"""

import logging
from typing import List

from langgraph.graph import StateGraph, END

from backend.src.agent.state import AgentState, create_initial_state
from backend.src.agent.nodes import (
    classify_node,
    retrieve_node,  # Keep as fallback
    generate_node,
    evaluate_node,
    validate_node,
    output_node,
    escalate_node,
    retry_node,
    should_retry,
    citations_valid,
    greet_node,
    clarify_node,
    # New specialized RAG nodes
    brand_rag_node,
    product_rag_node,
    technical_rag_node,
    pricing_rag_node,
    comparison_rag_node,
    flipbook_rag_node,
    general_rag_node,
    # New routing
    route_by_intent,
)

logger = logging.getLogger(__name__)


def build_rag_agent() -> StateGraph:
    """Build the LangGraph Agentic RAG agent with intent-based routing.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    # Create the graph with our state schema
    workflow = StateGraph(AgentState)

    # ===== ADD NODES =====

    # Classification (uses HybridQueryClassifier - NO LLM)
    workflow.add_node("classify", classify_node)

    # Specialized RAG nodes (intent-based retrieval)
    workflow.add_node("brand_rag", brand_rag_node)
    workflow.add_node("product_rag", product_rag_node)
    workflow.add_node("technical_rag", technical_rag_node)
    workflow.add_node("pricing_rag", pricing_rag_node)
    workflow.add_node("comparison_rag", comparison_rag_node)
    workflow.add_node("flipbook_rag", flipbook_rag_node)
    workflow.add_node("general_rag", general_rag_node)
    workflow.add_node("greet", greet_node)
    workflow.add_node("clarify", clarify_node)

    # Legacy unified retrieve (kept for backwards compatibility / retry)
    workflow.add_node("retrieve", retrieve_node)

    # Evaluation, generation, validation, output
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("validate", validate_node)
    workflow.add_node("output", output_node)
    workflow.add_node("escalate", escalate_node)
    workflow.add_node("retry", retry_node)

    # ===== SET ENTRY POINT =====
    workflow.set_entry_point("classify")

    # ===== ADD EDGES =====

    # Classify -> Route to specialized RAG based on intent
    workflow.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "brand_rag": "brand_rag",
            "product_rag": "product_rag",
            "technical_rag": "technical_rag",
            "pricing_rag": "pricing_rag",
            "comparison_rag": "comparison_rag",
            "flipbook_rag": "flipbook_rag",
            "general_rag": "general_rag",
            "greet": "greet",
            "clarify": "clarify",
        },
    )

    # All specialized RAG nodes -> Evaluate
    workflow.add_edge("brand_rag", "evaluate")
    workflow.add_edge("product_rag", "evaluate")
    workflow.add_edge("technical_rag", "evaluate")
    workflow.add_edge("pricing_rag", "evaluate")
    workflow.add_edge("comparison_rag", "evaluate")
    workflow.add_edge("flipbook_rag", "evaluate")
    workflow.add_edge("general_rag", "evaluate")
    workflow.add_edge("greet", "output")
    workflow.add_edge("clarify", "output")

    # Legacy retrieve -> Evaluate (for retry path)
    workflow.add_edge("retrieve", "evaluate")

    # Evaluate -> (Generate | Retry | Escalate) based on confidence
    workflow.add_conditional_edges(
        "evaluate",
        should_retry,
        {
            "generate": "generate",
            "retry": "retry",
            "escalate": "escalate",
        },
    )

    # Retry -> Retrieve (uses general retrieval with reformulated query)
    workflow.add_edge("retry", "retrieve")

    # Escalate -> Output (give up gracefully)
    workflow.add_edge("escalate", "output")

    # Generate -> Validate (check citations)
    workflow.add_edge("generate", "validate")

    # Validate -> (Output | Generate) based on citation validity
    workflow.add_conditional_edges(
        "validate",
        citations_valid,
        {
            "output": "output",
            "regenerate": "generate",  # Retry generation if citations invalid
        },
    )

    # Output -> END
    workflow.add_edge("output", END)

    # Compile and return
    logger.info("Built LangGraph Agentic RAG agent with %d nodes (7 specialized RAG)", 14)
    return workflow.compile()


# Singleton agent instance
_agent_instance = None


def get_rag_agent():
    """Get or create singleton RAG agent instance."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = build_rag_agent()
        logger.info("Initialized LangGraph Agentic RAG agent")
    return _agent_instance


def reset_agent():
    """Reset the agent instance (useful for testing)."""
    global _agent_instance
    _agent_instance = None
    logger.info("Reset LangGraph agent instance")


def run_agent(
    query: str,
    user_id: str = "anonymous",
    persona: str = "dealer",
    session_id: str = "",
    conversation_history: List[dict] = None,
    conversation_memory: dict = None,
) -> dict:
    """Run the Agentic RAG agent on a query with contextual memory.

    This is the main entry point for using the agentic RAG system.

    Features:
    - Fast classification (Rule + Semantic, NO LLM cost)
    - Intent-based routing to specialized RAG nodes
    - Coreference resolution with entity memory
    - Self-correction with retry logic
    - Citation validation
    - Conversation memory support

    Args:
        query: User's question.
        user_id: User identifier.
        persona: User persona for RBAC ("dealer" or "internal").
        session_id: Session identifier for logging.
        conversation_history: Previous conversation turns for context.
        conversation_memory: Entity memory dict (current product, history, etc.).

    Returns:
        Dictionary with:
        - final_response: The answer to display
        - final_confidence: Combined confidence score
        - citations: List of citation strings
        - pipeline_log: Detailed execution log
        - metadata: Additional metadata
        - query_type: Classified query type
        - query_intent: Raw intent (pricing, warranty, pis, etc.)
        - classification_method: How query was classified (rule/semantic/fallback)
        - detected_product: Product name if mentioned (may be resolved from memory)
        - retrieval_confidence: Confidence in retrieval
        - llm_confidence: LLM's confidence
        - retry_count: Number of retries
        - conversation_memory: Updated entity memory (pass back to next query)
        - resolution_method: How coreference was resolved (if applicable)

    Example:
        >>> result = run_agent(
        ...     query="What about the warranty?",
        ...     persona="dealer",
        ...     conversation_memory={"current_product": "Calista Ever Clear", ...}
        ... )
        >>> print(result["detected_product"])  # "Calista Ever Clear" (resolved from memory)
    """
    # Create initial state
    state = create_initial_state(
        query=query,
        user_id=user_id,
        persona=persona,
        session_id=session_id,
        conversation_history=conversation_history or [],
        conversation_memory=conversation_memory,
    )

    # Get agent and run
    agent = get_rag_agent()

    logger.info(
        "Running Agentic RAG: query='%s', persona=%s, has_memory=%s",
        query[:50],
        persona,
        bool(conversation_memory),
    )

    # Invoke the graph
    result = agent.invoke(state)

    logger.info(
        "Agentic RAG completed: confidence=%.2f, escalated=%s, method=%s, resolved=%s",
        result.get("final_confidence", 0),
        result.get("should_escalate", False),
        result.get("classification_method", "unknown"),
        result.get("resolution_method", "none"),
    )

    return {
        "final_response": result.get("final_response", ""),
        "final_confidence": result.get("final_confidence", 0.0),
        "citations": result.get("citations", []),
        "pipeline_log": result.get("pipeline_log", []),
        "metadata": result.get("metadata", {}),
        # Classification results
        "query_type": result.get("query_type", ""),
        "query_intent": result.get("query_intent", ""),
        "classification_method": result.get("classification_method", ""),
        "classification_confidence": result.get("classification_confidence", 0.0),
        "detected_product": result.get("detected_product"),
        "detected_product_family": result.get("detected_product_family"),
        # Coreference resolution results
        "resolved_query": result.get("resolved_query"),
        "resolution_method": result.get("resolution_method"),
        "is_comparison_query": result.get("is_comparison_query", False),
        "comparison_products": result.get("comparison_products"),
        # Entity memory (pass back to caller for next query)
        "conversation_memory": result.get("conversation_memory"),
        # Retrieval results
        "retrieval_confidence": result.get("retrieval_confidence", 0.0),
        "retrieval_strategy": result.get("retrieval_strategy", ""),
        "retrieved_chunks": result.get("retrieved_chunks", []),
        # Generation results
        "llm_confidence": result.get("llm_confidence", 0.0),
        "retry_count": result.get("retry_count", 0),
        # Token & cost tracking (LLM)
        "tokens": result.get("tokens", {}),
        "cost_usd": result.get("cost_usd", 0.0),  # LLM cost
        "llm_model": result.get("llm_model", ""),
        "llm_latency_ms": result.get("llm_latency_ms", 0),
        # Embedding cost tracking
        "embedding_tokens": result.get("embedding_tokens", 0),
        "embedding_cost_usd": result.get("embedding_cost_usd", 0.0),
        "embedding_latency_ms": result.get("embedding_latency_ms", 0),
        "retrieval_latency_ms": result.get("retrieval_latency_ms", 0),
    }


# Sync wrapper kept for callers that expected an async entrypoint name; use run_agent directly.
def arun_agent(
    query: str,
    user_id: str = "anonymous",
    persona: str = "dealer",
    session_id: str = "",
    conversation_history: List[dict] = None,
    conversation_memory: dict = None,
):
    """Thin wrapper around run_agent (sync). Prefer run_agent for new code."""
    return run_agent(query, user_id, persona, session_id, conversation_history, conversation_memory)
