"""LangGraph nodes for the RAG agent.

Includes:
- Classification node (uses HybridQueryClassifier - no LLM)
- Specialized RAG nodes (brand, product, technical, pricing, comparison, general)
- Routing logic for intent-based RAG selection
- Generation, validation, and output nodes
"""

from backend.src.agent.nodes.classify import classify_node
from backend.src.agent.nodes.retrieve import retrieve_node
from backend.src.agent.nodes.generate import generate_node
from backend.src.agent.nodes.evaluate import evaluate_node, should_retry
from backend.src.agent.nodes.validate import validate_node, citations_valid
from backend.src.agent.nodes.output import output_node, escalate_node
from backend.src.agent.nodes.retry import retry_node
from backend.src.agent.nodes.greet import greet_node
from backend.src.agent.nodes.clarify import clarify_node

# New: Specialized RAG nodes for intent-based routing
from backend.src.agent.nodes.specialized_rag import (
    brand_rag_node,
    product_rag_node,
    technical_rag_node,
    pricing_rag_node,
    comparison_rag_node,
    flipbook_rag_node,
    general_rag_node,
)

# New: Intent-based routing
from backend.src.agent.nodes.routing import route_by_intent

__all__ = [
    # Core nodes
    "classify_node",
    "retrieve_node",  # Keep for backwards compatibility
    "generate_node",
    "evaluate_node",
    "should_retry",
    "validate_node",
    "citations_valid",
    "output_node",
    "escalate_node",
    "retry_node",
    "greet_node",
    "clarify_node",
    # Specialized RAG nodes
    "brand_rag_node",
    "product_rag_node",
    "technical_rag_node",
    "pricing_rag_node",
    "comparison_rag_node",
    "flipbook_rag_node",
    "general_rag_node",
    # Routing
    "route_by_intent",
]
