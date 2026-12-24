"""LangGraph Agentic RAG module for Acme Paints Product Bot.

This module provides an agentic RAG system using LangGraph that:
- Classifies query intent
- Retrieves relevant documents with RBAC
- Evaluates confidence with retry logic
- Generates grounded responses
- Validates citations

Usage:
    from backend.src.agent import run_agent

    result = run_agent(
        query="What products does Acme Paints have?",
        persona="dealer"
    )
    print(result["final_response"])
"""

from backend.src.agent.graph import run_agent, get_rag_agent, build_rag_agent
from backend.src.agent.state import AgentState, create_initial_state

__all__ = [
    "run_agent",
    "get_rag_agent",
    "build_rag_agent",
    "AgentState",
    "create_initial_state",
]
