"""Agent state schema for LangGraph RAG workflow.

Defines the state that flows through the agentic RAG graph.
Enhanced with:
- Query intent for routing
- Product family detection
- Conversation memory
- Classification method tracking
"""

from dataclasses import dataclass
from typing import Optional, TypedDict, List


@dataclass
class RetrievedChunk:
    """A retrieved chunk with metadata."""

    chunk_id: str
    text: str
    score: float
    product_name: str
    document_type: str
    page_number: int
    access_level: str
    product_family: str = "unknown"
    version: str = "1.0"

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "score": self.score,
            "product_name": self.product_name,
            "document_type": self.document_type,
            "page_number": self.page_number,
            "access_level": self.access_level,
            "product_family": self.product_family,
            "version": self.version,
        }

    def to_citation(self) -> str:
        """Format as citation string."""
        return f"{self.product_name} ({self.product_family}) - {self.document_type.upper()}, Page {self.page_number}"


@dataclass
class ConversationTurn:
    """A single turn in the conversation history."""

    role: str  # "user" or "assistant"
    content: str
    query_type: Optional[str] = None
    detected_product: Optional[str] = None
    confidence: float = 0.0


class AgentState(TypedDict, total=False):
    """State that flows through the LangGraph RAG agent.

    This state is passed between nodes and accumulates information
    as the query moves through the pipeline.

    Enhanced with:
    - query_intent: Raw intent for routing (pricing, warranty, pis, brochure, comparison, general)
    - detected_product_family: Product family for better retrieval
    - classification_method: How classification was done (rule/semantic/fallback)
    - conversation_history: Multi-turn conversation memory
    """

    # ===== INPUT =====
    query: str  # User's original question
    user_id: str  # User identifier
    persona: str  # "dealer" or "internal" for RBAC
    session_id: str  # Session identifier for logging

    # ===== CONVERSATION MEMORY =====
    conversation_history: List[dict]  # List of previous turns
    conversation_memory: Optional[dict]  # Entity memory (current product, history, etc.)

    # ===== CLASSIFICATION (Enhanced) =====
    query_type: str  # brand_overview, product_specific, pricing, warranty, etc.
    query_intent: str  # Raw intent for routing (pricing, warranty, pis, brochure, comparison, general)
    detected_product: Optional[str]  # Product name if mentioned
    detected_product_family: Optional[str]  # Product family (calista, style, one, etc.)
    product_candidates: Optional[List[str]]  # When fuzzy match not confident: top product names to ask user
    comparison_families: Optional[List[str]]  # For comparison queries: all families mentioned
    classification_confidence: float  # Confidence in classification
    classification_reasoning: str  # Why this classification
    classification_method: str  # "rule", "semantic", or "fallback" - NO LLM

    # ===== COREFERENCE RESOLUTION / QUERY REWRITING =====
    resolved_query: Optional[str]  # Query with product context injected
    resolution_method: Optional[str]  # How resolved (llm_rewrite, anaphoric, topic_continuation, etc.)
    is_comparison_query: bool  # Whether this is a comparison query
    comparison_products: Optional[List[str]]  # Products to compare
    rewrite_cost_usd: Optional[float]  # LLM rewrite cost (if used)
    rewrite_latency_ms: Optional[int]  # LLM rewrite latency (if used)

    # ===== RETRIEVAL =====
    retrieved_chunks: List[dict]  # List of chunk dictionaries
    retrieval_confidence: float  # Confidence in retrieval quality
    retrieval_strategy: str  # "hybrid", "semantic_only", "keyword_expanded"
    filter_attempt: int  # Current filter broadening attempt (0, 1, 2)
    # Embedding cost tracking
    embedding_tokens: int  # Tokens used for query embedding
    embedding_cost_usd: float  # Cost in USD for embedding
    embedding_latency_ms: int  # Embedding generation latency in milliseconds
    retrieval_latency_ms: int  # Total retrieval latency in milliseconds

    # ===== GENERATION =====
    generated_response: str  # LLM-generated answer
    llm_confidence: float  # LLM's confidence in answer
    citations: List[str]  # Formatted citation strings

    # ===== TOKEN & COST TRACKING =====
    tokens: dict  # {"prompt": int, "completion": int, "total": int}
    cost_usd: float  # Cost in USD for this query
    llm_model: str  # Model used for generation
    llm_latency_ms: int  # LLM generation latency in milliseconds

    # ===== VALIDATION =====
    citations_valid: bool  # Whether citations match sources
    validation_errors: List[str]  # Any validation issues

    # ===== CONTROL FLOW =====
    retry_count: int  # Number of retries attempted
    max_retries: int  # Maximum retries allowed
    should_escalate: bool  # True = "I don't know" response
    current_node: str  # Current node in the graph (for debugging)

    # ===== OUTPUT =====
    final_response: str  # Final response to user
    final_confidence: float  # Combined confidence score
    pipeline_log: List[str]  # Detailed execution log
    metadata: dict  # Additional metadata for observability


def create_initial_state(
    query: str,
    user_id: str = "anonymous",
    persona: str = "dealer",
    session_id: str = "",
    conversation_history: List[dict] = None,
    conversation_memory: dict = None,
) -> AgentState:
    """Create initial state for a new query.

    Args:
        query: User's question.
        user_id: User identifier.
        persona: User persona for RBAC.
        session_id: Session identifier.
        conversation_history: Previous conversation turns for context.
        conversation_memory: Entity memory dict (current product, history, etc.).

    Returns:
        Initialized AgentState.
    """
    import uuid
    from datetime import datetime

    if not session_id:
        session_id = str(uuid.uuid4())[:8]

    if conversation_history is None:
        conversation_history = []

    return AgentState(
        # Input
        query=query,
        user_id=user_id,
        persona=persona,
        session_id=session_id,
        # Conversation memory
        conversation_history=conversation_history,
        conversation_memory=conversation_memory,
        # Classification (will be filled by classify node)
        query_type="",
        query_intent="",
        detected_product=None,
        detected_product_family=None,
        product_candidates=None,
        comparison_families=None,
        classification_confidence=0.0,
        classification_reasoning="",
        classification_method="",
        # Coreference resolution / Query rewriting (will be filled by classify node)
        resolved_query=None,
        resolution_method=None,
        is_comparison_query=False,
        comparison_products=None,
        rewrite_cost_usd=None,
        rewrite_latency_ms=None,
        # Retrieval (will be filled by retrieve node)
        retrieved_chunks=[],
        retrieval_confidence=0.0,
        retrieval_strategy="hybrid",
        filter_attempt=0,
        embedding_tokens=0,
        embedding_cost_usd=0.0,
        embedding_latency_ms=0,
        retrieval_latency_ms=0,
        # Generation (will be filled by generate node)
        generated_response="",
        llm_confidence=0.0,
        citations=[],
        # Token & cost tracking
        tokens={},
        cost_usd=0.0,
        llm_model="",
        llm_latency_ms=0,
        # Validation (will be filled by validate node)
        citations_valid=True,
        validation_errors=[],
        # Control flow
        retry_count=0,
        max_retries=1,
        should_escalate=False,
        current_node="start",
        # Output
        final_response="",
        final_confidence=0.0,
        pipeline_log=[
            "=" * 60,
            "LANGGRAPH AGENTIC RAG PIPELINE",
            "=" * 60,
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Session: {session_id}",
            f"Query: {query}",
            f"Persona: {persona}",
            f"History Turns: {len(conversation_history)}",
            f"Memory: {'Yes' if conversation_memory else 'No'}",
            "",
        ],
        metadata={},
    )
