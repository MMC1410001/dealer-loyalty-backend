"""Pydantic models for conversation storage.

Complete schema with:
- Q&A pairs in single document
- Full analytics (tokens, cost, latency breakdown)
- User feedback (thumbs up/down)
- Trace ID for debugging
- Sources with full chunk details
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


def generate_trace_id() -> str:
    """Generate a unique trace ID for request tracing."""
    return str(uuid.uuid4())


class Source(BaseModel):
    """Source chunk used in generating response."""

    chunk_id: Optional[str] = None
    product_name: Optional[str] = None
    doc_type: Optional[str] = None
    page: Optional[int] = None
    score: Optional[float] = None
    text_snippet: Optional[str] = None  # First 200 chars of chunk

    def to_citation(self) -> str:
        """Format as citation string (same style as at generation time)."""
        name = self.product_name or "Unknown"
        doc = (self.doc_type or "unknown").upper()
        p = self.page if self.page is not None else 0
        return f"{name} - {doc}, Page {p}"


class TokenUsage(BaseModel):
    """Token usage for cost tracking."""

    prompt: int = 0
    completion: int = 0
    total: int = 0


class LatencyBreakdown(BaseModel):
    """Latency breakdown by pipeline stage."""

    classification_ms: Optional[int] = None
    retrieval_ms: Optional[int] = None
    embedding_ms: Optional[int] = None  # Embedding generation time
    rerank_ms: Optional[int] = None
    llm_ms: Optional[int] = None


class Analytics(BaseModel):
    """Complete analytics for a Q&A exchange."""

    # Classification
    query_type: Optional[str] = None
    query_intent: Optional[str] = None
    detected_product: Optional[str] = None
    detected_product_family: Optional[str] = None
    classification_method: Optional[str] = None  # "rule", "semantic", "fallback"
    classification_confidence: Optional[float] = None

    # Retrieval
    retrieval_strategy: Optional[str] = None
    retrieval_confidence: Optional[float] = None
    chunks_retrieved: Optional[int] = None
    chunks_after_rerank: Optional[int] = None

    # LLM
    llm_model: Optional[str] = None
    llm_confidence: Optional[float] = None

    # Final
    final_confidence: Optional[float] = None
    escalated: bool = False

    # Performance
    latency_ms: Optional[int] = None
    latency_breakdown: Optional[LatencyBreakdown] = None

    # Cost
    tokens: Optional[TokenUsage] = None
    cost_usd: Optional[float] = None  # Total cost (LLM + embedding)
    llm_cost_usd: Optional[float] = None  # LLM generation cost only
    embedding_tokens: Optional[int] = None  # Tokens used for embedding
    embedding_cost_usd: Optional[float] = None  # Embedding cost only

    # Debug
    retry_count: int = 0
    route_path: List[str] = Field(default_factory=list)


class Feedback(BaseModel):
    """User feedback for a response."""

    rating: Optional[str] = None  # "helpful" | "not_helpful" | null
    rated_at: Optional[datetime] = None
    comment: Optional[str] = None


class Debug(BaseModel):
    """Debug information for troubleshooting."""

    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    raw_scores: List[float] = Field(default_factory=list)


class DisplayInfo(BaseModel):
    """Human-readable display info for MongoDB Compass."""

    title: Optional[str] = None  # e.g., "Warranty - Calista"
    status: Optional[str] = None  # e.g., "OK 78%"
    duration: Optional[str] = None  # e.g., "2.1s"


class Question(BaseModel):
    """User question in a Q&A pair."""

    content: str
    asked_at: datetime = Field(default_factory=datetime.now)


class Response(BaseModel):
    """Assistant response in a Q&A pair."""

    content: str
    generated_at: datetime = Field(default_factory=datetime.now)


class OTPRecord(BaseModel):
    """Record for storing OTP for phone verification."""

    phone_number: str
    otp: str
    expires_at: datetime
    persona: str = "dealer"
    created_at: datetime = Field(default_factory=datetime.now)
    login_challenge: Optional[str] = Field(
        default=None,
        description="One-time id returned from request-otp; required on verify-otp.",
    )


class QAPair(BaseModel):
    """Complete Q&A exchange with all metadata.

    This is the main document stored in MongoDB messages collection.
    Each document contains question + response + sources + analytics + feedback.
    """

    id: Optional[str] = None  # MongoDB _id

    # Tracing
    trace_id: str = Field(default_factory=generate_trace_id)
    environment: str = "dev"
    app_version: str = "1.0.0"

    # Session linkage
    session_id: str
    user_id: str
    persona: str = "dealer"
    message_index: int = 0  # Order within session

    # Q&A pair
    question: Question
    response: Response

    # Sources
    sources: List[Source] = Field(default_factory=list)

    # Analytics
    analytics: Optional[Analytics] = None

    # Metadata (dynamic response details like product_images, sections)
    metadata: dict = Field(default_factory=dict)

    # User feedback
    feedback: Optional[Feedback] = None

    # Debug info
    debug: Optional[Debug] = None

    # Display helper for MongoDB Compass
    _display: Optional[DisplayInfo] = None


class Session(BaseModel):
    """Chat session (conversation thread)."""

    id: str
    user_id: str
    persona: str = "dealer"
    title: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    is_active: bool = True
    message_count: int = 0


class User(BaseModel):
    """User in the system."""

    id: Optional[str] = None
    username: str
    persona: str = "dealer"
    created_at: datetime = Field(default_factory=datetime.now)
    last_active: datetime = Field(default_factory=datetime.now)


class ArchivedSession(BaseModel):
    """Archived session (soft-deleted)."""

    # Original session data
    id: str
    user_id: str
    persona: str
    title: Optional[str] = None
    started_at: datetime
    updated_at: datetime
    message_count: int

    # All messages from the session
    messages: List[QAPair] = Field(default_factory=list)

    # Archive metadata
    archived_at: datetime = Field(default_factory=datetime.now)
    archived_by: str = "user"  # "user" or "system"
    archive_reason: str = "user_delete"  # "user_delete" or "retention_policy"


class ConversationHistoryItem(BaseModel):
    """Lightweight history item for LLM context."""

    role: str
    content: str
    query_type: Optional[str] = None
    detected_product: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for agent state."""
        return {
            "role": self.role,
            "content": self.content,
            "query_type": self.query_type,
            "detected_product": self.detected_product,
        }


class ConversationMemory(BaseModel):
    """Entity memory for contextual conversation tracking.

    Tracks product context across conversation turns to enable:
    - Follow-up questions: "What about its warranty?" -> uses current_product
    - Context switching: "Style Power Bright warranty?" -> updates current_product
    - Comparisons: "Compare both" -> uses comparison_set from product_history

    Based on Mem0-style entity memory architecture.
    Stored per-session in MongoDB sessions collection.
    """

    session_id: str

    # === PRODUCT CONTEXT ===
    # Current product being discussed (most recent)
    current_product: Optional[str] = None
    current_product_family: Optional[str] = None

    # Product history (ordered, most recent last)
    # Used for comparison queries and context recovery
    product_history: List[str] = Field(default_factory=list)
    max_history_size: int = 5

    # Explicitly set comparison products (when user asks to compare)
    comparison_set: List[str] = Field(default_factory=list)

    # === INTENT CONTEXT ===
    # Last intent helps with topic continuation
    last_intent: Optional[str] = None  # "warranty", "pricing", "features", etc.
    last_query_type: Optional[str] = None  # "product_specific", "brand_overview", etc.

    # Last resolved product ids/names (from router) for follow-up resolution
    last_products: List[str] = Field(default_factory=list)

    # === FOLLOW-UP HELPERS ===
    # When user asks margin calc with placeholder "X", store what to compute next when they send a number.
    pending_margin_calc: Optional[dict] = None  # {"margin_percent": 20, "target": "MRP"|"DPL"}

    # Remember competitor range/product term(s) for short follow-ups like "acme equivalent products for said products".
    pending_competitor_terms: Optional[List[str]] = None

    # Persisted reply length preference: "short" | "detailed" (set when user asks e.g. "keep answers brief").
    answer_style_preference: Optional[str] = None

    # Last user question and assistant answer snippet for follow-up context.
    last_question: Optional[str] = None
    last_answer_snippet: Optional[str] = None

    # === CONVERSATION SUMMARY ===
    # LLM-generated summary for long conversations (after 5 turns)
    # Based on research from Mem0, LangChain ConversationSummaryBufferMemory
    conversation_summary: Optional[str] = None
    last_summary_turn: int = 0  # Turn count when last summary was generated
    summary_cost_usd: float = 0.0  # Cumulative summarization cost

    # === TIMESTAMPS ===
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    def update_product_context(
        self,
        product: Optional[str] = None,
        product_family: Optional[str] = None,
        intent: Optional[str] = None,
        query_type: Optional[str] = None,
    ) -> None:
        """Update memory with new product context.

        Called after classification to track what product is being discussed.

        Args:
            product: Product name if detected in query
            product_family: Product family if detected
            intent: Query intent (warranty, pricing, pis, etc.)
            query_type: Query type (product_specific, brand_overview, etc.)
        """
        # Update product context if a new product is mentioned
        if product and product != self.current_product:
            self.current_product = product
            # Add to history if not already the most recent
            if not self.product_history or self.product_history[-1] != product:
                self.product_history.append(product)
                # Keep history bounded
                if len(self.product_history) > self.max_history_size:
                    self.product_history = self.product_history[-self.max_history_size:]

        if product_family:
            self.current_product_family = product_family

        if intent:
            self.last_intent = intent

        if query_type:
            self.last_query_type = query_type

        self.updated_at = datetime.now()

    def set_comparison_set(self, products: List[str]) -> None:
        """Set products for comparison query.

        Called when user explicitly asks to compare products.

        Args:
            products: List of product names to compare
        """
        self.comparison_set = products
        self.updated_at = datetime.now()

    def get_comparison_products(self) -> List[str]:
        """Get products for comparison.

        Returns explicitly set comparison_set if it has 2+ products,
        otherwise returns last 2 products from history.

        Returns:
            List of product names to compare (usually 2)
        """
        # Only use comparison_set if it has 2+ products
        if self.comparison_set and len(self.comparison_set) >= 2:
            return self.comparison_set
        # Default: last 2 unique products from history
        if len(self.product_history) >= 2:
            return self.product_history[-2:]
        # Fallback to comparison_set even if incomplete
        if self.comparison_set:
            return self.comparison_set
        return self.product_history

    def clear_comparison_set(self) -> None:
        """Clear comparison set after use."""
        self.comparison_set = []
        self.updated_at = datetime.now()

    def update_summary(
        self,
        summary: str,
        turn_count: int,
        cost_usd: float = 0.0,
    ) -> None:
        """Update the conversation summary.

        Called after LLM summarization to store the compressed context.

        Args:
            summary: LLM-generated summary text
            turn_count: Current turn count when summary was generated
            cost_usd: Cost of this summarization call
        """
        self.conversation_summary = summary
        self.last_summary_turn = turn_count
        self.summary_cost_usd += cost_usd
        self.updated_at = datetime.now()

    def to_dict(self) -> dict:
        """Convert to dictionary for agent state and MongoDB storage."""
        return {
            "session_id": self.session_id,
            "current_product": self.current_product,
            "current_product_family": self.current_product_family,
            "product_history": self.product_history,
            "comparison_set": self.comparison_set,
            "last_intent": self.last_intent,
            "last_query_type": self.last_query_type,
            "last_products": self.last_products[-5:] if self.last_products else self.product_history[-5:],
            "pending_margin_calc": self.pending_margin_calc,
            "pending_competitor_terms": self.pending_competitor_terms,
            "answer_style_preference": self.answer_style_preference,
            "last_question": self.last_question,
            "last_answer_snippet": self.last_answer_snippet,
            # Summary fields
            "conversation_summary": self.conversation_summary,
            "last_summary_turn": self.last_summary_turn,
            "summary_cost_usd": self.summary_cost_usd,
            # Timestamps
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def get_context_summary(self) -> str:
        """Get human-readable context summary for LLM prompt.

        Returns:
            String summary of current conversation context.
        """
        parts = []
        if self.current_product:
            parts.append(f"Current product: {self.current_product}")
        if self.current_product_family:
            parts.append(f"Product family: {self.current_product_family}")
        if len(self.product_history) > 1:
            recent = self.product_history[-3:]
            parts.append(f"Recently discussed: {', '.join(recent)}")
        if self.last_intent:
            parts.append(f"Last topic: {self.last_intent}")
        return " | ".join(parts) if parts else "No prior context"

    @classmethod
    def from_dict(cls, data: dict) -> "ConversationMemory":
        """Create ConversationMemory from dictionary.

        Args:
            data: Dictionary with memory fields (from MongoDB or agent state)

        Returns:
            ConversationMemory instance
        """
        # Handle datetime parsing
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.now()

        updated_at = data.get("updated_at")
        if isinstance(updated_at, str):
            updated_at = datetime.fromisoformat(updated_at)
        elif updated_at is None:
            updated_at = datetime.now()

        return cls(
            session_id=data.get("session_id", ""),
            current_product=data.get("current_product"),
            current_product_family=data.get("current_product_family"),
            product_history=data.get("product_history", []),
            comparison_set=data.get("comparison_set", []),
            last_intent=data.get("last_intent"),
            last_query_type=data.get("last_query_type"),
            last_products=data.get("last_products", [])[-5:],
            pending_margin_calc=data.get("pending_margin_calc"),
            pending_competitor_terms=data.get("pending_competitor_terms"),
            answer_style_preference=data.get("answer_style_preference"),
            last_question=data.get("last_question"),
            last_answer_snippet=data.get("last_answer_snippet"),
            # Summary fields
            conversation_summary=data.get("conversation_summary"),
            last_summary_turn=data.get("last_summary_turn", 0),
            summary_cost_usd=data.get("summary_cost_usd", 0.0),
            # Timestamps
            created_at=created_at,
            updated_at=updated_at,
        )


class ConversationSummaryRecord(BaseModel):
    """Record of a conversation summary for analytics and auditing.

    Stored in a separate collection for:
    - Analytics on summarization usage and costs
    - Debugging conversation context issues
    - Training data for future improvements
    """

    id: Optional[str] = None  # MongoDB _id

    # Session linkage
    session_id: str
    user_id: str

    # Summary content
    summary_text: str
    previous_summary: Optional[str] = None  # For recursive summarization tracking

    # Context at time of summarization
    turn_count: int
    products_discussed: List[str] = Field(default_factory=list)
    current_product: Optional[str] = None

    # Cost and performance
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now)
