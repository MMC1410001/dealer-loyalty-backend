"""Pydantic response models returned by HTTP APIs (OpenAPI schemas for ``/docs``)."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class OTPRequestResponse(BaseModel):
    """OTP requested successfully; client must retain ``login_challenge`` for verify-otp."""

    message: str = Field(..., description="Human-readable status.")
    login_challenge: Optional[str] = Field(
        None,
        description="One-time id to send on verify-otp; binds login to this OTP request.",
    )


class AuthMeResponse(BaseModel):
    """Authenticated user profile from server state (call after verify-otp; do not cache in localStorage)."""

    user_id: str
    username: Optional[str] = None
    persona: Optional[str] = None
    name: Optional[str] = None
    session_id: Optional[str] = Field(
        None,
        description="Active chat session id for this user (from MongoDB).",
    )


class LoginResponse(BaseModel):
    """Successful OTP verification.

    Default (``API_AUTH_MINIMAL_LOGIN_RESPONSE=true``): only ``ok`` (+ HttpOnly cookie).
    Legacy mode includes profile fields — prefer ``GET /api/auth/me`` instead of persisting them client-side.
    """

    ok: bool = Field(True, description="OTP verified and session established.")
    user_id: Optional[str] = Field(None, description="Legacy: Mongo user id (use /api/auth/me instead).")
    username: Optional[str] = Field(None, description="Legacy: phone (use /api/auth/me instead).")
    persona: Optional[str] = Field(None, description="Legacy: persona (use /api/auth/me instead).")
    name: Optional[str] = Field(None, description="Legacy: display name (use /api/auth/me instead).")
    session_id: Optional[str] = Field(None, description="Legacy: chat session id (use /api/auth/me instead).")
    access_token: Optional[str] = Field(
        default=None,
        description=(
            "Bearer JWT when API_AUTH_RETURN_TOKEN_IN_BODY=true; otherwise use HttpOnly auth cookie."
        ),
    )


class SessionResponse(BaseModel):
    """One chat session row as returned by list/create session APIs."""

    id: str = Field(..., description="Session id; send as `session_id` on chat requests for threading.")
    user_id: str = Field(..., description="Owner user id.")
    persona: str
    title: Optional[str] = None
    started_at: datetime
    updated_at: datetime
    is_active: bool
    message_count: int


class MessageResponse(BaseModel):
    """Single message in a transcript (`GET .../messages` returns an ordered list)."""

    role: str = Field(..., description="`user` or `assistant`.")
    content: str
    message_id: Optional[str] = Field(
        None,
        description="Populated for assistant turns; use with `POST /api/feedback/{message_id}`.",
    )
    citations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Non-streaming chat response: answer text, citations, ids, and optional timings."""

    response: str = Field(..., description="Assistant answer (Markdown/GFM).")
    confidence: float
    citations: List[str] = Field(default_factory=list)
    message_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Load-test / client-visible phase timings (ms). Server-only SLOs (uptime, 5xx%, retry success) need APM — not derivable from k6 alone.
    retrieval_time_ms: Optional[int] = Field(
        default=None,
        description=(
            "Wall-clock ms for the router retrieval phase: session-backed context merge, parallel "
            "product resolution / intent refinement, route() (catalog + RAG + JSON store), and compose(). "
            "Excludes the main answer LLM. For vector/SQL index latency only, see "
            "qdrant_vector_query_time_ms and sqlite_index_query_time_ms."
        ),
    )
    llm_time_ms: Optional[int] = Field(
        default=None,
        description="Wall-clock ms for the main answer LLM call (generate/stream through completion). 0 when served from cache, composer-only, or fixed responses.",
    )
    total_time_ms: Optional[int] = Field(
        default=None,
        description="Wall-clock ms for the full server-side query handler (same perf_counter origin as stream_time_to_first_chunk_ms): load, routing, generation, persistence.",
    )
    qdrant_vector_query_time_ms: int = Field(
        default=0,
        description="Sum of wall-clock ms spent inside Qdrant client query_points calls for this request (0 if none ran).",
    )
    sqlite_index_query_time_ms: int = Field(
        default=0,
        description="Sum of wall-clock ms spent executing SQL on the KB JSON SQLite index (json_store) for this request (0 if none ran).",
    )
    stream_time_to_first_chunk_ms: Optional[int] = Field(
        default=None,
        description=(
            "Streaming: ms from the same server-side start as total_time_ms until the first non-empty model "
            "text delta. If there was no streamed delta, set to max(0, total_time_ms - llm_time_ms) so "
            "clients always get a number (approx. pre-main-LLM wall); not identical to true TTFT in that case."
        ),
    )


class FeedbackResponse(BaseModel):
    """Outcome of a feedback submission."""

    success: bool
    message: str = Field(..., description="Human-readable result for clients and QA.")
