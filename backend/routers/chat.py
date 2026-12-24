"""Chat and session HTTP API: product Q&A, SSE streaming, and Mongo-backed session threads.

**Identity**
- Query params `user_id` and `persona` default to anonymous / dealer for backwards compatibility.
- With a **valid Bearer JWT**, ``sub`` must match ``user_id`` on session create (**403** on mismatch).
  Query/chat ``persona`` follows the JWT profile; **POST /sessions** accepts ``dealer`` or ``internal`` in the body.

**QA**
- **500** responses use a generic `"Internal server error"` body; check server logs for the real stack trace.
- Session routes return **404** when `session_id` does not exist.
- **GET .../messages** returns alternating user/assistant messages; assistant entries include `message_id` for feedback.

**Performance**: blocking agent work runs on ``backend.app.executors`` thread pools so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import time
from typing import Annotated, Any, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from starlette.responses import StreamingResponse

from backend.app.executors import get_request_executor
from backend.models.requests import QueryRequest, CreateSessionRequest, UpdateSessionRequest
from backend.models.responses import (
    MessageResponse,
    QueryResponse,
    SessionResponse,
)
from backend.security.resource_auth import (
    require_session_owner,
    resolve_claimed_persona,
    resolve_session_create_persona,
    resolve_claimed_user_id,
)
from backend.services.agent_service import get_agent_service
from backend.services.session_service import get_session_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

_KEEPALIVE_INTERVAL_S = 12.0
_SESSION_NOT_FOUND_DETAIL = "Session not found"


def _effective_user_id(http_request: Request, query_user_id: str) -> str:
    """Resolve user id from JWT (authoritative) or query/body; **403** if JWT and claim differ."""
    return resolve_claimed_user_id(http_request, query_user_id)


def _effective_persona(http_request: Request, query_persona: str) -> str:
    """Resolve persona from JWT profile when present (query/chat routes)."""
    return resolve_claimed_persona(http_request, query_persona)


def _raise_internal_error(message: str, error: Exception) -> None:
    """Log internal details and return a generic 500 response."""
    logger.exception("%s (%s)", message, type(error).__name__)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal server error",
    )


def _query_stream_worker_body(
    q: queue.Queue,
    request: QueryRequest,
    user_id: str,
    persona: str,
) -> None:
    try:

        def on_delta(t: str):
            q.put(("delta", t))

        svc = get_agent_service()
        res = svc.process_query(
            query=request.query,
            user_id=user_id,
            persona=persona,
            session_id=request.session_id,
            on_llm_delta=on_delta,
        )
        q.put(("final", res))
    except Exception:
        logger.exception("query/stream worker failed")
        q.put(("error", "stream worker failed"))


def _sse_event_line(kind: str, payload: Any) -> Optional[str]:
    if kind == "delta":
        return f"data: {json.dumps({'type': 'delta', 'text': payload}, ensure_ascii=False)}\n\n"
    if kind == "final":
        return f"data: {json.dumps({'type': 'final', 'payload': payload}, ensure_ascii=False)}\n\n"
    if kind == "error":
        return f"data: {json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False)}\n\n"
    return None


def _pump_sse_queue(q: queue.Queue, future, keepalive_interval_s: float):
    last_out = time.monotonic()
    while not future.done() or not q.empty():
        try:
            kind, payload = q.get(timeout=0.05)
        except queue.Empty:
            if not future.done() and (time.monotonic() - last_out) >= keepalive_interval_s:
                yield ": ping\n\n"
                last_out = time.monotonic()
            continue
        last_out = time.monotonic()
        line = _sse_event_line(kind, payload)
        if line:
            yield line
    try:
        future.result(timeout=120)
    except Exception:
        logger.exception("query/stream worker raised after stream ended")


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Run one product assistant turn (JSON response)",
)
async def process_query(
    body: QueryRequest,
    http_request: Request,
    user_id: Annotated[str, Query(description="User ID (default: anonymous)")] = "anonymous",
    persona: Annotated[str, Query(description="Persona: dealer or internal")] = "dealer",
):
    """Process a user query. Uses router+composer pipeline (product catalog, JSON, RAG) when `USE_ROUTER_COMPOSER=true`.
    Runs blocking work in a thread pool so the event loop stays responsive under load.

    **Body**: `query` (required), optional `session_id` for conversation memory.
    **Query**: `user_id`, `persona` — JWT ``sub`` wins; persona follows profile when Bearer token is valid.
    **Response**: see `QueryResponse` (answer markdown, citations, timings, `message_id` for feedback).
    """
    try:
        eff_user = _effective_user_id(http_request, user_id)
        eff_persona = _effective_persona(http_request, persona)
        if body.session_id:
            require_session_owner(http_request, body.session_id)
        agent_service = get_agent_service()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            get_request_executor(),
            lambda: agent_service.process_query(
                query=body.query,
                user_id=eff_user,
                persona=eff_persona,
                session_id=body.session_id,
            ),
        )
        return QueryResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Query processing failed", e)


@router.post(
    "/query/stream",
    summary="Stream one assistant turn (Server-Sent Events)",
)
def process_query_stream(
    body: QueryRequest,
    http_request: Request,
    user_id: Annotated[str, Query(description="User ID (default: anonymous)")] = "anonymous",
    persona: Annotated[str, Query(description="Persona: dealer or internal")] = "dealer",
):
    """Server-Sent Events stream of the same pipeline as POST /query.

    Events are JSON lines in SSE ``data:`` frames:
    - ``{"type":"delta","text":"..."}`` — incremental answer text (raw model stream; may be temporarily invalid Markdown mid-stream).
    - ``{"type":"final","payload":{...}}`` — same shape as non-streaming ``QueryResponse`` (response, citations, message_id, metadata, timings). Clients should treat ``payload["response"]`` as the canonical assistant markdown once received (replace or reconcile streamed content with this string for correct GFM rendering).
    - ``{"type":"error","message":"..."}`` — unrecoverable failure in the worker thread.

    Retrieval/routing runs before the first delta; time-to-first-token is lower than waiting for the full JSON body on ``/query``.
    """

    if body.session_id:
        require_session_owner(http_request, body.session_id)

    def event_stream():
        q: queue.Queue = queue.Queue()
        future = get_request_executor().submit(
            _query_stream_worker_body,
            q,
            body,
            _effective_user_id(http_request, user_id),
            _effective_persona(http_request, persona),
        )
        yield from _pump_sse_queue(q, future, _KEEPALIVE_INTERVAL_S)

    headers = {
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=headers,
    )


@router.get(
    "/sessions",
    response_model=List[SessionResponse],
    summary="List recent chat sessions for a user",
)
async def get_sessions(
    http_request: Request,
    user_id: Annotated[str, Query(description="User id")],
    limit: Annotated[int, Query(description="Max sessions to return")] = 10,
):
    """Return up to `limit` sessions ordered for this user (Mongo-backed).

    `user_id` query is ignored for identity when a valid JWT supplies `sub`.
    """
    try:
        eff_user = _effective_user_id(http_request, user_id)
        logger.info(
            "GET /sessions",
            extra={"limit": limit, "user_id_len": len(eff_user or "")},
        )
        session_service = get_session_service()
        sessions = session_service.get_user_sessions(eff_user, limit=limit)
        logger.info(
            "GET /sessions done",
            extra={"session_count": len(sessions)},
        )
        return [SessionResponse(**session) for session in sessions]
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Failed to get sessions", e)


@router.post(
    "/sessions",
    response_model=SessionResponse,
    summary="Create a new empty chat session",
)
async def create_session(http_request: Request, request: CreateSessionRequest):
    """Create a session row for the authenticated user (JWT ``sub`` when Bearer token is valid).

    If ``user_id`` in the body differs from the JWT subject, returns **403** (not a silent override).
    ``persona`` in the body may be ``dealer`` or ``internal`` (need not match the JWT profile).
    """
    try:
        session_service = get_session_service()
        uid = resolve_claimed_user_id(http_request, request.user_id, strict_mismatch=True)
        persona = resolve_session_create_persona(http_request, request.persona)
        session = session_service.create_session(uid, persona)
        return SessionResponse(**session)
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Failed to create session", e)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=List[MessageResponse],
    summary="Fetch transcript for a session",
)
async def get_session_messages(
    http_request: Request,
    session_id: str,
    limit_pairs: Annotated[
        Optional[int],
        Query(
            ge=1,
            le=2000,
            description=(
                "Return at most the last N Q&A pairs (sliding window). Omit for full thread unless "
                "SESSION_API_MESSAGES_MAX_PAIRS is set."
            ),
        ),
    ] = None,
):
    """Return messages for `session_id`, optionally capped to the last `limit_pairs` Q&A pairs.

    **404** if the session does not exist. **403** if the session belongs to another user.
    Assistant messages include `message_id` for `POST /api/feedback/{message_id}`.
    """
    try:
        require_session_owner(http_request, session_id)
        session_service = get_session_service()
        messages = session_service.get_session_messages(session_id, limit_pairs=limit_pairs)
        if messages is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=_SESSION_NOT_FOUND_DETAIL,
            )
        return [MessageResponse(**msg) for msg in messages]
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Failed to get session messages", e)


@router.patch(
    "/sessions/{session_id}",
    summary="Rename a session (title)",
)
async def update_session(http_request: Request, session_id: str, request: UpdateSessionRequest):
    """Set the session title. **404** if `session_id` is unknown. **403** if not the owner."""
    try:
        require_session_owner(http_request, session_id)
        title = request.title or ""
        logger.info(
            "PATCH /sessions/rename",
            extra={
                "session_id_len": len(session_id),
                "title_len": len(title),
            },
        )
        session_service = get_session_service()
        success = session_service.rename_session(session_id, request.title)
        if success:
            logger.info(
                "PATCH /sessions rename ok",
                extra={"session_id_len": len(session_id)},
            )
            return {"message": "Session updated successfully"}
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_SESSION_NOT_FOUND_DETAIL,
        )
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Failed to update session", e)


@router.delete(
    "/sessions/{session_id}",
    summary="Archive (soft-delete) a session",
)
async def archive_session(http_request: Request, session_id: str):
    """Soft-archive session (``is_active=false``); transcript remains readable via GET messages.

    **404** if `session_id` is unknown. **403** if not the owner.
    """
    try:
        require_session_owner(http_request, session_id)
        session_service = get_session_service()
        success = session_service.archive_session(session_id)
        if success:
            return {"message": "Session archived successfully"}
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_SESSION_NOT_FOUND_DETAIL,
        )
    except HTTPException:
        raise
    except Exception as e:
        _raise_internal_error("Failed to archive session", e)
