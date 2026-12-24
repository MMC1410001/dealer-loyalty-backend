"""Resource-level access control for user-owned API objects (sessions, messages).

Enforces that the authenticated principal from JWT middleware matches the resource owner
before read/update/delete operations. Used by chat and feedback routers.
"""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from backend.src.config.settings import settings
from backend.src.storage.session_store import get_session_store


def authenticated_user_id(request: Request) -> str | None:
    """Return JWT ``sub`` when middleware attached it, else ``None``."""
    uid = getattr(request.state, "api_user_id", None)
    return str(uid) if uid else None


def _resource_ownership_enforced() -> bool:
    if not getattr(settings, "API_ENFORCE_RESOURCE_OWNERSHIP", True):
        return False
    return bool((getattr(settings, "API_JWT_SECRET", "") or "").strip()) or bool(
        getattr(settings, "API_REQUIRE_JWT", False)
    )


def resolve_claimed_user_id(
    request: Request,
    claimed_user_id: str,
    *,
    strict_mismatch: bool = False,
) -> str:
    """Resolve effective user id from JWT when present.

    ``strict_mismatch=True`` (POST /sessions body): different ``user_id`` → **403**.
    ``strict_mismatch=False`` (query params): JWT wins without **403** (legacy clients).
    """
    jwt_uid = authenticated_user_id(request)
    claimed = (claimed_user_id or "").strip()
    if jwt_uid:
        if strict_mismatch and claimed and claimed not in (jwt_uid, "anonymous"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="user_id does not match authenticated identity",
            )
        return jwt_uid
    return claimed or "anonymous"


_VALID_PERSONAS = frozenset({"dealer", "internal"})


def _normalize_persona(persona: str) -> str:
    return (persona or "").strip().lower()


def resolve_claimed_persona(
    request: Request,
    claimed_persona: str,
    *,
    strict_mismatch: bool = False,
) -> str:
    """Resolve persona from JWT when present; optional strict check for body fields."""
    jwt_persona = getattr(request.state, "api_persona", None)
    claimed = _normalize_persona(claimed_persona)
    if jwt_persona:
        jp = _normalize_persona(str(jwt_persona))
        if strict_mismatch and claimed and claimed != jp:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="persona does not match authenticated identity",
            )
        return jp
    return claimed if claimed in _VALID_PERSONAS else "dealer"


def resolve_session_create_persona(request: Request, claimed_persona: str) -> str:
    """Persona for ``POST /api/chat/sessions``: honor a valid body value (dealer|internal).

    Unlike query/chat routes, session creation may use a different persona than the
    user's default profile (e.g. internal user opening a dealer-scoped thread).
    ``user_id`` is still bound to the JWT via ``resolve_claimed_user_id(..., strict_mismatch=True)``.
    """
    claimed = _normalize_persona(claimed_persona)
    if claimed not in _VALID_PERSONAS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="persona must be 'dealer' or 'internal'",
        )
    return claimed


def require_authenticated_user(request: Request) -> str:
    """Require a valid Bearer/cookie JWT identity on the request."""
    uid = authenticated_user_id(request)
    if uid:
        return uid
    if not _resource_ownership_enforced():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for this resource",
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
    )


def require_session_owner(request: Request, session_id: str) -> None:
    """Ensure ``session_id`` exists and belongs to the authenticated user (**403** if not)."""
    if not _resource_ownership_enforced():
        return
    user_id = require_authenticated_user(request)
    store = get_session_store()
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    if session.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this session",
        )


def require_message_owner(request: Request, message_id: str) -> None:
    """Ensure assistant ``message_id`` belongs to the authenticated user."""
    if not _resource_ownership_enforced():
        return
    user_id = require_authenticated_user(request)
    store = get_session_store()
    owner = store.get_message_owner_user_id(message_id)
    if owner is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )
    if owner != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this message",
        )
