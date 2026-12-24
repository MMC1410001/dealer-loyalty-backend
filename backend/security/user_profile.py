"""Load user profile fields from MongoDB (not from JWT) to avoid PII in tokens."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from backend.src.storage.session_store import get_session_store


def get_user_profile(user_id: str) -> dict[str, Any] | None:
    """Return username, persona, name, and active session_id for ``user_id``."""
    return get_session_store().get_user_profile(user_id)


def attach_user_profile_to_request(request: Request, user_id: str) -> None:
    """Populate ``request.state`` profile fields used by chat and ``/api/auth/me``."""
    profile = get_user_profile(user_id)
    if not profile:
        return
    request.state.api_persona = profile.get("persona")
    request.state.api_username = profile.get("username")
    request.state.api_name = profile.get("name")
    request.state.api_session_id = profile.get("session_id")
