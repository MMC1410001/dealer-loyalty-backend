"""Server-side JWT invalidation via per-user token version slots (MongoDB)."""

from __future__ import annotations

from backend.src.config.settings import settings
from backend.src.storage.session_store import get_session_store


def _max_concurrent_auth_sessions() -> int:
    return max(1, int(getattr(settings, "MAX_CONCURRENT_AUTH_SESSIONS", 3) or 3))


def get_user_token_version(user_id: str) -> int:
    """Latest minted token version (used when re-issuing without a new login)."""
    return get_session_store().get_api_token_version(user_id)


def mint_user_access_token_version(user_id: str) -> int:
    """Register a new device login slot and return its JWT ``tv`` value."""
    return get_session_store().register_api_token_slot(
        user_id,
        _max_concurrent_auth_sessions(),
    )


def bump_user_token_version(user_id: str) -> int:
    """Invalidate all outstanding JWTs for ``user_id``."""
    return get_session_store().revoke_all_api_token_slots(user_id)


def bump_token_version_for_phone(phone_number: str) -> int | None:
    """Legacy helper — prefer not calling on OTP request (allows multi-device)."""
    return get_session_store().bump_api_token_version_for_username(phone_number)


def revoke_user_token_version(user_id: str, token_version: int) -> None:
    """Invalidate only the JWT for this device (logout on one client)."""
    get_session_store().revoke_api_token_slot(user_id, token_version)


def is_token_version_valid(user_id: str, token_version: int | None) -> bool:
    if token_version is None:
        return False
    return get_session_store().is_api_token_slot_valid(user_id, int(token_version))
