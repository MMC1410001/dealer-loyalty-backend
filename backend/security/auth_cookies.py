"""HttpOnly cookie helpers for API JWT delivery (mitigates localStorage token theft/swaps)."""

from __future__ import annotations

from fastapi import Response

from backend.src.config.settings import settings


def auth_cookie_name() -> str:
    return (getattr(settings, "API_AUTH_COOKIE_NAME", "") or "acme_paints_access").strip()


def use_auth_cookie() -> bool:
    if not (getattr(settings, "API_JWT_SECRET", "") or "").strip():
        return False
    return bool(getattr(settings, "API_AUTH_USE_HTTPONLY_COOKIE", True))


def return_token_in_body() -> bool:
    if not use_auth_cookie():
        return True
    return bool(getattr(settings, "API_AUTH_RETURN_TOKEN_IN_BODY", False))


def set_access_token_cookie(response: Response, token: str) -> None:
    """Attach short-lived access JWT as HttpOnly cookie."""
    # Access tokens are intentionally short-lived (cap at 30 minutes); do not default to 24h cookies.
    ttl_min = int(getattr(settings, "API_JWT_EXPIRE_MINUTES", 30) or 30)
    ttl_min = max(1, min(ttl_min, 30))
    max_age = max(60, ttl_min * 60)
    secure = bool(getattr(settings, "API_AUTH_COOKIE_SECURE", True))
    response.set_cookie(
        key=auth_cookie_name(),
        value=token,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite="strict",
        path="/",
    )


def clear_access_token_cookie(response: Response) -> None:
    response.delete_cookie(
        key=auth_cookie_name(),
        path="/",
        httponly=True,
        secure=bool(getattr(settings, "API_AUTH_COOKIE_SECURE", True)),
        samesite="strict",
    )


def refresh_cookie_name() -> str:
    return (getattr(settings, "API_REFRESH_TOKEN_COOKIE_NAME", "") or "acme_paints_refresh").strip()


def set_refresh_token_cookie(response: Response, token: str) -> None:
    days = int(getattr(settings, "API_REFRESH_TOKEN_EXPIRE_DAYS", 14) or 14)
    days = max(1, min(days, 60))
    secure = bool(getattr(settings, "API_AUTH_COOKIE_SECURE", True))
    response.set_cookie(
        key=refresh_cookie_name(),
        value=token,
        max_age=days * 24 * 60 * 60,
        httponly=True,
        secure=secure,
        samesite="strict",
        path="/",
    )


def clear_refresh_token_cookie(response: Response) -> None:
    response.delete_cookie(
        key=refresh_cookie_name(),
        path="/",
        httponly=True,
        secure=bool(getattr(settings, "API_AUTH_COOKIE_SECURE", True)),
        samesite="strict",
    )
