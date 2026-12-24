"""API access tokens for authenticated API calls after OTP login.

**Claims** (payload): ``sub`` (user id), ``tv`` (device slot id; see ``api_token_slots`` in Mongo), ``aud``, ``iat``, ``exp``, ``typ``.
PII (phone, name, persona) is **not** embedded — load via ``GET /api/auth/me`` or Mongo profile lookup.

**Env**:
- ``API_JWT_ALGORITHM``: RS256 (default), ES256, or HS256 (dev-only when API_JWT_ALLOW_HS256=true)
- ``API_JWT_PRIVATE_KEY_PEM`` / ``API_JWT_PUBLIC_KEY_PEM`` for RS256/ES256
- ``API_JWT_SECRET`` for HS256
- ``API_JWT_EXPIRE_MINUTES`` (default 30; access tokens are capped at 30 minutes)
- ``API_JWT_AUDIENCE``
"""

from __future__ import annotations

import logging
import time
from typing import Any

import jwt
from jwt.exceptions import InvalidTokenError

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

JWT_TYP = "acme_paints_api"
_MAX_ACCESS_TTL_MINUTES = 30


def _jwt_algorithm() -> str:
    return (getattr(settings, "API_JWT_ALGORITHM", "") or "RS256").strip().upper()


def _jwt_signing_key() -> str:
    alg = _jwt_algorithm()
    if alg in ("RS256", "ES256"):
        key = (getattr(settings, "API_JWT_PRIVATE_KEY_PEM", "") or "").strip()
        if not key:
            raise ValueError(f"API_JWT_PRIVATE_KEY_PEM is not configured for {alg}")
        return key
    if alg == "HS256":
        if not bool(getattr(settings, "API_JWT_ALLOW_HS256", False)):
            raise ValueError("HS256 is disabled (set API_JWT_ALLOW_HS256=true only for local/dev)")
        secret = (getattr(settings, "API_JWT_SECRET", "") or "").strip()
        if not secret:
            raise ValueError("API_JWT_SECRET is not configured")
        if len(secret) < 32:
            logger.warning("API_JWT_SECRET is shorter than 32 bytes; use a stronger secret in production")
        return secret
    raise ValueError(f"Unsupported API_JWT_ALGORITHM: {alg}")


def _jwt_verification_key() -> str:
    alg = _jwt_algorithm()
    if alg in ("RS256", "ES256"):
        key = (getattr(settings, "API_JWT_PUBLIC_KEY_PEM", "") or "").strip()
        if not key:
            raise InvalidTokenError(f"API_JWT_PUBLIC_KEY_PEM is not configured for {alg}")
        return key
    # HS256 verifies with same secret
    secret = (getattr(settings, "API_JWT_SECRET", "") or "").strip()
    if not secret:
        raise InvalidTokenError("API_JWT_SECRET is not configured")
    return secret


def api_jwt_audience() -> str:
    return (getattr(settings, "API_JWT_AUDIENCE", "") or "acme-paints-api").strip()


def create_access_token(
    *,
    user_id: str,
    token_version: int = 1,
) -> str:
    """Encode a short-lived API access JWT (RS256/ES256 recommended)."""
    now = int(time.time())
    ttl_min = int(getattr(settings, "API_JWT_EXPIRE_MINUTES", _MAX_ACCESS_TTL_MINUTES) or _MAX_ACCESS_TTL_MINUTES)
    ttl_min = max(1, min(ttl_min, _MAX_ACCESS_TTL_MINUTES))
    exp = now + max(1, ttl_min) * 60
    payload: dict[str, Any] = {
        "sub": user_id,
        "iat": now,
        "exp": exp,
        "typ": JWT_TYP,
        "tv": int(token_version),
        "aud": api_jwt_audience(),
    }
    alg = _jwt_algorithm()
    return jwt.encode(payload, _jwt_signing_key(), algorithm=alg)


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate token and return claims. Raises ``InvalidTokenError`` on failure."""
    alg = _jwt_algorithm()
    payload = jwt.decode(
        token,
        _jwt_verification_key(),
        algorithms=[alg],
        audience=api_jwt_audience(),
        options={"require": ["exp", "sub", "iat", "aud"]},
    )
    if payload.get("typ") != JWT_TYP:
        raise InvalidTokenError("unexpected token typ")
    return payload
