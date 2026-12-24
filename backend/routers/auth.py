"""Authentication routes: OTP over SMS (MTalkz) with MongoDB whitelist.

**QA focus**
- **403** with a string `detail`: not whitelisted, inactive user, or OTP requested too soon (60s cooldown).
- **422**: invalid phone shape (must coerce to 10 digits; see `OTPRequest`).
- **200** from `verify-otp`: minimal body `{ok: true}` + HttpOnly cookie by default; profile via `GET /api/auth/me`.

**Ops / env**: `AUTH_OTP_DEV_MODE`, `AUTH_ALLOW_TEST_OTP_BYPASS` (never in production), `MTALKZ_*`, Mongo whitelist.
"""

import logging

from fastapi import APIRouter, HTTPException, Request, Response, status

from backend.models.requests import OTPRequest, OTPVerifyRequest
from backend.models.responses import AuthMeResponse, LoginResponse, OTPRequestResponse
from backend.security.api_jwt import create_access_token
from backend.security.auth_cookies import (
    clear_access_token_cookie,
    clear_refresh_token_cookie,
    return_token_in_body,
    set_access_token_cookie,
    set_refresh_token_cookie,
    use_auth_cookie,
)
from backend.security.otp_guard import (
    assert_otp_verify_allowed,
    record_otp_verify_failure,
    record_otp_verify_success,
)
from backend.security.token_revocation import (
    mint_user_access_token_version,
    revoke_user_token_version,
)
from backend.security.user_profile import attach_user_profile_to_request, get_user_profile
from backend.services.auth_service import get_auth_service
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


def _mint_access_token_for_user(user_id: str) -> str | None:
    # Legacy helper (kept for internal uses): mint a new device slot + access token.
    tv = mint_user_access_token_version(user_id)
    return create_access_token(user_id=user_id, token_version=tv)


def _apply_auth_token(response: Response, access_token: str | None) -> None:
    if not access_token:
        return
    if use_auth_cookie():
        set_access_token_cookie(response, access_token)


def _build_login_response(result: dict, access_token: str | None) -> LoginResponse:
    body_token = access_token if return_token_in_body() else None
    if getattr(settings, "API_AUTH_MINIMAL_LOGIN_RESPONSE", True):
        return LoginResponse(ok=True, access_token=body_token)
    return LoginResponse(
        ok=True,
        user_id=result["user_id"],
        username=result["username"],
        persona=result["persona"],
        name=result.get("name"),
        session_id=result.get("session_id"),
        access_token=body_token,
    )


@router.post(
    "/request-otp",
    response_model=OTPRequestResponse,
    summary="Send OTP to a whitelisted phone",
    response_description="Success message when an OTP is generated and send is accepted.",
)
async def request_otp(request: OTPRequest):
    """Request OTP for a phone number.

    The phone number's persona is determined from the MongoDB whitelisted_users collection.
    Returns a one-time ``login_challenge`` that must be sent back on ``verify-otp``.
    """
    auth_service = get_auth_service()

    success, message, login_challenge = auth_service.request_otp(request.phone_number)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=message,
        )

    return OTPRequestResponse(
        message="OTP sent successfully",
        login_challenge=login_challenge,
    )


@router.post(
    "/verify-otp",
    response_model=LoginResponse,
    summary="Verify OTP and return session profile",
    response_description="Minimal login body; JWT in HttpOnly cookie (and optionally body).",
)
async def verify_otp(http_request: Request, request: OTPVerifyRequest, response: Response):
    """Verify OTP and log in.

    By default returns only ``{ok: true}`` and sets an HttpOnly auth cookie.
    Call ``GET /api/auth/me`` with credentials to load user profile and session id.
    """
    assert_otp_verify_allowed(http_request, request.phone_number)
    auth_service = get_auth_service()

    result = auth_service.verify_otp(
        request.phone_number,
        request.otp,
        login_challenge=request.login_challenge,
    )
    if not result:
        record_otp_verify_failure(request.phone_number)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired OTP",
        )
    record_otp_verify_success(request.phone_number)

    access_token = None
    refresh_token = None
    try:
        # Allocate a device slot tv and mint both access + refresh tokens.
        tv = mint_user_access_token_version(result["user_id"])
        access_token = create_access_token(user_id=result["user_id"], token_version=tv)
        refresh_token = get_auth_service().session_store.mint_refresh_token(result["user_id"], token_version=tv)
        _apply_auth_token(response, access_token)
        if use_auth_cookie() and refresh_token:
            set_refresh_token_cookie(response, refresh_token)
    except Exception:
        logger.exception("Failed to mint API JWT after OTP verify")

    return _build_login_response(result, access_token)


@router.post(
    "/refresh",
    response_model=LoginResponse,
    summary="Rotate refresh token and mint a new access token",
)
async def refresh(http_request: Request, response: Response):
    """Issue a new short-lived access token using an HttpOnly refresh token cookie."""
    refresh_cookie = (http_request.cookies.get(getattr(settings, "API_REFRESH_TOKEN_COOKIE_NAME", "acme_paints_refresh")) or "").strip()
    if not refresh_cookie:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token")
    store = get_auth_service().session_store
    doc = store.consume_refresh_token_any(refresh_cookie)
    if not doc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")
    user_id = str(doc.get("user_id") or "").strip()
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")
    tv = int(doc.get("token_version") or 1)
    access_token = create_access_token(user_id=user_id, token_version=tv)
    new_refresh = store.mint_refresh_token(user_id, token_version=tv)
    if use_auth_cookie():
        set_access_token_cookie(response, access_token)
        set_refresh_token_cookie(response, new_refresh)
    body_token = access_token if return_token_in_body() else None
    return LoginResponse(ok=True, access_token=body_token)


@router.get(
    "/me",
    response_model=AuthMeResponse,
    summary="Return the authenticated user profile",
)
async def auth_me(http_request: Request):
    """Validate the current JWT (Bearer or HttpOnly cookie) and return profile from MongoDB.

    Frontends should call this after OTP verify instead of storing profile data in localStorage.
    """
    user_id = getattr(http_request.state, "api_user_id", None)
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    profile = get_user_profile(str(user_id))
    if profile:
        return AuthMeResponse(**profile)
    attach_user_profile_to_request(http_request, str(user_id))
    return AuthMeResponse(
        user_id=str(user_id),
        username=getattr(http_request.state, "api_username", None),
        persona=getattr(http_request.state, "api_persona", None),
        name=getattr(http_request.state, "api_name", None),
        session_id=getattr(http_request.state, "api_session_id", None),
    )


@router.post(
    "/logout",
    summary="Logout and invalidate API tokens for this user",
)
async def logout(http_request: Request, response: Response):
    """Invalidate this device's JWT and clear the auth cookie (other devices stay signed in)."""
    user_id = getattr(http_request.state, "api_user_id", None)
    token_version = getattr(http_request.state, "api_token_version", None)
    if user_id and token_version is not None:
        revoke_user_token_version(str(user_id), int(token_version))
    # Also revoke the refresh token cookie if present.
    try:
        rt = (http_request.cookies.get(getattr(settings, "API_REFRESH_TOKEN_COOKIE_NAME", "acme_paints_refresh")) or "").strip()
        if user_id and rt:
            get_auth_service().session_store.revoke_refresh_token(str(user_id), rt)
    except Exception:
        logger.exception("Failed to revoke refresh token on logout")
    clear_access_token_cookie(response)
    clear_refresh_token_cookie(response)
    return {"message": "Logged out successfully"}
