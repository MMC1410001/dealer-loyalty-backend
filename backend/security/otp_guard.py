"""Strict OTP verify rate limits and lockout (per phone + per IP)."""

from __future__ import annotations

from fastapi import HTTPException, status

from backend.middleware.rate_limit import client_ip_from_request
from backend.src.config.settings import settings
from backend.src.storage.session_store import get_session_store
from starlette.requests import Request


def assert_otp_verify_allowed(request: Request, phone_number: str) -> None:
    """Enforce per-phone verify cap, lockout, and per-IP verify cap."""
    store = get_session_store()
    phone = store.normalize_phone_number(phone_number)
    if not phone:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid phone number",
        )

    locked, lock_msg = store.is_otp_verify_locked(phone)
    if locked:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=lock_msg)

    allowed, rate_msg = store.check_otp_verify_rate_limit(phone)
    if not allowed:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=rate_msg)

    ip = client_ip_from_request(request)
    ip_allowed, ip_msg = store.check_otp_verify_ip_rate_limit(ip)
    if not ip_allowed:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=ip_msg)

    store.record_otp_verify_attempt(phone, ip)


def record_otp_verify_failure(phone_number: str) -> None:
    store = get_session_store()
    phone = store.normalize_phone_number(phone_number)
    if phone:
        store.record_otp_verify_failure(phone)


def record_otp_verify_success(phone_number: str) -> None:
    store = get_session_store()
    phone = store.normalize_phone_number(phone_number)
    if phone:
        store.clear_otp_verify_guard(phone)
