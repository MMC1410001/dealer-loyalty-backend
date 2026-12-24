"""OTP verify rate limiting and lockout (VAPT 5.8)."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from backend.security.otp_guard import assert_otp_verify_allowed, record_otp_verify_failure


@pytest.fixture
def mock_store(monkeypatch):
    store = MagicMock()
    store.normalize_phone_number.side_effect = lambda p: "".join(filter(str.isdigit, p))[-10:]
    store.is_otp_verify_locked.return_value = (False, "")
    store.check_otp_verify_rate_limit.return_value = (True, "")
    store.check_otp_verify_ip_rate_limit.return_value = (True, "")
    monkeypatch.setattr("backend.security.otp_guard.get_session_store", lambda: store)
    return store


def test_verify_allowed_records_attempt(mock_store):
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/auth/verify-otp",
        "headers": [],
        "client": ("203.0.113.1", 12345),
    }
    req = Request(scope)
    assert_otp_verify_allowed(req, "+91 90000 00000")
    mock_store.record_otp_verify_attempt.assert_called_once()


def test_verify_blocked_when_locked(mock_store):
    from starlette.requests import Request

    mock_store.is_otp_verify_locked.return_value = (True, "locked out")
    scope = {"type": "http", "method": "POST", "path": "/", "headers": [], "client": ("203.0.113.10", 0)}
    req = Request(scope)
    with pytest.raises(Exception) as exc:
        assert_otp_verify_allowed(req, "+91 90000 00000")
    assert exc.value.status_code == 403


def test_verify_rate_limited_per_phone(mock_store):
    from starlette.requests import Request

    mock_store.check_otp_verify_rate_limit.return_value = (False, "too many")
    scope = {"type": "http", "method": "POST", "path": "/", "headers": [], "client": ("203.0.113.10", 0)}
    req = Request(scope)
    with pytest.raises(Exception) as exc:
        assert_otp_verify_allowed(req, "+91 90000 00000")
    assert exc.value.status_code == 429


def test_record_failure_increments(mock_store):
    record_otp_verify_failure("+91 90000 00000")
    mock_store.record_otp_verify_failure.assert_called_once_with("+91 90000 00000")


def test_path_rate_limit_verify_otp(monkeypatch):
    import backend.middleware.rate_limit as rl

    monkeypatch.setattr(rl.settings, "ENABLE_RATE_LIMIT", True)
    monkeypatch.setattr(rl.settings, "OTP_VERIFY_IP_RATE_LIMIT", 2)
    monkeypatch.setattr(rl.settings, "OTP_VERIFY_IP_RATE_WINDOW_SECONDS", 300)

    app = FastAPI()
    app.add_middleware(rl.RateLimitMiddleware)

    @app.post("/api/auth/verify-otp")
    def _v():
        return {"ok": True}

    client = TestClient(app)
    headers = {"X-Forwarded-For": "203.0.113.10"}
    assert client.post("/api/auth/verify-otp", headers=headers).status_code == 200
    assert client.post("/api/auth/verify-otp", headers=headers).status_code == 200
    r3 = client.post("/api/auth/verify-otp", headers=headers)
    assert r3.status_code == 429
