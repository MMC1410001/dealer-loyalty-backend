"""VAPT remediation: horizontal access control, token versioning, login challenge."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Request
from starlette.testclient import TestClient

from backend.security.api_jwt import create_access_token
from backend.src.storage.models import Session


@pytest.fixture
def jwt_mw_client(monkeypatch):
    import backend.middleware.api_jwt as mw

    app = FastAPI()
    app.add_middleware(mw.ApiJwtAuthMiddleware)

    @app.get("/api/chat/t")
    def _t(request: Request):
        return {"uid": getattr(request.state, "api_user_id", None)}

    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    monkeypatch.setattr(mw.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(mw.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(mw.settings, "API_JWT_EXPIRE_MINUTES", 60)
    return TestClient(app)


@pytest.fixture
def secured_client(e2e_client, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "v" * 32)
    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(cfg.settings, "API_ENFORCE_RESOURCE_OWNERSHIP", True)
    monkeypatch.setattr(
        "backend.middleware.api_jwt.is_token_version_valid",
        lambda uid, tv: True,
    )
    monkeypatch.setattr(
        "backend.security.token_revocation.is_token_version_valid",
        lambda uid, tv: True,
    )
    return e2e_client


def test_delete_session_forbidden_for_other_user(
    secured_client, mock_session_services, monkeypatch
):
    store = MagicMock()
    store.get_session.return_value = Session(
        id="sess-victim",
        user_id="user-victim",
        persona="dealer",
        started_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr("backend.security.resource_auth.get_session_store", lambda: store)

    attacker = create_access_token(user_id="user-attacker", token_version=1)
    r = secured_client.delete(
        "/api/chat/sessions/sess-victim",
        headers={"Authorization": f"Bearer {attacker}"},
    )
    assert r.status_code == 403
    assert "access" in (r.json().get("detail") or "").lower()
    mock_session_services.archive_session.assert_not_called()


def test_delete_session_allowed_for_owner(secured_client, mock_session_services, monkeypatch):
    store = MagicMock()
    store.get_session.return_value = Session(
        id="sess-mine",
        user_id="user-owner",
        persona="dealer",
        started_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr("backend.security.resource_auth.get_session_store", lambda: store)
    mock_session_services.archive_session.return_value = True

    owner = create_access_token(user_id="user-owner", token_version=1)
    r = secured_client.delete(
        "/api/chat/sessions/sess-mine",
        headers={"Authorization": f"Bearer {owner}"},
    )
    assert r.status_code == 200
    mock_session_services.archive_session.assert_called_once_with("sess-mine")


def test_create_session_rejects_user_id_mismatch_with_jwt(secured_client, mock_session_services):
    attacker = create_access_token(user_id="jwt-real-user", token_version=1)
    r = secured_client.post(
        "/api/chat/sessions",
        json={"user_id": "func018-user-other", "persona": "dealer"},
        headers={"Authorization": f"Bearer {attacker}"},
    )
    assert r.status_code == 403
    mock_session_services.create_session.assert_not_called()


def test_create_session_allows_persona_different_from_jwt_profile(
    secured_client, mock_session_services, monkeypatch
):
    """BUG-5: body persona may differ from JWT profile (dealer vs internal) on session create."""
    monkeypatch.setattr(
        "backend.security.user_profile.get_user_profile",
        lambda _uid: {
            "user_id": "jwt-real-user",
            "persona": "dealer",
            "username": "+91 90000 00000",
            "name": "Test",
        },
    )
    now = datetime.now(timezone.utc)
    mock_session_services.create_session.return_value = {
        "id": "sess-new",
        "user_id": "jwt-real-user",
        "persona": "internal",
        "title": None,
        "started_at": now,
        "updated_at": now,
        "is_active": True,
        "message_count": 0,
    }
    token = create_access_token(user_id="jwt-real-user", token_version=1)
    r = secured_client.post(
        "/api/chat/sessions",
        json={"user_id": "jwt-real-user", "persona": "internal"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200
    mock_session_services.create_session.assert_called_once_with("jwt-real-user", "internal")


def test_create_session_rejects_invalid_persona(secured_client, mock_session_services):
    token = create_access_token(user_id="jwt-real-user", token_version=1)
    r = secured_client.post(
        "/api/chat/sessions",
        json={"user_id": "jwt-real-user", "persona": "admin"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 422
    mock_session_services.create_session.assert_not_called()


def test_empty_query_rejected(secured_client, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", False)
    r = secured_client.post(
        "/api/chat/query?user_id=anonymous&persona=dealer",
        json={"query": ""},
    )
    assert r.status_code == 422


def test_revoked_token_version_rejected(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    monkeypatch.setattr(
        "backend.middleware.api_jwt.is_token_version_valid",
        lambda _uid, _tv: False,
    )
    monkeypatch.setattr(
        "backend.security.token_revocation.is_token_version_valid",
        lambda _uid, _tv: False,
    )
    tok = create_access_token(user_id="u1", token_version=99)
    r = jwt_mw_client.get("/api/chat/t", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 401
    assert "revoked" in (r.json().get("detail") or "").lower()
