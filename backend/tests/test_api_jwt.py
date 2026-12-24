"""API JWT middleware: optional enforcement and token minting."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app_client() -> TestClient:
    from backend.app.main import app

    return TestClient(app)


def test_protected_chat_returns_401_without_bearer_when_required(app_client, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "k" * 32)
    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    r = app_client.post("/api/chat/query", json={"query": "hello"})
    assert r.status_code == 401
    assert "token" in (r.json().get("detail") or "").lower() or "bearer" in (r.json().get("detail") or "").lower()


def test_health_unauthenticated_when_jwt_required(app_client, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "k" * 32)
    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    r = app_client.get("/health")
    assert r.status_code == 200


def test_create_and_decode_roundtrip(monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "z" * 32)
    monkeypatch.setattr(cfg.settings, "API_JWT_EXPIRE_MINUTES", 60)
    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    from backend.security.api_jwt import JWT_TYP, create_access_token, decode_access_token

    tok = create_access_token(user_id="u-1", token_version=3)
    claims = decode_access_token(tok)
    assert claims["sub"] == "u-1"
    assert claims["typ"] == JWT_TYP
    assert claims["tv"] == 3
    assert claims.get("aud")
    assert "persona" not in claims
    assert "username" not in claims
