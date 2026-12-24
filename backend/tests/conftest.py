"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _jwt_hs256_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default tests to HS256 so local .env RS256 PEM keys do not break the suite."""
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_PRIVATE_KEY_PEM", "")
    monkeypatch.setattr(cfg.settings, "API_JWT_PUBLIC_KEY_PEM", "")
    if not (getattr(cfg.settings, "API_JWT_SECRET", "") or "").strip():
        monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "t" * 32)


def _install_e2e_mongo_mocks(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Prevent CI E2E/VAPT tests from opening a real MongoDB connection.

    ``get_session_store`` is imported into several modules; patch each binding site.
    """
    store = MagicMock()
    store.get_api_token_version.return_value = 1
    store.get_user_profile.return_value = None
    store.is_otp_verify_locked.return_value = (False, "")
    store.check_otp_verify_rate_limit.return_value = (True, "")
    store.check_otp_verify_ip_rate_limit.return_value = (True, "")
    store.normalize_phone_number.side_effect = lambda p: (
        "".join(c for c in (p or "") if c.isdigit())[-10:] or None
    )

    def _store_factory() -> MagicMock:
        return store

    for target in (
        "backend.src.storage.session_store.get_session_store",
        "backend.security.resource_auth.get_session_store",
        "backend.security.token_revocation.get_session_store",
        "backend.security.user_profile.get_session_store",
        "backend.security.otp_guard.get_session_store",
        "backend.services.auth_service.get_session_store",
    ):
        monkeypatch.setattr(target, _store_factory)

    monkeypatch.setattr("backend.src.storage.session_store._store_instance", store)
    monkeypatch.setattr("backend.services.session_service._session_service_instance", None)

    monkeypatch.setattr(
        "backend.security.token_revocation.get_user_token_version",
        lambda _user_id: 1,
    )
    monkeypatch.setattr(
        "backend.security.token_revocation.is_token_version_valid",
        lambda _user_id, _token_version: True,
    )
    monkeypatch.setattr(
        "backend.middleware.api_jwt.is_token_version_valid",
        lambda _user_id, _token_version: True,
    )
    monkeypatch.setattr(
        "backend.security.otp_guard.assert_otp_verify_allowed",
        lambda _request, _phone: None,
    )
    monkeypatch.setattr(
        "backend.security.otp_guard.record_otp_verify_failure",
        lambda _phone: None,
    )
    monkeypatch.setattr(
        "backend.security.otp_guard.record_otp_verify_success",
        lambda _phone: None,
    )
    monkeypatch.setattr(
        "backend.routers.auth.mint_user_access_token_version",
        lambda _user_id: 1,
    )
    monkeypatch.setattr(
        "backend.security.user_profile.attach_user_profile_to_request",
        lambda _request, _user_id: None,
    )
    return store


@pytest.fixture
def e2e_client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """Full FastAPI app with heavy lifespan warm-up skipped; stable for router-level E2E."""
    import backend.app.main as main_mod
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "ENABLE_RATE_LIMIT", False)
    # Local .env often sets JWT enforcement; E2E defaults must stay open unless a test overrides.
    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", False)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "")
    monkeypatch.setattr(cfg.settings, "API_ENFORCE_RESOURCE_OWNERSHIP", False)
    monkeypatch.setattr(cfg.settings, "AUTH_REQUIRE_LOGIN_CHALLENGE", False)

    monkeypatch.setattr(main_mod, "_warmup_router_composer_pipeline", lambda: None)
    monkeypatch.setattr(main_mod, "_warmup_legacy_classifier", lambda: None)

    _install_e2e_mongo_mocks(monkeypatch)

    from backend.app.main import app

    with TestClient(app) as client:
        yield client


def sample_query_result() -> dict:
    """Minimal ``process_query`` return shape aligned with ``QueryResponse``."""
    return {
        "response": "E2E smoke answer.",
        "confidence": 1.0,
        "citations": ["ref-1"],
        "message_id": "msg-e2e-abc",
        "metadata": {"e2e": True},
        "retrieval_time_ms": 1,
        "llm_time_ms": 2,
        "total_time_ms": 3,
        "qdrant_vector_query_time_ms": 0,
        "sqlite_index_query_time_ms": 0,
        "stream_time_to_first_chunk_ms": None,
    }


@pytest.fixture
def mock_agent_service(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Routers import ``get_agent_service`` by name — patch on ``backend.routers.chat``."""
    import backend.routers.chat as chat_mod

    agent = MagicMock()
    agent.process_query.return_value = sample_query_result()
    monkeypatch.setattr(chat_mod, "get_agent_service", lambda: agent)
    return agent


@pytest.fixture
def mock_session_services(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Patch ``get_session_service`` on chat and feedback routers (separate bound imports)."""
    import backend.routers.chat as chat_mod
    import backend.routers.feedback as feedback_mod

    svc = MagicMock()
    monkeypatch.setattr(chat_mod, "get_session_service", lambda: svc)
    monkeypatch.setattr(feedback_mod, "get_session_service", lambda: svc)
    return svc


@pytest.fixture
def mock_auth_service(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    import backend.routers.auth as auth_mod

    svc = MagicMock()
    monkeypatch.setattr(auth_mod, "get_auth_service", lambda: svc)
    return svc
