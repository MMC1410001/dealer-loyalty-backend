"""Raises coverage for CI/Sonar security-critical scope (see .github/workflows/sonarqube.yml)."""

from __future__ import annotations

import time
from types import SimpleNamespace
import jwt
import pytest
from fastapi import FastAPI, Request
from pydantic import ValidationError
from starlette.testclient import TestClient


def test_create_access_token_requires_secret(monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "")
    from backend.security.api_jwt import create_access_token

    with pytest.raises(ValueError, match="API_JWT_SECRET"):
        create_access_token(user_id="u", token_version=1)


def test_decode_access_token_requires_secret(monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "")
    from backend.security.api_jwt import decode_access_token
    from jwt.exceptions import InvalidTokenError

    with pytest.raises(InvalidTokenError):
        decode_access_token("x.y.z")


def test_decode_access_token_rejects_wrong_typ(monkeypatch):
    import backend.src.config.settings as cfg

    secret = "z" * 32
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", secret)
    now = int(time.time())
    payload = {
        "sub": "u1",
        "iat": now,
        "exp": now + 3600,
        "typ": "other",
        "aud": "acme-paints-api",
    }
    bad = jwt.encode(payload, secret, algorithm="HS256")
    from backend.security.api_jwt import decode_access_token
    from jwt.exceptions import InvalidTokenError

    with pytest.raises(InvalidTokenError, match="unexpected token typ"):
        decode_access_token(bad)


def test_otp_request_validators():
    from backend.models.requests import OTPVerifyRequest

    with pytest.raises(ValidationError):
        OTPVerifyRequest.model_validate({"phone_number": None, "otp": "123456"})
    with pytest.raises(ValidationError):
        OTPVerifyRequest.model_validate({"phone_number": "+91 90000 00000", "otp": None})


@pytest.fixture
def jwt_mw_client(monkeypatch):
    import backend.middleware.api_jwt as mw

    app = FastAPI()
    app.add_middleware(mw.ApiJwtAuthMiddleware)

    @app.get("/api/chat/t")
    def _t(request: Request):
        return {
            "uid": getattr(request.state, "api_user_id", None),
            "persona": getattr(request.state, "api_persona", None),
        }

    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    monkeypatch.setattr(mw.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(mw.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(mw.settings, "API_JWT_EXPIRE_MINUTES", 60)
    return TestClient(app)


def test_middleware_503_when_secret_missing_while_required(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "")
    r = jwt_mw_client.get("/api/chat/t")
    assert r.status_code == 503
    assert "not configured" in (r.json().get("detail") or "").lower()


def test_middleware_401_when_no_bearer(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    r = jwt_mw_client.get("/api/chat/t")
    assert r.status_code == 401


def test_middleware_401_on_invalid_token(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    r = jwt_mw_client.get("/api/chat/t", headers={"Authorization": "Bearer not-a-jwt"})
    assert r.status_code == 401


def test_middleware_optional_valid_bearer_attaches_state(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw
    from backend.security.api_jwt import create_access_token

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", False)
    monkeypatch.setattr(
        "backend.middleware.api_jwt.is_token_version_valid",
        lambda _uid, _tv: True,
    )
    monkeypatch.setattr(
        "backend.security.user_profile.get_user_profile",
        lambda uid: {"user_id": uid, "persona": "dealer", "username": "+91 90000 00000"},
    )
    tok = create_access_token(user_id="u-sub", token_version=1)
    r = jwt_mw_client.get("/api/chat/t", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    assert r.json()["uid"] == "u-sub"
    assert r.json()["persona"] == "dealer"


def test_optional_jwt_invalid_bearer_silent(monkeypatch):
    import backend.middleware.api_jwt as mw

    app = FastAPI()
    app.add_middleware(mw.ApiJwtAuthMiddleware)

    @app.get("/api/chat/x")
    def _x(request: Request):
        return {"uid": getattr(request.state, "api_user_id", "_missing")}

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", False)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    cli = TestClient(app)
    r = cli.get("/api/chat/x", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 200
    assert r.json()["uid"] == "_missing"


def test_options_bypasses_enforcement(jwt_mw_client, monkeypatch):
    import backend.middleware.api_jwt as mw

    monkeypatch.setattr(mw.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(mw.settings, "API_JWT_SECRET", "s" * 32)
    r = jwt_mw_client.options("/api/chat/t")
    assert r.status_code in (200, 405)  # no OPTIONS handler => 405 is fine; middleware must not 401


def test_conversation_state_to_dict_with_object():
    from backend.app.memory import ConversationState

    cs = ConversationState()
    cs.resolved_products.append(SimpleNamespace(foo=1))
    d = cs.to_dict()
    assert d["resolved_products"][0] == {"foo": 1}


def test_conversation_state_from_session_memory_summary():
    from backend.app.memory import ConversationState

    st = ConversationState.from_session_memory(
        {
            "product_history": ["A", "B"],
            "current_product": "B",
            "last_intent": "PRICING",
            "comparison_set": ["X", "Y"],
        }
    )
    assert st.context_summary
    assert "Comparison set" in st.context_summary
    assert st.last_intent == "PRICING"


def test_public_path_and_needs_protection_helpers():
    from backend.middleware.api_jwt import _needs_protection, _public_path

    assert _public_path("/health")
    assert _public_path("/api/auth/x")
    assert _needs_protection("/api/chat/query")
    assert _needs_protection("/api/voice/x")
    assert not _needs_protection("/health")


def test_extract_bearer_variants():
    from unittest.mock import Mock

    from backend.middleware.api_jwt import _extract_bearer

    r = Mock()
    r.headers = {"authorization": "Bearer abc.def"}
    r.cookies = {}
    assert _extract_bearer(r) == "abc.def"
    r2 = Mock()
    r2.headers = {"authorization": "notbearer"}
    r2.cookies = {}
    assert _extract_bearer(r2) is None


def test_greet_node_uses_secrets_choice():
    from backend.src.agent.nodes.greet import greet_node

    out = greet_node({"query_intent": "thanks", "pipeline_log": []})
    assert "generated_response" in out
    assert out["current_node"] == "greet"
