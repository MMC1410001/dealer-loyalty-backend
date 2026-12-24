"""End-to-end HTTP tests against the real FastAPI app (routers + middleware).

External dependencies (Mongo, LLM, STT) stay mocked — this suite proves URL wiring, auth, JWT gate,
serialization, and error paths behave as documented in OpenAPI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from unittest.mock import MagicMock

import pytest

from backend.security.api_jwt import create_access_token
from backend.tests.conftest import sample_query_result


@pytest.mark.parametrize("path", ["/", "/health", "/info"])
def test_meta_endpoints_ok(e2e_client, path: str):
    r = e2e_client.get(path)
    assert r.status_code == 200
    body = r.json()
    assert "status" in body or "pipeline" in body or "message" in body


def test_openapi_exposes_major_routes(e2e_client):
    r = e2e_client.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    paths = spec.get("paths", {})
    assert "/api/auth/request-otp" in paths
    assert "/api/chat/query" in paths
    assert "/api/feedback/{message_id}" in paths
    assert "/api/voice/transcribe" in paths


def test_request_otp_success(e2e_client, mock_auth_service):
    mock_auth_service.request_otp.return_value = (True, "ok", "challenge-abc")
    r = e2e_client.post("/api/auth/request-otp", json={"phone_number": "+91 90000 00000"})
    assert r.status_code == 200
    assert "OTP" in r.json().get("message", "") or r.json().get("message") == "OTP sent successfully"
    assert r.json().get("login_challenge") == "challenge-abc"
    mock_auth_service.request_otp.assert_called_once_with("+91 90000 00000")


def test_request_otp_forbidden_when_not_whitelisted(e2e_client, mock_auth_service):
    mock_auth_service.request_otp.return_value = (False, "Not allowed", None)
    r = e2e_client.post("/api/auth/request-otp", json={"phone_number": "+91 90000 00000"})
    assert r.status_code == 403
    assert r.json().get("detail") == "Not allowed"


def test_verify_otp_unauthorized_when_invalid(e2e_client, mock_auth_service):
    mock_auth_service.verify_otp.return_value = None
    r = e2e_client.post(
        "/api/auth/verify-otp",
        json={"phone_number": "+91 90000 00000", "otp": "123456"},
    )
    assert r.status_code == 401


def test_verify_otp_returns_token_when_jwt_configured(e2e_client, mock_auth_service, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "x" * 32)
    monkeypatch.setattr(cfg.settings, "API_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(cfg.settings, "API_JWT_ALLOW_HS256", True)
    monkeypatch.setattr(cfg.settings, "API_AUTH_RETURN_TOKEN_IN_BODY", True)
    monkeypatch.setattr(cfg.settings, "AUTH_REQUIRE_LOGIN_CHALLENGE", False)
    mock_auth_service.verify_otp.return_value = {
        "user_id": "u-e2e",
        "username": "+91 90000 00000",
        "persona": "dealer",
        "name": "E2E User",
        "session_id": "sess-e2e",
    }
    r = e2e_client.post(
        "/api/auth/verify-otp",
        json={"phone_number": "+91 90000 00000", "otp": "123456"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert body.get("access_token")


def test_logout_ok(e2e_client):
    r = e2e_client.post("/api/auth/logout")
    assert r.status_code == 200


def test_chat_query_json_happy_path(e2e_client, mock_agent_service):
    r = e2e_client.post("/api/chat/query", json={"query": "price for calista"})
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == sample_query_result()["response"]
    assert body["message_id"] == "msg-e2e-abc"
    mock_agent_service.process_query.assert_called_once()
    kw = mock_agent_service.process_query.call_args.kwargs
    assert kw["query"] == "price for calista"
    assert kw["user_id"] == "anonymous"


def test_chat_query_stream_contains_final_payload(e2e_client, mock_agent_service):
    def _side_effect(*args, **kwargs):
        cb = kwargs.get("on_llm_delta")
        if cb:
            cb("chunk ")
        return sample_query_result()

    mock_agent_service.process_query.side_effect = _side_effect
    r = e2e_client.post("/api/chat/query/stream", json={"query": "stream me"})
    assert r.status_code == 200
    assert "text/event-stream" in (r.headers.get("content-type") or "")
    final_lines = [
        ln for ln in r.text.splitlines() if ln.startswith("data:") and '"type": "final"' in ln
    ]
    assert final_lines, r.text[:500]
    data_part = final_lines[-1].split("data:", 1)[1].strip()
    payload = json.loads(data_part)
    assert payload["type"] == "final"
    assert payload["payload"]["message_id"] == "msg-e2e-abc"


def test_list_sessions(e2e_client, mock_session_services):
    now = datetime.now(timezone.utc)
    mock_session_services.get_user_sessions.return_value = [
        {
            "id": "s1",
            "user_id": "u1",
            "persona": "dealer",
            "title": "T",
            "started_at": now,
            "updated_at": now,
            "is_active": True,
            "message_count": 3,
        }
    ]
    r = e2e_client.get("/api/chat/sessions", params={"user_id": "u1"})
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["id"] == "s1"


def test_create_session(e2e_client, mock_session_services):
    now = datetime.now(timezone.utc)
    mock_session_services.create_session.return_value = {
        "id": "new-s",
        "user_id": "u1",
        "persona": "dealer",
        "title": None,
        "started_at": now,
        "updated_at": now,
        "is_active": True,
        "message_count": 0,
    }
    r = e2e_client.post(
        "/api/chat/sessions",
        json={"user_id": "u1", "persona": "dealer"},
    )
    assert r.status_code == 200
    assert r.json()["id"] == "new-s"


def test_get_messages_404_unknown_session(e2e_client, mock_session_services):
    mock_session_services.get_session_messages.return_value = None
    r = e2e_client.get("/api/chat/sessions/nope/messages")
    assert r.status_code == 404


def test_get_messages_returns_transcript(e2e_client, mock_session_services):
    mock_session_services.get_session_messages.return_value = [
        {"role": "user", "content": "Hi", "message_id": None, "citations": [], "metadata": {}},
        {
            "role": "assistant",
            "content": "Hello",
            "message_id": "mid-1",
            "citations": [],
            "metadata": {},
        },
    ]
    r = e2e_client.get("/api/chat/sessions/s1/messages")
    assert r.status_code == 200
    msgs = r.json()
    assert msgs[-1]["message_id"] == "mid-1"


def test_patch_session_404_and_success(e2e_client, mock_session_services):
    mock_session_services.rename_session.return_value = False
    ra = e2e_client.patch("/api/chat/sessions/bad", json={"title": "x"})
    assert ra.status_code == 404

    mock_session_services.rename_session.return_value = True
    rb = e2e_client.patch("/api/chat/sessions/good", json={"title": "Renamed"})
    assert rb.status_code == 200


def test_delete_session_404_and_success(e2e_client, mock_session_services):
    mock_session_services.archive_session.return_value = False
    ra = e2e_client.delete("/api/chat/sessions/bad")
    assert ra.status_code == 404

    mock_session_services.archive_session.return_value = True
    rb = e2e_client.delete("/api/chat/sessions/good")
    assert rb.status_code == 200


def test_feedback_invalid_rating(e2e_client, mock_session_services):
    r = e2e_client.post("/api/feedback/mid-x", json={"rating": "maybe"})
    assert r.status_code == 400


def test_feedback_success(e2e_client, mock_session_services):
    mock_session_services.update_feedback.return_value = True
    r = e2e_client.post("/api/feedback/mid-x", json={"rating": "helpful"})
    assert r.status_code == 200
    assert r.json().get("success") is True


def test_feedback_persistence_failure_returns_500(e2e_client, mock_session_services):
    mock_session_services.update_feedback.return_value = False
    r = e2e_client.post("/api/feedback/mid-x", json={"rating": "not_helpful"})
    assert r.status_code == 500
    assert r.json().get("detail") == "Failed to submit feedback"


def test_voice_transcribe_payload_too_small(e2e_client, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "VOICE_MIN_UPLOAD_BYTES", 100)
    tiny = b"x" * 8
    files = {"file": ("x.webm", BytesIO(tiny), "audio/webm")}
    r = e2e_client.post("/api/voice/transcribe", files=files)
    assert r.status_code == 422


def test_voice_transcribe_success(e2e_client, monkeypatch):
    import backend.routers.voice as voice_mod
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "VOICE_MIN_UPLOAD_BYTES", 32)

    vs = MagicMock()
    vs.__class__.__name__ = "FakeStt"
    vs.provider_name = "fake"
    vs.transcribe_audio.return_value = "user said hello"

    monkeypatch.setattr(voice_mod, "get_voice_service", lambda: vs)
    audio = b"\x00" * 64
    files = {"file": ("clip.webm", BytesIO(audio), "audio/webm")}
    r = e2e_client.post(
        "/api/voice/transcribe",
        params={"language_code": "en-IN", "sample_rate_hertz": 48000},
        files=files,
    )
    assert r.status_code == 200
    assert r.json().get("transcript") == "user said hello"


def test_voice_transcribe_runtime_error_503(e2e_client, monkeypatch):
    import backend.routers.voice as voice_mod

    vs = MagicMock()
    vs.transcribe_audio.side_effect = RuntimeError("STT not wired")
    monkeypatch.setattr(voice_mod, "get_voice_service", lambda: vs)
    audio = b"\x01" * 64
    files = {"file": ("clip.webm", BytesIO(audio), "audio/webm")}
    r = e2e_client.post("/api/voice/transcribe", files=files)
    assert r.status_code == 503


def test_jwt_enforced_chat_requires_bearer(e2e_client, mock_agent_service, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "k" * 32)
    r = e2e_client.post("/api/chat/query", json={"query": "hello"})
    assert r.status_code == 401


def test_jwt_bearer_allows_chat_and_overrides_user(e2e_client, mock_agent_service, monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_REQUIRE_JWT", True)
    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "k" * 32)
    monkeypatch.setattr(
        "backend.middleware.api_jwt.is_token_version_valid",
        lambda _uid, _tv: True,
    )

    monkeypatch.setattr(
        "backend.security.user_profile.get_user_profile",
        lambda _uid: {"user_id": "jwt-u1", "persona": "internal", "username": "+91 90000 00000", "name": "JWT User"},
    )
    token = create_access_token(user_id="jwt-u1", token_version=1)
    r = e2e_client.post(
        "/api/chat/query",
        json={"query": "ping"},
        headers={"Authorization": f"Bearer {token}"},
        params={"user_id": "ignored", "persona": "ignored"},
    )
    assert r.status_code == 200
    kw = mock_agent_service.process_query.call_args.kwargs
    assert kw["user_id"] == "jwt-u1"
    assert kw["persona"] == "internal"


def test_chat_query_internal_error_surfaces_500(e2e_client, mock_agent_service):
    mock_agent_service.process_query.side_effect = RuntimeError("boom")
    r = e2e_client.post("/api/chat/query", json={"query": "oops"})
    assert r.status_code == 500
    assert r.json().get("detail") == "Internal server error"
