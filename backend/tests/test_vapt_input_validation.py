"""VAPT: empty query rejection, session identity, soft archive."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.models.requests import QueryRequest
from backend.security.resource_auth import resolve_claimed_user_id


def test_query_request_rejects_empty_string():
    with pytest.raises(ValueError, match="empty"):
        QueryRequest(query="")


def test_query_request_rejects_whitespace_only():
    with pytest.raises(ValueError, match="empty"):
        QueryRequest(query="   ")


def test_query_request_accepts_non_empty():
    req = QueryRequest(query="what is E30 warranty?")
    assert req.query == "what is E30 warranty?"


def test_resolve_user_id_rejects_jwt_mismatch():
    scope = {"type": "http", "headers": [], "state": {}}
    request = Request(scope)
    request.state.api_user_id = "jwt-user-abc"

    with pytest.raises(HTTPException) as exc:
        resolve_claimed_user_id(request, "func018-user-other", strict_mismatch=True)
    assert exc.value.status_code == 403
    assert "identity" in (exc.value.detail or "").lower()


def test_resolve_user_id_uses_jwt_when_claim_matches_or_anonymous():
    scope = {"type": "http", "headers": [], "state": {}}
    request = Request(scope)
    request.state.api_user_id = "jwt-user-abc"

    assert resolve_claimed_user_id(request, "jwt-user-abc") == "jwt-user-abc"
    assert resolve_claimed_user_id(request, "anonymous") == "jwt-user-abc"


def test_archive_session_keeps_messages_readable(monkeypatch):
    """After archive, get_session and messages remain (soft delete)."""
    from backend.src.storage.session_store import SessionStore

    store = SessionStore.__new__(SessionStore)
    store.db = MagicMock()

    session_id = "sess-soft-1"
    session_doc = {
        "_id": session_id,
        "user_id": "u1",
        "persona": "dealer",
        "title": None,
        "started_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
        "is_active": True,
        "message_count": 1,
    }

    def find_one(query, *args, **kwargs):
        if query.get("_id") == session_id:
            return dict(session_doc)
        return None

    store.db.sessions.find_one = find_one
    store.db.sessions.update_one = MagicMock(return_value=MagicMock(matched_count=1))
    store.db.archived_sessions.insert_one = MagicMock()
    msg_cursor = MagicMock()
    msg_cursor.sort = MagicMock(return_value=iter([]))
    store.db.messages.find = MagicMock(return_value=msg_cursor)

    ok = SessionStore.archive_session(store, session_id)
    assert ok is True
    store.db.messages.delete_many.assert_not_called()
    store.db.sessions.delete_one.assert_not_called()
    store.db.sessions.update_one.assert_called_once()
    update_set = store.db.sessions.update_one.call_args[0][1]["$set"]
    assert update_set["is_active"] is False
