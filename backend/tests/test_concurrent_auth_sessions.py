"""Multi-device JWT slots: OTP request must not revoke other devices."""

from unittest.mock import MagicMock

import pytest

from backend.security.api_jwt import create_access_token, decode_access_token
from backend.security.token_revocation import (
    is_token_version_valid,
    mint_user_access_token_version,
    revoke_user_token_version,
)
from backend.services.auth_service import AuthService


@pytest.fixture
def session_store(monkeypatch):
    store = MagicMock()
    slots_by_user: dict[str, list[int]] = {}

    def _slots(user_id: str) -> list[int]:
        return list(slots_by_user.get(user_id, [1]))

    store.get_api_token_slots.side_effect = lambda uid: _slots(uid)
    store.is_api_token_slot_valid.side_effect = lambda uid, tv: int(tv) in _slots(uid)
    store.get_api_token_version.side_effect = lambda uid: max(_slots(uid))

    def register(uid, max_slots):
        current = _slots(uid)
        new_tv = max(current) + 1
        updated = (current + [new_tv])[-max(1, int(max_slots)) :]
        slots_by_user[uid] = updated
        return new_tv

    store.register_api_token_slot.side_effect = register

    def revoke(uid, tv):
        remaining = [s for s in _slots(uid) if s != int(tv)] or [1]
        slots_by_user[uid] = remaining

    store.revoke_api_token_slot.side_effect = revoke
    store.revoke_all_api_token_slots.side_effect = lambda uid: register(uid, 1)

    monkeypatch.setattr(
        "backend.security.token_revocation.get_session_store",
        lambda: store,
    )
    monkeypatch.setattr(
        "backend.services.auth_service.get_session_store",
        lambda: store,
    )
    return store, slots_by_user


def test_request_otp_does_not_bump_token_version(session_store):
    store, _ = session_store
    svc = AuthService()
    svc.session_store = store
    store.check_whitelist.return_value = {
        "name": "Test",
        "persona": "dealer",
        "status": "active",
    }
    store.get_otp.return_value = None
    store.save_otp.return_value = None

    svc.request_otp("+91 90000 00000")

    store.bump_api_token_version_for_username.assert_not_called()


def test_three_devices_stay_valid_fourth_evicts_oldest(session_store, monkeypatch):
    monkeypatch.setattr(
        "backend.security.token_revocation._max_concurrent_auth_sessions",
        lambda: 3,
    )
    user_id = "user-multi"
    tv1 = mint_user_access_token_version(user_id)
    tv2 = mint_user_access_token_version(user_id)
    tv3 = mint_user_access_token_version(user_id)

    assert is_token_version_valid(user_id, tv1)
    assert is_token_version_valid(user_id, tv2)
    assert is_token_version_valid(user_id, tv3)

    tv4 = mint_user_access_token_version(user_id)
    assert is_token_version_valid(user_id, tv4)
    assert not is_token_version_valid(user_id, tv1)
    assert is_token_version_valid(user_id, tv2)
    assert is_token_version_valid(user_id, tv3)


def test_logout_revokes_only_current_device(session_store):
    user_id = "user-logout"
    tv_desktop = mint_user_access_token_version(user_id)
    tv_mobile = mint_user_access_token_version(user_id)

    revoke_user_token_version(user_id, tv_desktop)

    assert not is_token_version_valid(user_id, tv_desktop)
    assert is_token_version_valid(user_id, tv_mobile)


def test_jwt_roundtrip_carries_token_version(monkeypatch):
    import backend.src.config.settings as cfg

    monkeypatch.setattr(cfg.settings, "API_JWT_SECRET", "t" * 32)
    token = create_access_token(user_id="u1", token_version=7)
    payload = decode_access_token(token)
    assert payload["sub"] == "u1"
    assert payload["tv"] == 7


def test_bump_token_version_for_phone_no_user(session_store):
    from backend.security.token_revocation import bump_token_version_for_phone

    store, _ = session_store
    store.bump_api_token_version_for_username.return_value = None
    assert bump_token_version_for_phone("+91 90000 00000") is None
