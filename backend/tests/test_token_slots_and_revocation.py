"""Unit tests for multi-device JWT slots (session_store + token_revocation)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from backend.security import token_revocation
from backend.src.storage.session_store import SessionStore


class _FakeUsersCollection:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}

    def find_one(self, query, projection=None):
        uid = query.get("_id")
        doc = self.docs.get(uid)
        if not doc:
            return None
        if not projection:
            return dict(doc)
        return {k: doc[k] for k in projection if k in doc and k != "_id"} | {"_id": doc["_id"]}

    def find_one_and_update(self, query, update, projection=None, return_document=False):
        uid = query["_id"]
        doc = dict(self.docs.get(uid, {"_id": uid, "api_token_version": 1}))
        if "$inc" in update:
            doc["api_token_version"] = int(doc.get("api_token_version", 1)) + int(
                update["$inc"].get("api_token_version", 0)
            )
        self.docs[uid] = doc
        return doc

    def update_one(self, query, update, upsert=False):
        uid = query["_id"]
        doc = dict(self.docs.get(uid, {"_id": uid}))
        if "$set" in update:
            doc.update(update["$set"])
        self.docs[uid] = doc
        return MagicMock(matched_count=1, upserted_id=uid if upsert else None)


class TestNormalizeApiTokenSlots(unittest.TestCase):
    def test_empty_slots_use_legacy_version(self):
        out = SessionStore._normalize_api_token_slots(None, 5)
        self.assertEqual(out, [5])

    def test_invalid_slot_entries_skipped(self):
        out = SessionStore._normalize_api_token_slots(["bad", 3, None], None)
        self.assertEqual(out, [3])

    def test_defaults_to_one(self):
        self.assertEqual(SessionStore._normalize_api_token_slots([], None), [1])


class TestSessionStoreTokenSlots(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SessionStore.__new__(SessionStore)
        self.store.db = MagicMock()
        self.store.db.users = _FakeUsersCollection()

    def test_register_and_validate_slots(self):
        uid = "user-a"
        tv1 = self.store.register_api_token_slot(uid, 3)
        tv2 = self.store.register_api_token_slot(uid, 3)
        self.assertTrue(self.store.is_api_token_slot_valid(uid, tv1))
        self.assertTrue(self.store.is_api_token_slot_valid(uid, tv2))

    def test_fourth_login_evicts_oldest(self):
        uid = "user-b"
        tvs = [self.store.register_api_token_slot(uid, 3) for _ in range(4)]
        active = self.store.get_api_token_slots(uid)
        self.assertEqual(len(active), 3)
        self.assertNotIn(tvs[0], active)
        self.assertIn(tvs[3], active)

    def test_revoke_single_slot(self):
        uid = "user-c"
        tv1 = self.store.register_api_token_slot(uid, 3)
        tv2 = self.store.register_api_token_slot(uid, 3)
        self.store.revoke_api_token_slot(uid, tv1)
        self.assertFalse(self.store.is_api_token_slot_valid(uid, tv1))
        self.assertTrue(self.store.is_api_token_slot_valid(uid, tv2))

    def test_revoke_all_slots_invalidates_previous(self):
        uid = "user-d"
        tv_old = self.store.register_api_token_slot(uid, 3)
        tv_new = self.store.revoke_all_api_token_slots(uid)
        self.assertFalse(self.store.is_api_token_slot_valid(uid, tv_old))
        self.assertTrue(self.store.is_api_token_slot_valid(uid, tv_new))
        self.assertEqual(self.store.get_api_token_slots(uid), [tv_new])


class TestTokenRevocationModule(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_users = _FakeUsersCollection()
        self.store = SessionStore.__new__(SessionStore)
        self.store.db = MagicMock()
        self.store.db.users = self.fake_users

        def _factory():
            return self.store

        self._orig = token_revocation.get_session_store
        token_revocation.get_session_store = _factory  # type: ignore[method-assign]

    def tearDown(self) -> None:
        token_revocation.get_session_store = self._orig  # type: ignore[method-assign]

    def test_is_token_version_valid_rejects_none(self):
        self.assertFalse(token_revocation.is_token_version_valid("u", None))

    def test_mint_and_revoke_user_token_version(self):
        uid = "u-rev"
        tv = token_revocation.mint_user_access_token_version(uid)
        self.assertTrue(token_revocation.is_token_version_valid(uid, tv))
        token_revocation.revoke_user_token_version(uid, tv)
        self.assertFalse(token_revocation.is_token_version_valid(uid, tv))

    def test_bump_user_token_version_invalidates_old(self):
        uid = "u-bump"
        tv_old = token_revocation.mint_user_access_token_version(uid)
        token_revocation.bump_user_token_version(uid)
        self.assertFalse(token_revocation.is_token_version_valid(uid, tv_old))

    def test_get_user_token_version_returns_latest(self):
        uid = "u-get"
        tv = token_revocation.mint_user_access_token_version(uid)
        self.assertEqual(token_revocation.get_user_token_version(uid), tv)


if __name__ == "__main__":
    unittest.main()
