"""MongoDB-based session store with Q&A pair storage.

Stores conversations as Q&A pairs with full analytics, sources, and feedback.
Supports archive-on-delete for debugging (never hard delete).
"""

import logging
import uuid
import os
import threading
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

from backend.src.config.settings import settings
from backend.src.storage.mongodb_database import get_mongodb
from backend.src.storage.models import (
    User,
    Session,
    QAPair,
    Question,
    Response,
    Source,
    Analytics,
    Feedback,
    Debug,
    DisplayInfo,
    TokenUsage,
    LatencyBreakdown,
    ConversationHistoryItem,
    ConversationMemory,
    ConversationSummaryRecord,
    OTPRecord,
)

logger = logging.getLogger(__name__)

# App version for tracing
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
ENVIRONMENT = os.getenv("ENVIRONMENT", "dev")


class SessionStore:
    """Service for storing and retrieving sessions with Q&A pairs."""

    def __init__(self):
        self.db = get_mongodb()
        self._ensure_indexes()

    def _ensure_indexes(self):
        """Create indexes for efficient queries."""
        try:
            # Messages collection indexes
            self.db.messages.create_index([("session_id", 1), ("message_index", 1)])
            self.db.messages.create_index([("user_id", 1), ("question.asked_at", -1)])
            self.db.messages.create_index([("analytics.final_confidence", 1)])
            self.db.messages.create_index([("analytics.detected_product", 1)])
            self.db.messages.create_index([("analytics.query_type", 1)])
            self.db.messages.create_index([("analytics.escalated", 1)])
            self.db.messages.create_index([("trace_id", 1)])

            # Sessions collection indexes
            self.db.sessions.create_index([("user_id", 1), ("updated_at", -1)])
            self.db.sessions.create_index([("is_active", 1)])

            # OTP collection indexes
            self.db.otp.create_index("phone_number")
            self.db.otp.create_index("expires_at", expireAfterSeconds=0)
            # Guards use ``_id`` = ``phone:<10-digit>`` or ``ip:<addr>`` (no unique phone_number index).
            try:
                self.db.otp_verify_guards.drop_index("phone_number_1")
            except Exception:
                pass
            self.db.otp_verify_guards.create_index("locked_until")
            self.db.otp_verify_guards.delete_many(
                {"phone_number": None, "_id": {"$regex": r"^ip:"}}
            )

            # Refresh tokens (opaque) — allow immediate revocation and rotation.
            self.db.api_refresh_tokens.create_index("expires_at", expireAfterSeconds=0)
            self.db.api_refresh_tokens.create_index([("user_id", 1), ("token_hash", 1)], unique=True)

            # Login events indexes
            self.db.login_events.create_index("phone_number")
            self.db.login_events.create_index("user_id")
            self.db.login_events.create_index([("logged_in_at", -1)])

            logger.info("MongoDB indexes created/verified")
        except Exception as e:
            logger.warning("Could not create indexes: %s", e)

    # ==================== API REFRESH TOKENS ====================

    @staticmethod
    def _hash_refresh_token(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def mint_refresh_token(self, user_id: str, *, token_version: int) -> str:
        """Create an opaque refresh token, store its hash, and return the raw token."""
        days = int(getattr(settings, "API_REFRESH_TOKEN_EXPIRE_DAYS", 14) or 14)
        days = max(1, min(days, 60))
        raw = secrets.token_urlsafe(48)
        token_hash = self._hash_refresh_token(raw)
        self.db.api_refresh_tokens.insert_one(
            {
                "_id": str(uuid.uuid4()),
                "user_id": str(user_id),
                "token_version": int(token_version),
                "token_hash": token_hash,
                "created_at": datetime.now(),
                "expires_at": datetime.now() + timedelta(days=days),
                "rotated": False,
            }
        )
        return raw

    def consume_refresh_token_any(self, raw_token: str) -> dict | None:
        """Atomically mark refresh token as rotated and return record (or None)."""
        if not raw_token:
            return None
        token_hash = self._hash_refresh_token(raw_token)
        doc = self.db.api_refresh_tokens.find_one_and_update(
            {"token_hash": token_hash, "rotated": False},
            {"$set": {"rotated": True, "rotated_at": datetime.now()}},
            return_document=True,
        )
        return doc

    def revoke_refresh_token(self, user_id: str, raw_token: str) -> None:
        if not raw_token:
            return
        token_hash = self._hash_refresh_token(raw_token)
        self.db.api_refresh_tokens.delete_many({"user_id": str(user_id), "token_hash": token_hash})

    # ==================== USER OPERATIONS ====================

    def get_or_create_user(self, username: str, persona: str = "dealer", name: str = "") -> User:
        """Get existing user or create new one."""
        user_doc = self.db.users.find_one({"username": username})

        if user_doc:
            update_fields = {"last_active": datetime.now(), "persona": persona}
            if name:
                update_fields["name"] = name
            self.db.users.update_one(
                {"_id": user_doc["_id"]},
                {"$set": update_fields}
            )
            return User(
                id=user_doc["_id"],
                username=user_doc["username"],
                persona=persona,
                created_at=user_doc.get("created_at", datetime.now()),
            )

        new_user = {
            "_id": str(uuid.uuid4()),
            "username": username,
            "phone_number": username,
            "name": name,
            "persona": persona,
            "created_at": datetime.now(),
            "last_active": datetime.now(),
        }
        self.db.users.insert_one(new_user)
        logger.info("Created new user: %s", username)
        return User(
            id=new_user["_id"],
            username=username,
            persona=persona,
            created_at=new_user["created_at"],
        )

    def record_login(self, user_id: str, phone_number: str, name: str, persona: str):
        """Record a login event for audit and analytics."""
        self.db.login_events.insert_one({
            "_id": str(uuid.uuid4()),
            "user_id": user_id,
            "phone_number": phone_number,
            "name": name,
            "persona": persona,
            "logged_in_at": datetime.now(),
        })
        logger.info("Recorded login for %s (%s)", name, phone_number)

    def get_api_token_version(self, user_id: str) -> int:
        """Current API JWT version for ``user_id`` (default 1)."""
        doc = self.db.users.find_one(
            {"_id": user_id},
            {"api_token_version": True},  # nosec B105
        )
        if not doc:
            return 1
        try:
            return max(1, int(doc.get("api_token_version") or 1))
        except (TypeError, ValueError):
            return 1

    def bump_api_token_version(self, user_id: str) -> int:
        """Increment stored token version and return the new value."""
        doc = self.db.users.find_one_and_update(
            {"_id": user_id},
            {"$inc": {"api_token_version": 1}},  # nosec B105
            projection={"api_token_version": True},  # nosec B105
            return_document=True,
        )
        if not doc:
            return 1
        try:
            return max(1, int(doc.get("api_token_version") or 1))
        except (TypeError, ValueError):
            return 1

    def bump_api_token_version_for_username(self, username: str) -> int | None:
        """Bump token version when user exists; return new version or ``None`` if no user row."""
        user_doc = self.db.users.find_one({"username": username}, {"_id": 1})
        if not user_doc:
            return None
        return self.bump_api_token_version(user_doc["_id"])

    @staticmethod
    def _normalize_api_token_slots(raw_slots, legacy_version: int | None) -> list[int]:
        slots: list[int] = []
        if isinstance(raw_slots, list):
            for item in raw_slots:
                try:
                    slots.append(max(1, int(item)))
                except (TypeError, ValueError):
                    continue
        if not slots and legacy_version is not None:
            try:
                slots.append(max(1, int(legacy_version)))
            except (TypeError, ValueError):
                slots.append(1)
        if not slots:
            slots.append(1)
        return slots

    def get_api_token_slots(self, user_id: str) -> list[int]:
        """Return all JWT ``tv`` values still accepted for ``user_id``."""
        doc = self.db.users.find_one(
            {"_id": user_id},
            {"api_token_slots": True, "api_token_version": True},  # nosec B105
        )
        if not doc:
            return [1]
        return self._normalize_api_token_slots(
            doc.get("api_token_slots"),
            doc.get("api_token_version"),
        )

    def is_api_token_slot_valid(self, user_id: str, token_version: int) -> bool:
        return int(token_version) in self.get_api_token_slots(user_id)

    def register_api_token_slot(self, user_id: str, max_slots: int) -> int:
        """Allocate a new JWT version and keep at most ``max_slots`` active devices."""
        cap = max(1, int(max_slots))
        doc = self.db.users.find_one(
            {"_id": user_id},
            {"api_token_slots": True, "api_token_version": True},  # nosec B105
        )
        slots = self._normalize_api_token_slots(
            (doc or {}).get("api_token_slots"),
            (doc or {}).get("api_token_version"),
        )
        new_tv = max(slots) + 1
        slots.append(new_tv)
        slots = slots[-cap:]
        self.db.users.update_one(
            {"_id": user_id},
            {
                "$set": {
                    "api_token_slots": slots,
                    "api_token_version": new_tv,
                }
            },
            upsert=True,
        )
        return new_tv

    def revoke_api_token_slot(self, user_id: str, token_version: int) -> None:
        """Remove one device JWT version (e.g. on logout from that device)."""
        slots = [s for s in self.get_api_token_slots(user_id) if s != int(token_version)]
        if not slots:
            slots = [1]
        latest = max(slots)
        self.db.users.update_one(
            {"_id": user_id},
            {"$set": {"api_token_slots": slots, "api_token_version": latest}},
        )

    def revoke_all_api_token_slots(self, user_id: str) -> int:
        """Invalidate every outstanding JWT for ``user_id`` (logout-all-devices)."""
        new_tv = self.bump_api_token_version(user_id)
        self.db.users.update_one(
            {"_id": user_id},
            {"$set": {"api_token_slots": [new_tv], "api_token_version": new_tv}},
        )
        return new_tv

    def ensure_api_token_version(self, user_id: str) -> int:
        """Set initial token version on first login if missing."""
        current = self.get_api_token_version(user_id)
        self.db.users.update_one(
            {"_id": user_id},
            {"$setOnInsert": {"api_token_version": current}},
        )
        return current

    def get_message_owner_user_id(self, message_id: str) -> str | None:
        """Return owning ``user_id`` for a Q&A message, or ``None`` if not found."""
        doc = self.db.messages.find_one({"_id": message_id}, {"user_id": 1})
        if not doc:
            return None
        return str(doc.get("user_id") or "") or None

    def get_user_profile(self, user_id: str) -> dict | None:
        """Profile for authenticated clients (fetched at runtime, not stored in JWT)."""
        doc = self.db.users.find_one(
            {"_id": user_id},
            {"username": 1, "persona": 1, "name": 1, "phone_number": 1},
        )
        if not doc:
            return None
        sessions = self.get_user_sessions(user_id, limit=1)
        session_id = sessions[0].id if sessions else None
        username = (doc.get("username") or doc.get("phone_number") or "").strip()
        return {
            "user_id": user_id,
            "username": username or None,
            "persona": doc.get("persona") or "dealer",
            "name": (doc.get("name") or "").strip() or None,
            "session_id": session_id,
        }

    def validate_login_challenge(self, phone_number: str, login_challenge: str) -> bool:
        """Return True if challenge matches the active OTP row for this phone."""
        if not login_challenge or not login_challenge.strip():
            return False
        doc = self.db.otp.find_one(
            {
                "phone_number": phone_number,
                "expires_at": {"$gt": datetime.now()},
                "login_challenge": login_challenge.strip(),
            }
        )
        return doc is not None

    # ==================== WHITELIST OPERATIONS ====================

    _WHITELIST_NAME_KEYS = (
        "name",
        "full_name",
        "display_name",
        "user_name",
        "contact_name",
        "Name",
        "FullName",
        "displayName",
    )

    @staticmethod
    def _extract_whitelist_display_name(doc: dict) -> str:
        for key in SessionStore._WHITELIST_NAME_KEYS:
            val = doc.get(key)
            if val is None or isinstance(val, (dict, list)):
                continue
            s = str(val).strip()
            if s:
                return s
        return ""

    @staticmethod
    def _normalize_whitelist_persona(raw) -> str:
        """Map DB values (e.g. developer) to API personas dealer | internal."""
        from backend.src.config.settings import settings as _settings

        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return _settings.PERSONA_DEALER
        s = str(raw).strip().lower().replace(" ", "").replace("_", "")
        aliases = {
            "developer": _settings.PERSONA_INTERNAL,
            "dev": _settings.PERSONA_INTERNAL,
            "internal": _settings.PERSONA_INTERNAL,
            "employee": _settings.PERSONA_INTERNAL,
            "staff": _settings.PERSONA_INTERNAL,
            "dealer": _settings.PERSONA_DEALER,
            "channelpartner": _settings.PERSONA_DEALER,
            "channel_partner": _settings.PERSONA_DEALER,
        }
        if s in aliases:
            return aliases[s]
        if s in (_settings.PERSONA_DEALER, _settings.PERSONA_INTERNAL):
            return s
        return _settings.PERSONA_DEALER

    def check_whitelist(self, phone_number: str) -> dict | None:
        """Check if a phone number is whitelisted in the whitelisted_users collection.

        Normalizes input by stripping non-digits and using the last 10-digits.
        Returns a dict with 'name', 'persona', and 'status' if found, else None.
        Status can be 'active' or 'inactive'.
        """
        clean_number = self._normalize_last10_digits(phone_number)
        if not clean_number:
            return None

        doc = self._find_whitelist_user_doc(clean_number)
        if not doc:
            return None

        display_name = self._extract_whitelist_display_name(doc)
        persona = self._normalize_whitelist_persona(
            doc.get("persona") or doc.get("role") or doc.get("user_type")
        )
        return {
            "name": display_name,
            "persona": persona,
            "status": "active" if doc.get("is_active", True) else "inactive",
        }

    @staticmethod
    def _normalize_last10_digits(raw: str) -> str:
        digits = "".join(filter(str.isdigit, raw or ""))
        if len(digits) > 10:
            digits = digits[-10:]
        return digits if len(digits) == 10 else ""

    def _find_whitelist_user_doc(self, clean_number: str) -> dict | None:
        """Fetch whitelist user row using best-effort fallbacks."""
        # Prefer exact phone_number match first. A single $or can return another doc that matched
        # only e.g. mobile/phone with the same digits but missing name — wrong row wins by scan order.
        doc = self.db.whitelisted_users.find_one({"phone_number": clean_number})
        if doc:
            return doc
        if clean_number.isdigit():
            try:
                doc = self.db.whitelisted_users.find_one({"phone_number": int(clean_number)})
                if doc:
                    return doc
            except ValueError:
                pass
        or_conditions = self._whitelist_alt_phone_conditions(clean_number)
        if not or_conditions:
            return None
        return self.db.whitelisted_users.find_one({"$or": or_conditions})

    @staticmethod
    def _whitelist_alt_phone_conditions(clean_number: str) -> list[dict]:
        out: list[dict] = []
        for alt in ("phone", "mobile", "msisdn", "phoneNumber"):
            out.append({alt: clean_number})
            if clean_number.isdigit():
                try:
                    out.append({alt: int(clean_number)})
                except ValueError:
                    pass
        return out

    # ==================== OTP OPERATIONS ====================


    def save_otp(self, otp_record: OTPRecord):
        """Save OTP record to database."""
        # Delete existing OTP for this number if any
        self.db.otp.delete_many({"phone_number": otp_record.phone_number})

        doc = otp_record.model_dump()
        self.db.otp.insert_one(doc)
        logger.info("Saved OTP for %s", otp_record.phone_number)

    def get_otp(self, phone_number: str) -> Optional[OTPRecord]:
        """Get OTP record for a phone number."""
        doc = self.db.otp.find_one({
            "phone_number": phone_number,
            "expires_at": {"$gt": datetime.now()}
        })
        if not doc:
            return None
        return OTPRecord(**doc)

    def delete_otp(self, phone_number: str):
        """Delete OTP record for a phone number."""
        self.db.otp.delete_many({"phone_number": phone_number})
        logger.info("Deleted OTP for %s", phone_number)

    def normalize_phone_number(self, phone_number: str) -> str:
        """Return normalized 10-digit phone or empty string."""
        return self._normalize_last10_digits(phone_number)

    # ==================== OTP VERIFY GUARDS (rate limit + lockout) ====================

    @staticmethod
    def _phone_guard_id(phone_number: str) -> str:
        return f"phone:{phone_number}"

    @staticmethod
    def _ip_guard_id(client_ip: str) -> str:
        return f"ip:{client_ip}"

    def _otp_guard_settings(self) -> tuple[int, int, int, int]:
        from backend.src.config.settings import settings as cfg

        verify_limit = int(getattr(cfg, "OTP_VERIFY_RATE_LIMIT", 5) or 5)
        verify_window = int(getattr(cfg, "OTP_VERIFY_RATE_WINDOW_SECONDS", 300) or 300)
        max_failures = int(getattr(cfg, "OTP_VERIFY_MAX_FAILURES", 5) or 5)
        lockout_min = int(getattr(cfg, "OTP_VERIFY_LOCKOUT_MINUTES", 15) or 15)
        return verify_limit, verify_window, max_failures, lockout_min

    def is_otp_verify_locked(self, phone_number: str) -> tuple[bool, str]:
        doc = self.db.otp_verify_guards.find_one({"_id": self._phone_guard_id(phone_number)})
        if not doc:
            return False, ""
        locked_until = doc.get("locked_until")
        if locked_until and locked_until > datetime.now():
            wait_min = max(1, int((locked_until - datetime.now()).total_seconds() // 60) + 1)
            return True, (
                f"Too many failed OTP attempts. Try again in about {wait_min} minute(s)."
            )
        return False, ""

    def check_otp_verify_rate_limit(self, phone_number: str) -> tuple[bool, str]:
        verify_limit, verify_window, _, _ = self._otp_guard_settings()
        doc = self.db.otp_verify_guards.find_one({"_id": self._phone_guard_id(phone_number)})
        if not doc:
            return True, ""
        cutoff = datetime.now() - timedelta(seconds=verify_window)
        attempts = [t for t in (doc.get("verify_attempts") or []) if t >= cutoff]
        if len(attempts) >= verify_limit:
            return False, (
                f"Too many OTP verification attempts. "
                f"Maximum {verify_limit} per {verify_window // 60} minutes."
            )
        return True, ""

    def check_otp_verify_ip_rate_limit(self, client_ip: str) -> tuple[bool, str]:
        from backend.src.config.settings import settings as cfg

        ip_limit = int(getattr(cfg, "OTP_VERIFY_IP_RATE_LIMIT", 10) or 10)
        ip_window = int(getattr(cfg, "OTP_VERIFY_IP_RATE_WINDOW_SECONDS", 300) or 300)
        if not client_ip or client_ip == "unknown":
            return True, ""
        cutoff = datetime.now() - timedelta(seconds=ip_window)
        doc = self.db.otp_verify_guards.find_one({"_id": self._ip_guard_id(client_ip)})
        if not doc:
            return True, ""
        attempts = [t for t in (doc.get("verify_attempts") or []) if t >= cutoff]
        if len(attempts) >= ip_limit:
            return False, "Too many OTP verification attempts from this network."
        return True, ""

    def record_otp_verify_attempt(self, phone_number: str, client_ip: str) -> None:
        now = datetime.now()
        self.db.otp_verify_guards.update_one(
            {"_id": self._phone_guard_id(phone_number)},
            {
                "$push": {
                    "verify_attempts": {
                        "$each": [now],
                        "$slice": -50,
                    }
                },
                "$set": {"phone_number": phone_number, "guard_type": "phone"},
                "$setOnInsert": {"failed_count": 0},
            },
            upsert=True,
        )
        if client_ip and client_ip != "unknown":
            self.db.otp_verify_guards.update_one(
                {"_id": self._ip_guard_id(client_ip)},
                {
                    "$push": {
                        "verify_attempts": {
                            "$each": [now],
                            "$slice": -100,
                        }
                    },
                    "$set": {"guard_type": "ip", "client_ip": client_ip},
                },
                upsert=True,
            )

    def record_otp_verify_failure(self, phone_number: str) -> None:
        _, verify_window, max_failures, lockout_min = self._otp_guard_settings()
        now = datetime.now()
        doc = self.db.otp_verify_guards.find_one({"_id": self._phone_guard_id(phone_number)})
        failed_count = int((doc or {}).get("failed_count") or 0) + 1
        failed_window_start = (doc or {}).get("failed_window_start")
        if not failed_window_start or failed_window_start < now - timedelta(seconds=verify_window):
            failed_count = 1
            failed_window_start = now
        update: dict = {
            "failed_count": failed_count,
            "failed_window_start": failed_window_start,
        }
        if failed_count >= max_failures:
            update["locked_until"] = now + timedelta(minutes=lockout_min)
            logger.warning(
                "OTP verify locked for phone (len=%s) after %s failures",
                len(phone_number),
                failed_count,
            )
        self.db.otp_verify_guards.update_one(
            {"_id": self._phone_guard_id(phone_number)},
            {"$set": {**update, "phone_number": phone_number, "guard_type": "phone"}},
            upsert=True,
        )

    def clear_otp_verify_guard(self, phone_number: str) -> None:
        self.db.otp_verify_guards.delete_one({"_id": self._phone_guard_id(phone_number)})

    # ==================== SESSION OPERATIONS ====================

    def create_session(self, user_id: str, persona: str = "dealer") -> Session:
        """Create a new chat session."""
        session_id = str(uuid.uuid4())
        now = datetime.now()

        # Fetch phone_number and name from users collection for denormalization
        user_doc = self.db.users.find_one({"_id": user_id}, {"phone_number": 1, "name": 1})
        phone_number = user_doc.get("phone_number", "") if user_doc else ""
        user_name = user_doc.get("name", "") if user_doc else ""

        session_doc = {
            "_id": session_id,
            "user_id": user_id,
            "phone_number": phone_number,
            "user_name": user_name,
            "persona": persona,
            "title": None,
            "started_at": now,
            "updated_at": now,
            "is_active": True,
            "message_count": 0,
        }
        self.db.sessions.insert_one(session_doc)
        logger.info("Created session %s for user %s", session_id, user_id)

        return Session(
            id=session_id,
            user_id=user_id,
            persona=persona,
            started_at=now,
            updated_at=now,
        )

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        doc = self.db.sessions.find_one({"_id": session_id})
        if not doc:
            return None

        return Session(
            id=doc["_id"],
            user_id=doc.get("user_id", ""),
            persona=doc.get("persona", "dealer"),
            title=doc.get("title"),
            started_at=doc.get("started_at", datetime.now()),
            updated_at=doc.get("updated_at", datetime.now()),
            is_active=doc.get("is_active", True),
            message_count=doc.get("message_count", 0),
        )

    def get_user_sessions(
        self,
        user_id: str,
        limit: int = 20,
        active_only: bool = True
    ) -> List[Session]:
        """Get user's sessions for sidebar display."""
        query = {"user_id": user_id}
        if active_only:
            query["is_active"] = True

        cursor = self.db.sessions.find(query).sort("updated_at", -1).limit(limit)

        return [
            Session(
                id=doc["_id"],
                user_id=doc["user_id"],
                persona=doc.get("persona", "dealer"),
                title=doc.get("title"),
                started_at=doc.get("started_at", datetime.now()),
                updated_at=doc.get("updated_at", datetime.now()),
                is_active=doc.get("is_active", True),
                message_count=doc.get("message_count", 0),
            )
            for doc in cursor
        ]

    def update_session_title(self, session_id: str, title: str) -> bool:
        """Update session title. Returns False if no session matched ``session_id``."""
        result = self.db.sessions.update_one(
            {"_id": session_id},
            {"$set": {"title": title, "updated_at": datetime.now()}},
        )
        return bool(getattr(result, "matched_count", 0))

    # ==================== Q&A PAIR OPERATIONS ====================

    def add_qa_pair(
        self,
        session_id: str,
        user_id: str,
        persona: str,
        question_content: str,
        response_content: str,
        sources: Optional[List[Dict]] = None,
        analytics: Optional[Dict] = None,
        debug: Optional[Dict] = None,
        metadata: Optional[Dict] = None,
    ) -> QAPair:
        """Add a complete Q&A pair to the session.

        This is the main storage method - stores question + response together.
        """
        # Ensure the session document exists (frontend may provide its own session_id).
        # Without this, message_count stays 0 and session memory (last_products, last_intent) never persists.
        now = datetime.now()
        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$setOnInsert": {
                    "_id": session_id,
                    "created_at": now,
                    "message_count": 0,
                    "archived": False,
                },
                "$set": {"updated_at": now, "user_id": user_id, "persona": persona},
            },
            upsert=True,
        )

        # Get current message count for index (after ensuring session exists)
        session = self.get_session(session_id)
        message_index = session.message_count if session else 0

        qa_id = str(uuid.uuid4())

        # Build source objects
        source_list = []
        if sources:
            for s in sources:
                source_list.append(Source(
                    chunk_id=s.get("chunk_id"),
                    product_name=s.get("product_name"),
                    doc_type=s.get("doc_type"),
                    page=s.get("page"),
                    score=s.get("score"),
                    text_snippet=s.get("text_snippet"),
                ))

        # Build analytics object
        analytics_obj = None
        if analytics:
            tokens = None
            if analytics.get("tokens"):
                tokens = TokenUsage(**analytics["tokens"])

            latency_breakdown = None
            if analytics.get("latency_breakdown"):
                latency_breakdown = LatencyBreakdown(**analytics["latency_breakdown"])

            # Calculate total cost (LLM + embedding)
            llm_cost = analytics.get("cost_usd", 0) or 0
            embedding_cost = analytics.get("embedding_cost_usd", 0) or 0
            total_cost = llm_cost + embedding_cost

            analytics_obj = Analytics(
                query_type=analytics.get("query_type"),
                query_intent=analytics.get("query_intent"),
                detected_product=analytics.get("detected_product"),
                detected_product_family=analytics.get("detected_product_family"),
                classification_method=analytics.get("classification_method"),
                classification_confidence=analytics.get("classification_confidence"),
                retrieval_strategy=analytics.get("retrieval_strategy"),
                retrieval_confidence=analytics.get("retrieval_confidence"),
                chunks_retrieved=analytics.get("chunks_retrieved"),
                chunks_after_rerank=analytics.get("chunks_after_rerank"),
                llm_model=analytics.get("llm_model"),
                llm_confidence=analytics.get("llm_confidence"),
                final_confidence=analytics.get("final_confidence"),
                escalated=analytics.get("escalated", False),
                latency_ms=analytics.get("latency_ms"),
                latency_breakdown=latency_breakdown,
                tokens=tokens,
                cost_usd=total_cost,  # Total cost (LLM + embedding)
                llm_cost_usd=llm_cost,  # LLM cost only
                embedding_tokens=analytics.get("embedding_tokens"),
                embedding_cost_usd=embedding_cost,  # Embedding cost only
                retry_count=analytics.get("retry_count", 0),
                route_path=analytics.get("route_path", []),
            )

        # Build debug object
        debug_obj = None
        if debug:
            debug_obj = Debug(
                errors=debug.get("errors", []),
                warnings=debug.get("warnings", []),
                raw_scores=debug.get("raw_scores", []),
            )

        # Build display info for MongoDB Compass
        confidence = analytics.get("final_confidence", 0) if analytics else 0
        latency = analytics.get("latency_ms", 0) if analytics else 0
        display_title = f"{analytics.get('query_type', 'query')} - {analytics.get('detected_product', 'general')}" if analytics else "query"

        display = DisplayInfo(
            title=display_title[:50],
            status=f"{'OK' if confidence >= 0.6 else 'LOW'} {confidence:.0%}",
            duration=f"{latency/1000:.1f}s" if latency else None,
        )

        # Fetch phone_number and name from session for denormalization
        session_doc = self.db.sessions.find_one({"_id": session_id}, {"phone_number": 1, "user_name": 1})
        phone_number = session_doc.get("phone_number", "") if session_doc else ""
        user_name = session_doc.get("user_name", "") if session_doc else ""

        # Create Q&A pair document
        qa_doc = {
            "_id": qa_id,
            "trace_id": str(uuid.uuid4()),
            "environment": ENVIRONMENT,
            "app_version": APP_VERSION,
            "session_id": session_id,
            "user_id": user_id,
            "phone_number": phone_number,
            "user_name": user_name,
            "persona": persona,
            "message_index": message_index,
            "question": {
                "content": question_content,
                "asked_at": now,
            },
            "response": {
                "content": response_content,
                "generated_at": now,
            },
            "sources": [s.model_dump() for s in source_list],
            "analytics": analytics_obj.model_dump() if analytics_obj else None,
            "metadata": metadata or {},
            "feedback": None,
            "debug": debug_obj.model_dump() if debug_obj else None,
            "_display": display.model_dump(),
        }

        self.db.messages.insert_one(qa_doc)

        # Update session
        title_update = {}
        if message_index == 0:
            # Auto-generate title from first question
            title = question_content[:50] + ("..." if len(question_content) > 50 else "")
            title_update["title"] = title

        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$set": {"updated_at": now, **title_update},
                "$inc": {"message_count": 1}
            }
        )

        logger.info("Added Q&A pair to session %s (index=%d)", session_id, message_index)

        return QAPair(
            id=qa_id,
            session_id=session_id,
            user_id=user_id,
            persona=persona,
            message_index=message_index,
            question=Question(content=question_content, asked_at=now),
            response=Response(content=response_content, generated_at=now),
            sources=source_list,
            analytics=analytics_obj,
            metadata=metadata or {},
            debug=debug_obj,
        )

    def get_session_message_pairs_tail(self, session_id: str, max_pairs: int) -> List[QAPair]:
        """Load only the last ``max_pairs`` Q&A documents, ascending by ``message_index``.

        Uses a reverse sort + limit so long threads do not scan or hydrate the full history.
        """
        if max_pairs <= 0:
            return []
        cursor = (
            self.db.messages.find({"session_id": session_id})
            .sort("message_index", -1)
            .limit(int(max_pairs))
        )
        docs = list(cursor)
        docs.reverse()
        return [self._doc_to_qa_pair(d) for d in docs]

    def get_session_messages(
        self, session_id: str, max_pairs: Optional[int] = None
    ) -> List[QAPair]:
        """Get Q&A pairs for a session, ordered by message_index.

        When ``max_pairs`` is set, only the most recent pairs are loaded (efficient for UI).
        When omitted, the full thread is returned (same behavior as before).
        """
        if max_pairs is not None and int(max_pairs) > 0:
            return self.get_session_message_pairs_tail(session_id, int(max_pairs))

        cursor = self.db.messages.find({"session_id": session_id}).sort("message_index", 1)

        qa_pairs = []
        for doc in cursor:
            qa_pairs.append(self._doc_to_qa_pair(doc))

        return qa_pairs

    def _doc_to_qa_pair(self, doc: Dict) -> QAPair:
        """Convert MongoDB document to QAPair object."""
        # Parse sources
        sources = []
        for s in doc.get("sources", []):
            sources.append(Source(**s))

        # Parse analytics
        analytics = None
        if doc.get("analytics"):
            a = doc["analytics"]
            tokens = TokenUsage(**a["tokens"]) if a.get("tokens") else None
            latency_breakdown = LatencyBreakdown(**a["latency_breakdown"]) if a.get("latency_breakdown") else None
            analytics = Analytics(
                **{k: v for k, v in a.items() if k not in ["tokens", "latency_breakdown"]},
                tokens=tokens,
                latency_breakdown=latency_breakdown,
            )

        # Parse feedback
        feedback = None
        if doc.get("feedback"):
            feedback = Feedback(**doc["feedback"])

        # Parse debug
        debug = None
        if doc.get("debug"):
            debug = Debug(**doc["debug"])

        return QAPair(
            id=doc["_id"],
            trace_id=doc.get("trace_id", ""),
            environment=doc.get("environment", "dev"),
            app_version=doc.get("app_version", "1.0.0"),
            session_id=doc["session_id"],
            user_id=doc["user_id"],
            persona=doc.get("persona", "dealer"),
            message_index=doc.get("message_index", 0),
            question=Question(**doc["question"]),
            response=Response(**doc["response"]),
            sources=sources,
            analytics=analytics,
            metadata=doc.get("metadata", {}),
            feedback=feedback,
            debug=debug,
        )

    # ==================== FEEDBACK OPERATIONS ====================

    def update_feedback(
        self,
        message_id: str,
        rating: Optional[str],
        comment: Optional[str] = None
    ):
        """Update feedback for a Q&A pair.

        Args:
            message_id: The Q&A pair ID
            rating: "helpful", "not_helpful", or None to clear
            comment: Optional feedback comment
        """
        if rating is None:
            self.db.messages.update_one(
                {"_id": message_id},
                {"$unset": {"feedback": ""}}
            )
            logger.info("Cleared feedback for message (id_len=%s)", len(str(message_id)))
            return

        self.db.messages.update_one(
            {"_id": message_id},
            {
                "$set": {
                    "feedback": {
                        "rating": rating,
                        "rated_at": datetime.now(),
                        "comment": comment,
                    }
                }
            }
        )
        logger.info(
            "Updated feedback for message (id_len=%s, rating=%s)",
            len(str(message_id)),
            rating,
        )

    # ==================== ARCHIVE OPERATIONS ====================

    def archive_session(self, session_id: str, archived_by: str = "user") -> bool:
        """Archive a session (soft delete).

        Marks the session inactive and retains messages for GET /messages (audit/restore).
        Optionally snapshots to ``archived_sessions`` without removing active rows.
        Returns False if the session id does not exist.
        """
        session = self.get_session(session_id)
        if not session:
            logger.warning("Session not found for archiving (id_len=%s)", len(session_id or ""))
            return False

        messages = self.get_session_messages(session_id)
        now = datetime.now()

        archive_doc = {
            "_id": str(uuid.uuid4()),
            "original_session_id": session_id,
            "user_id": session.user_id,
            "persona": session.persona,
            "title": session.title,
            "started_at": session.started_at,
            "updated_at": session.updated_at,
            "message_count": session.message_count,
            "messages": [m.model_dump() for m in messages],
            "archived_at": now,
            "archived_by": archived_by,
            "archive_reason": "user_delete",
        }
        self.db.archived_sessions.insert_one(archive_doc)

        result = self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$set": {
                    "is_active": False,
                    "archived_at": now,
                    "archived_by": archived_by,
                    "updated_at": now,
                }
            },
        )
        if not getattr(result, "matched_count", 0):
            return False

        logger.info(
            "Archived session (soft, id_len=%s, messages=%d)",
            len(session_id or ""),
            len(messages),
        )
        return True

    # ==================== CONTEXT MEMORY ====================

    def get_conversation_history_for_llm(
        self,
        session_id: str,
        max_turns: int = 5
    ) -> List[ConversationHistoryItem]:
        """Get conversation history formatted for LLM context."""
        try:
            from backend.src.config.settings import settings as _settings

            cap = int(getattr(_settings, "SESSION_CONTEXT_DB_MAX_PAIRS", 32) or 32)
        except Exception:
            cap = 32
        need = max(1, min(int(max_turns), max(cap, 1)))
        qa_pairs = self.get_session_message_pairs_tail(session_id, need)

        recent = qa_pairs[-max_turns:] if len(qa_pairs) > max_turns else qa_pairs

        history = []
        for qa in recent:
            # Add user message
            history.append(ConversationHistoryItem(
                role="user",
                content=qa.question.content,
                query_type=qa.analytics.query_type if qa.analytics else None,
                detected_product=qa.analytics.detected_product if qa.analytics else None,
            ))
            # Add assistant message
            history.append(ConversationHistoryItem(
                role="assistant",
                content=qa.response.content,
                query_type=qa.analytics.query_type if qa.analytics else None,
                detected_product=qa.analytics.detected_product if qa.analytics else None,
            ))

        return history

    def get_recent_conversation_summary_text(
        self,
        session_id: str,
        max_turns: int = 3,
        max_question_chars: int = 150,
        max_answer_chars: int = 250,
    ) -> str:
        """Build a short text summary of the last N Q&A turns for context retention.

        Used so the LLM and routing can stay scoped to "what was just discussed"
        when the user asks follow-ups like "give their warranty comparison".

        Returns:
            String like "User: Q1. Assistant: A1 (truncated). User: Q2. ..."
        """
        try:
            from backend.src.config.settings import settings as _settings

            cap = int(getattr(_settings, "SESSION_CONTEXT_DB_MAX_PAIRS", 32) or 32)
        except Exception:
            cap = 32
        need = max(1, min(int(max_turns), max(cap, 1)))
        qa_pairs = self.get_session_message_pairs_tail(session_id, need)
        if not qa_pairs:
            return ""
        recent = qa_pairs[-max_turns:] if len(qa_pairs) > max_turns else qa_pairs
        parts = []
        for qa in recent:
            q = (qa.question.content or "").strip()
            a = (qa.response.content or "").strip()
            if len(q) > max_question_chars:
                q = q[:max_question_chars] + "..."
            if len(a) > max_answer_chars:
                a = a[:max_answer_chars] + "..."
            parts.append(f"User: {q}")
            parts.append(f"Assistant: {a}")
        return " ".join(parts)

    def get_last_assistant_response(self, session_id: str) -> Optional[tuple[str, List[Dict]]]:
        """Get the content and sources of the last assistant message in this session.

        Used for follow-up rewrites (e.g. 'write in simple language') so we rewrite
        the previous answer instead of running a new retrieval.

        Returns:
            (response_content, sources) or None if no messages. sources are dicts with chunk_id, product_name, doc_type, page, score, text_snippet.
        """
        qa_pairs = self.get_session_message_pairs_tail(session_id, 1)
        if not qa_pairs:
            return None
        last = qa_pairs[-1]
        content = (last.response.content or "").strip()
        if not content:
            return None
        sources = []
        for s in getattr(last, "sources", []) or []:
            sources.append({
                "chunk_id": getattr(s, "chunk_id", None),
                "product_name": getattr(s, "product_name", None),
                "doc_type": getattr(s, "doc_type", None),
                "page": getattr(s, "page", None),
                "score": getattr(s, "score", None),
                "text_snippet": getattr(s, "text_snippet", None),
            })
        return (content, sources)

    def get_last_user_question(self, session_id: str) -> str:
        """Text of the user's question in the most recent completed Q&A (before the current request)."""
        qa_pairs = self.get_session_message_pairs_tail(session_id, 1)
        if not qa_pairs:
            return ""
        return (qa_pairs[-1].question.content or "").strip()

    # ==================== ENTITY MEMORY ====================

    def get_session_memory(self, session_id: str) -> Optional[ConversationMemory]:
        """Get or create entity memory for a session.

        Memory is stored in the session document under the 'memory' field.

        Args:
            session_id: Session ID to get memory for

        Returns:
            ConversationMemory instance, or None if session doesn't exist
        """
        session_doc = self.db.sessions.find_one({"_id": session_id})
        if not session_doc:
            return None

        memory_data = session_doc.get("memory")
        if memory_data:
            # Parse existing memory from MongoDB
            return ConversationMemory.from_dict({
                "session_id": session_id,
                **memory_data,
            })

        # No memory yet - create empty one
        return ConversationMemory(session_id=session_id)

    def update_session_memory(
        self,
        session_id: str,
        memory: ConversationMemory
    ) -> None:
        """Update entity memory for a session.

        Stores the memory state in the session document.

        Args:
            session_id: Session ID to update
            memory: ConversationMemory instance to save
        """
        # Convert to dict, excluding session_id (redundant)
        memory_dict = memory.to_dict()
        memory_dict.pop("session_id", None)

        # Convert datetime objects to MongoDB-compatible format
        if memory_dict.get("created_at"):
            memory_dict["created_at"] = memory.created_at
        if memory_dict.get("updated_at"):
            memory_dict["updated_at"] = memory.updated_at

        # Upsert so memory works even when session doc was not created via create_session().
        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$set": {
                    "memory": memory_dict,
                    "updated_at": datetime.now(),
                }
            },
            upsert=True,
        )
        logger.debug(
            "Updated memory for session %s: current_product=%s, history=%s",
            session_id,
            memory.current_product,
            memory.product_history,
        )

    def clear_session_memory(self, session_id: str) -> None:
        """Clear entity memory for a session.

        Called when starting a new chat or clearing conversation.

        Args:
            session_id: Session ID to clear memory for
        """
        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$unset": {"memory": ""},
                "$set": {"updated_at": datetime.now()},
            }
        )
        logger.info("Cleared memory for session %s", session_id)

    # ==================== CONVERSATION SUMMARIES ====================

    def save_summary(
        self,
        session_id: str,
        user_id: str,
        summary_text: str,
        turn_count: int,
        products_discussed: List[str],
        current_product: Optional[str],
        tokens_input: int = 0,
        tokens_output: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
        previous_summary: Optional[str] = None,
    ) -> str:
        """Save a conversation summary to the summaries collection.

        Creates a record for analytics, debugging, and potential future training.

        Args:
            session_id: Session this summary belongs to
            user_id: User who owns the session
            summary_text: LLM-generated summary
            turn_count: Turn count when summary was generated
            products_discussed: Products mentioned in summarized turns
            current_product: Current product at time of summarization
            tokens_input: Input tokens used for summarization
            tokens_output: Output tokens generated
            cost_usd: Cost of summarization
            latency_ms: Latency of summarization
            previous_summary: Previous summary if recursive

        Returns:
            ID of the created summary record
        """
        summary_id = str(uuid.uuid4())

        record = ConversationSummaryRecord(
            id=summary_id,
            session_id=session_id,
            user_id=user_id,
            summary_text=summary_text,
            previous_summary=previous_summary,
            turn_count=turn_count,
            products_discussed=products_discussed,
            current_product=current_product,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )

        doc = record.model_dump()
        doc["_id"] = summary_id

        self.db.summaries.insert_one(doc)

        logger.info(
            "Saved summary for session %s: turn=%d, tokens=%d, cost=$%.6f",
            session_id,
            turn_count,
            tokens_input + tokens_output,
            cost_usd,
        )

        return summary_id

    def get_session_summaries(
        self,
        session_id: str,
    ) -> List[ConversationSummaryRecord]:
        """Get all summaries for a session.

        Args:
            session_id: Session to get summaries for

        Returns:
            List of summary records ordered by turn count
        """
        cursor = self.db.summaries.find(
            {"session_id": session_id}
        ).sort("turn_count", 1)

        summaries = []
        for doc in cursor:
            doc["id"] = doc.pop("_id")
            summaries.append(ConversationSummaryRecord(**doc))

        return summaries

    def get_summary_analytics(
        self,
        days: int = 7,
    ) -> Dict[str, Any]:
        """Get analytics on summarization usage.

        Args:
            days: Number of days to look back

        Returns:
            Dictionary with summarization metrics
        """
        cutoff_date = datetime.now() - timedelta(days=days)

        pipeline = [
            {"$match": {"created_at": {"$gt": cutoff_date}}},
            {
                "$group": {
                    "_id": None,
                    "total_summaries": {"$sum": 1},
                    "total_tokens": {"$sum": {"$add": ["$tokens_input", "$tokens_output"]}},
                    "total_cost": {"$sum": "$cost_usd"},
                    "avg_latency": {"$avg": "$latency_ms"},
                    "unique_sessions": {"$addToSet": "$session_id"},
                }
            }
        ]

        result = list(self.db.summaries.aggregate(pipeline))
        metrics = result[0] if result else {}

        return {
            "total_summaries": metrics.get("total_summaries", 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "total_cost_usd": round(metrics.get("total_cost") or 0, 6),
            "avg_latency_ms": round(metrics.get("avg_latency") or 0, 0),
            "unique_sessions": len(metrics.get("unique_sessions", [])),
        }

    # ==================== ANALYTICS ====================

    def get_analytics_summary(
        self,
        user_id: Optional[str] = None,
        days: int = 7
    ) -> Dict[str, Any]:
        """Get analytics summary for dashboards."""
        cutoff_date = datetime.now() - timedelta(days=days)

        match_stage: Dict[str, Any] = {"question.asked_at": {"$gt": cutoff_date}}
        if user_id:
            match_stage["user_id"] = user_id

        # Aggregate metrics
        pipeline = [
            {"$match": match_stage},
            {
                "$group": {
                    "_id": None,
                    "total_messages": {"$sum": 1},
                    "avg_confidence": {"$avg": "$analytics.final_confidence"},
                    "avg_latency": {"$avg": "$analytics.latency_ms"},
                    "total_tokens": {"$sum": "$analytics.tokens.total"},
                    "total_cost": {"$sum": "$analytics.cost_usd"},
                    "helpful_count": {
                        "$sum": {"$cond": [{"$eq": ["$feedback.rating", "helpful"]}, 1, 0]}
                    },
                    "not_helpful_count": {
                        "$sum": {"$cond": [{"$eq": ["$feedback.rating", "not_helpful"]}, 1, 0]}
                    },
                }
            }
        ]

        result = list(self.db.messages.aggregate(pipeline))
        metrics = result[0] if result else {}

        # Intent breakdown
        intent_pipeline = [
            {"$match": {**match_stage, "analytics.query_intent": {"$ne": None}}},
            {"$group": {"_id": "$analytics.query_intent", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}}
        ]
        intent_results = list(self.db.messages.aggregate(intent_pipeline))
        intent_breakdown = {r["_id"]: r["count"] for r in intent_results}

        return {
            "total_messages": metrics.get("total_messages", 0),
            "avg_confidence": round(metrics.get("avg_confidence") or 0, 2),
            "avg_latency_ms": round(metrics.get("avg_latency") or 0, 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "total_cost_usd": round(metrics.get("total_cost") or 0, 4),
            "helpful_count": metrics.get("helpful_count", 0),
            "not_helpful_count": metrics.get("not_helpful_count", 0),
            "intent_breakdown": intent_breakdown,
        }


# Singleton accessor
_store_instance: Optional[SessionStore] = None
_store_lock = threading.Lock()


def get_session_store() -> SessionStore:
    """Get or create singleton SessionStore instance."""
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = SessionStore()
    return _store_instance
