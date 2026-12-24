"""OTP request/verify and login orchestration (Mongo whitelist, MTalkz SMS, dev/test bypass flags).

Used exclusively by ``backend.routers.auth``. HTTP status mapping lives in that router; this module returns
``(success, message)`` tuples or dicts for successful login.
"""

import logging
import secrets
from datetime import datetime, timedelta
from typing import Dict, Optional

import requests

from backend.src.config.settings import settings
from backend.src.storage.models import OTPRecord
from backend.src.storage.session_store import get_session_store

logger = logging.getLogger(__name__)


# If whitelist has no display name, avoid showing persona-like slugs from stale users.name as the profile label.
_ROLE_LIKE_NAMES = frozenset(
    {"developer", "dev", "dealer", "internal", "admin", "user", "test", "guest"}
)


class AuthService:
    """Encapsulates whitelist checks, OTP lifecycle, and user/session creation on successful verify."""

    def __init__(self):
        self.session_store = get_session_store()


    @staticmethod
    def _allowed_static_test_otps() -> set[str]:
        """6-digit OTPs accepted without DB when AUTH_ALLOW_TEST_OTP_BYPASS is enabled."""
        if not settings.AUTH_ALLOW_TEST_OTP_BYPASS:
            return set()
        raw = (getattr(settings, "AUTH_TEST_OTP_CODES", "") or "").strip()
        if not raw:
            return {"000000", "123456"}
        return {x.strip() for x in raw.split(",") if x.strip() and len(x.strip()) == 6 and x.strip().isdigit()}

    def _normalize_phone(self, phone_number: str) -> str:
        """Strip non-digits and return last 10 digits."""
        clean = "".join(filter(str.isdigit, phone_number))
        return clean[-10:] if len(clean) >= 10 else clean

    def login(self, phone_number: str, persona: str, name: str = "") -> Dict:
        """Log the user in, creating or fetching their user record and a session."""
        phone_number = self._normalize_phone(phone_number)
        try:
            wl_row = self.session_store.check_whitelist(phone_number)
            from_whitelist = (wl_row.get("name") or "").strip() if wl_row else ""
            from_verify = (name or "").strip()
            resolved_name = from_whitelist or from_verify
            resolved_persona = wl_row["persona"] if wl_row else persona

            user = self.session_store.get_or_create_user(
                phone_number, resolved_persona, resolved_name
            )
            self.session_store.record_login(
                user.id, phone_number, resolved_name, resolved_persona
            )
            existing_sessions = self.session_store.get_user_sessions(user.id, limit=1)

            session_id = None
            if existing_sessions:
                session_id = existing_sessions[0].id
                logger.info(f"Auto-loaded session {session_id} for user {phone_number}")
            else:
                session = self.session_store.create_session(user.id, resolved_persona)
                session_id = session.id
                logger.info(f"Created new session {session_id} for user {phone_number}")

            user_row = self.session_store.db.users.find_one({"_id": user.id}, {"name": 1})
            persisted = (user_row.get("name") or "").strip() if user_row else ""
            display_name = resolved_name or persisted
            if not resolved_name and persisted.lower() in _ROLE_LIKE_NAMES:
                display_name = ""

            return {
                "user_id": user.id,
                "username": phone_number,
                "persona": resolved_persona,
                "name": display_name or None,
                "session_id": session_id,
            }
        except Exception as e:
            logger.error(f"Login failed: {e}")
            raise

    def request_otp(self, phone_number: str) -> tuple[bool, str, str | None]:
        """Validate whitelist via MongoDB, generate OTP, send via MTalkz, and store.

        Returns ``(success, message, login_challenge)`` where ``login_challenge`` is set on success.
        """
        phone_number = self._normalize_phone(phone_number)
        
        # 0. Check for rate limiting (at most 1 OTP per 60 seconds)
        existing_otp = self.session_store.get_otp(phone_number)
        if existing_otp:
            # OTPRecord.created_at is when it was saved
            time_since_request = datetime.now() - existing_otp.created_at
            if time_since_request < timedelta(seconds=60):
                wait_time = 60 - int(time_since_request.total_seconds())
                return False, f"Please wait {wait_time} seconds before requesting a new OTP.", None

        # 1. Validate against MongoDB whitelisted_users collection (or dev bypass)
        whitelist_entry = self.session_store.check_whitelist(phone_number)
        if not whitelist_entry:
            if settings.AUTH_OTP_DEV_MODE:
                whitelist_entry = {
                    "name": settings.AUTH_DEV_DEFAULT_NAME,
                    "persona": settings.AUTH_DEV_DEFAULT_PERSONA,
                    "status": "active",
                }
                logger.warning(
                    "AUTH_OTP_DEV_MODE: allowing OTP for %s without whitelist (persona=%s)",
                    phone_number,
                    whitelist_entry["persona"],
                )
            else:
                logger.warning(f"Phone {phone_number} not whitelisted")
                return False, "This phone number is not whitelisted. Please contact support.", None

        if whitelist_entry["status"] == "inactive":
            logger.warning(f"Phone {phone_number} is whitelisted but inactive")
            return False, "Your account is currently inactive. Please contact your administrator.", None

        persona = whitelist_entry["persona"]

        # 2. Generate 6-digit OTP (cryptographic RNG; not ``random`` module)
        otp = str(secrets.randbelow(900_000) + 100_000)
        login_challenge = secrets.token_urlsafe(32)
        logger.info(f"Generated OTP for {phone_number}")

        otp_ttl_min = int(getattr(settings, "OTP_EXPIRE_MINUTES", 5) or 5)
        # 3. Store OTP in DB (short-lived; invalidated on successful verify)
        otp_record = OTPRecord(
            phone_number=phone_number,
            otp=otp,
            expires_at=datetime.now() + timedelta(minutes=max(1, otp_ttl_min)),
            persona=persona,
            created_at=datetime.now(),
            login_challenge=login_challenge,
        )
        self.session_store.save_otp(otp_record)

        # 4. Send SMS via MTalkz (skipped in dev mode; OTP is only in logs)
        if settings.AUTH_OTP_DEV_MODE:
            logger.warning("AUTH_OTP_DEV_MODE: OTP for %s is %s (SMS not sent)", phone_number, otp)
            return True, "Success", login_challenge

        try:
            success, msg = self._send_sms(phone_number, otp)
            if not success:
                return False, f"SMS send failed: {msg}", None
            return True, "Success", login_challenge
        except Exception as e:
            return False, f"Error in SMS logical flow: {str(e)}", None

    def _verify_otp_static_bypass(self, phone_number: str, otp: str) -> Optional[Dict]:
        """When AUTH_ALLOW_TEST_OTP_BYPASS and OTP is in static list, login without DB OTP row."""
        static_ok = self._allowed_static_test_otps()
        if otp not in static_ok:
            return None
        whitelist_entry = self.session_store.check_whitelist(phone_number)
        if whitelist_entry:
            if whitelist_entry["status"] == "inactive":
                logger.warning("verify_otp: %s is inactive (static OTP rejected)", phone_number)
                return None
            name, persona = whitelist_entry["name"], whitelist_entry["persona"]
        else:
            name, persona = settings.AUTH_DEV_DEFAULT_NAME, settings.AUTH_DEV_DEFAULT_PERSONA
        logger.warning(
            "AUTH_ALLOW_TEST_OTP_BYPASS: accepting static test OTP for %s (whitelisted=%s)",
            phone_number,
            bool(whitelist_entry),
        )
        return self.login(phone_number, persona, name)

    def _verify_otp_resolve_whitelist_profile(self, phone_number: str) -> tuple[Optional[Dict], Optional[str], Optional[str]]:
        """Return (whitelist_entry, name, persona) or (None, None, None) if OTP verify cannot proceed."""
        whitelist_entry = self.session_store.check_whitelist(phone_number)
        if whitelist_entry:
            if whitelist_entry["status"] == "inactive":
                logger.warning("verify_otp: %s is inactive", phone_number)
                return None, None, None
            return whitelist_entry, whitelist_entry["name"], whitelist_entry["persona"]
        if settings.AUTH_OTP_DEV_MODE:
            return None, settings.AUTH_DEV_DEFAULT_NAME, settings.AUTH_DEV_DEFAULT_PERSONA
        logger.warning("verify_otp: %s not whitelisted", phone_number)
        return None, None, None

    def _login_challenge_required(self) -> bool:
        if not getattr(settings, "AUTH_REQUIRE_LOGIN_CHALLENGE", True):
            return False
        if settings.AUTH_ALLOW_TEST_OTP_BYPASS:
            return False
        return bool((getattr(settings, "API_JWT_SECRET", "") or "").strip())

    def _validate_login_challenge(self, phone_number: str, login_challenge: str | None) -> bool:
        if not self._login_challenge_required():
            return True
        if not login_challenge:
            logger.warning("verify_otp: missing login_challenge for %s", phone_number)
            return False
        if not self.session_store.validate_login_challenge(phone_number, login_challenge):
            logger.warning("verify_otp: invalid login_challenge for %s", phone_number)
            return False
        return True

    def verify_otp(
        self,
        phone_number: str,
        otp: str,
        login_challenge: str | None = None,
    ) -> Optional[Dict]:
        """Verify OTP and return login result if valid."""
        phone_number = self._normalize_phone(phone_number)
        logger.info("verify_otp called for %s", phone_number)

        if not self._validate_login_challenge(phone_number, login_challenge):
            return None

        bypass = self._verify_otp_static_bypass(phone_number, otp)
        if bypass is not None:
            return bypass

        whitelist_entry, name, persona = self._verify_otp_resolve_whitelist_profile(phone_number)
        if name is None or persona is None:
            return None

        otp_record = self.session_store.get_otp(phone_number)
        if not otp_record or otp_record.otp != otp:
            logger.warning("Invalid or expired OTP for %s", phone_number)
            return None

        if self._login_challenge_required():
            if not login_challenge or otp_record.login_challenge != login_challenge.strip():
                logger.warning("verify_otp: login_challenge mismatch for %s", phone_number)
                return None

        if settings.AUTH_OTP_DEV_MODE and not whitelist_entry:
            persona = otp_record.persona

        self.session_store.delete_otp(phone_number)
        return self.login(phone_number, persona, name)

    def _send_sms(self, phone_number: str, otp: str) -> tuple[bool, str]:
        """Call MTalkz API to send OTP SMS."""
        payload = {
            "apikey": settings.MTALKZ_API_KEY,
            "senderid": settings.MTALKZ_SENDER_ID,
            "number": f"91{phone_number}",
            "template_id": settings.MTALKZ_TEMPLATE_ID,
            "custom": {
                "var1": otp,
            },
        }
        if not settings.MTALKZ_API_KEY or not settings.MTALKZ_SENDER_ID or not settings.MTALKZ_TEMPLATE_ID:
            return False, "Missing MTalkz configuration (API key/sender/template)"
        try:
            response = requests.post(
                settings.MTALKZ_API_URL,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            if response.status_code != 200:
                return False, f"MTalkz returned {response.status_code}: {response.text[:100]}"

            res_data = response.json()
            logger.info(f"MTalkz response for {phone_number}: {res_data}")
            return True, "Success"
        except Exception as e:
            logger.error(f"MTalkz API call failed: {e}")
            return False, str(e)

    def validate_persona(self, persona: str) -> bool:
        return persona in [settings.PERSONA_DEALER, settings.PERSONA_INTERNAL]


_auth_service_instance = None


def get_auth_service() -> AuthService:
    global _auth_service_instance
    if _auth_service_instance is None:
        _auth_service_instance = AuthService()
    return _auth_service_instance
