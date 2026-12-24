"""Pydantic request bodies and query models shared by FastAPI routers.

Validation runs before route handlers: OTP phone/OTP shapes are normalized here (**422** on failure).
See OpenAPI / ``/docs`` for field-level descriptions exposed to QA and integrators.
"""

from typing import Annotated, Optional

from pydantic import BaseModel, BeforeValidator, Field, field_validator



def _coerce_otp_phone(value: object) -> str:
    """Exactly 10 digits, or 12 digits with leading 91 (country code). Runs before whitelist (422 vs 403)."""
    if value is None:
        raise ValueError("phone_number is required")
    digits = "".join(ch for ch in str(value).strip() if ch.isdigit())
    if len(digits) == 10:
        return digits
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:]
    raise ValueError("phone_number must be exactly 10 digits (e.g. +91 90000 00000 or 919876543210)")


def _coerce_otp_six(value: object) -> str:
    if value is None:
        raise ValueError("otp is required")
    s = str(value).strip()
    if len(s) != 6 or not s.isdigit():
        raise ValueError("otp must be exactly 6 digits")
    return s


OtpPhoneNumber = Annotated[str, BeforeValidator(_coerce_otp_phone)]
OtpSixDigits = Annotated[str, BeforeValidator(_coerce_otp_six)]


class LoginRequest(BaseModel):
    username: str = Field(..., description="User email address")
    persona: str = Field(..., description="User persona (dealer or internal)")


class OTPRequest(BaseModel):
    phone_number: OtpPhoneNumber = Field(..., description="10-digit phone number (or +91 / 91 prefix)")
    # persona is now determined server-side from the whitelisted_users MongoDB collection
    persona: Optional[str] = Field(None, description="Deprecated – determined from MongoDB")


class OTPVerifyRequest(BaseModel):
    phone_number: OtpPhoneNumber = Field(..., description="10-digit phone number (or +91 / 91 prefix)")
    otp: OtpSixDigits = Field(..., description="6-digit OTP")
    login_challenge: Optional[str] = Field(
        None,
        description="One-time value from POST /api/auth/request-otp; required when AUTH_REQUIRE_LOGIN_CHALLENGE is enabled.",
    )
    # persona is now determined server-side from the whitelisted_users MongoDB collection
    persona: Optional[str] = Field(None, description="Deprecated – determined from MongoDB")


def _validate_non_empty_query(value: object) -> str:
    if value is None:
        raise ValueError("query is required")
    text = str(value).strip()
    if not text:
        raise ValueError("query must not be empty")
    return text


class QueryRequest(BaseModel):
    query: str = Field(..., description="User's question")
    session_id: Optional[str] = Field(None, description="Session ID (optional for single-query; required for follow-ups)")

    @field_validator("query", mode="before")
    @classmethod
    def _query_not_blank(cls, value: object) -> str:
        return _validate_non_empty_query(value)


class CreateSessionRequest(BaseModel):
    user_id: str = Field(..., description="User ID (must match JWT sub when authenticated)")
    persona: str = Field(
        ...,
        description="Session persona: dealer or internal (may differ from profile; not required to match JWT)",
    )


class UpdateSessionRequest(BaseModel):
    title: str = Field(..., description="New session title")


class FeedbackRequest(BaseModel):
    rating: str = Field(..., description="Feedback rating (helpful or not_helpful)")
