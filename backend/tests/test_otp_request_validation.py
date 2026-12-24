"""OTP request body validation (422 before whitelist)."""

import unittest

from pydantic import ValidationError

from backend.models.requests import OTPRequest, OTPVerifyRequest


class TestOtpRequestValidation(unittest.TestCase):
    def test_valid_ten_digit_phone(self):
        m = OTPRequest(phone_number="+91 90000 00000")
        self.assertEqual(m.phone_number, "+91 90000 00000")

    def test_valid_with_country_prefix(self):
        m = OTPRequest(phone_number="919876543210")
        self.assertEqual(m.phone_number, "+91 90000 00000")

    def test_empty_phone_rejected(self):
        with self.assertRaises(ValidationError):
            OTPRequest(phone_number="")

    def test_nine_digit_rejected(self):
        with self.assertRaises(ValidationError):
            OTPRequest(phone_number="123456789")

    def test_eleven_digit_rejected(self):
        with self.assertRaises(ValidationError):
            OTPRequest(phone_number="12345678901")

    def test_verify_otp_format(self):
        OTPVerifyRequest(phone_number="+91 90000 00000", otp="123456")

    def test_verify_otp_non_six_digit_rejected(self):
        with self.assertRaises(ValidationError):
            OTPVerifyRequest(phone_number="+91 90000 00000", otp="12345")
