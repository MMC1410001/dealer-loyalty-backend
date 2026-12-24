import unittest
from unittest.mock import patch


class _Resp:
    def __init__(self, payload):
        self._payload = payload
        self.text = ""

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class TestVoiceProviderParsing(unittest.TestCase):
    def test_sarvam_parses_transcript_field(self):
        from backend.services.voice_service import SarvamVoiceService
        from backend.src.config.settings import settings

        old_key = settings.SARVAM_API_KEY
        old_url = settings.SARVAM_STT_URL
        old_mode = getattr(settings, "SARVAM_STT_MODE", "codemix")
        try:
            settings.SARVAM_API_KEY = "k"
            settings.SARVAM_STT_URL = "https://example.com/stt"
            settings.SARVAM_STT_MODE = "codemix"
            svc = SarvamVoiceService()
            with patch("backend.services.voice_service.requests.post", return_value=_Resp({"transcript": "hello world"})) as post_mock:
                out = svc.transcribe_audio(b"123", mime_type="audio/webm")
            self.assertEqual(out, "hello world")
            kwargs = post_mock.call_args.kwargs
            self.assertEqual(kwargs.get("data", {}).get("mode"), "codemix")
        finally:
            settings.SARVAM_API_KEY = old_key
            settings.SARVAM_STT_URL = old_url
            settings.SARVAM_STT_MODE = old_mode

    def test_soniox_parses_nested_text(self):
        from backend.services.voice_service import SonioxVoiceService
        from backend.src.config.settings import settings

        old_key = settings.SONIOX_API_KEY
        old_url = settings.SONIOX_STT_URL
        try:
            settings.SONIOX_API_KEY = "k"
            settings.SONIOX_STT_URL = "https://example.com/transcribe"
            svc = SonioxVoiceService()
            payload = {"results": [{"alternatives": [{"text": "namaste"}]}]}
            with patch("backend.services.voice_service.requests.post", return_value=_Resp(payload)):
                out = svc.transcribe_audio(b"123", mime_type="audio/webm")
            self.assertEqual(out, "namaste")
        finally:
            settings.SONIOX_API_KEY = old_key
            settings.SONIOX_STT_URL = old_url

