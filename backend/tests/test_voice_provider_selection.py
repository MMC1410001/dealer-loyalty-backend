import unittest


class TestVoiceProviderSelection(unittest.TestCase):
    def test_factory_selects_sarvam(self):
        import backend.services.voice_service as vs
        from backend.src.config.settings import settings

        old_provider = settings.VOICE_STT_PROVIDER
        old_key = settings.SARVAM_API_KEY
        try:
            settings.VOICE_STT_PROVIDER = "sarvam"
            settings.SARVAM_API_KEY = "x"
            vs._voice_service_instance = None
            svc = vs.get_voice_service()
            self.assertEqual(svc.provider_name, "SarvamVoiceService")
        finally:
            vs._voice_service_instance = None
            settings.VOICE_STT_PROVIDER = old_provider
            settings.SARVAM_API_KEY = old_key

    def test_factory_selects_soniox(self):
        import backend.services.voice_service as vs
        from backend.src.config.settings import settings

        old_provider = settings.VOICE_STT_PROVIDER
        old_key = settings.SONIOX_API_KEY
        try:
            settings.VOICE_STT_PROVIDER = "soniox"
            settings.SONIOX_API_KEY = "x"
            vs._voice_service_instance = None
            svc = vs.get_voice_service()
            self.assertEqual(svc.provider_name, "SonioxVoiceService")
        finally:
            vs._voice_service_instance = None
            settings.VOICE_STT_PROVIDER = old_provider
            settings.SONIOX_API_KEY = old_key

