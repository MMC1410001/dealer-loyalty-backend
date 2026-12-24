import unittest


class TestVoiceUploadLimit(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_large_audio_payload(self):
        from backend.routers.voice import transcribe_audio_endpoint
        from backend.src.config.settings import settings
        from io import BytesIO
        from fastapi import HTTPException
        from starlette.datastructures import Headers

        # Set small limit for test
        settings.VOICE_MAX_UPLOAD_BYTES = 10

        # UploadFile.content_type is derived from headers; set it via Headers.
        from fastapi import UploadFile

        f = UploadFile(
            filename="x.webm",
            file=BytesIO(b"a" * 12),
            headers=Headers({"content-type": "audio/webm"}),
        )
        with self.assertRaises(HTTPException) as ctx:
            await transcribe_audio_endpoint(file=f)
        self.assertEqual(ctx.exception.status_code, 413)

    async def test_rejects_tiny_audio_payload(self):
        """Junk / minimal buffers must be 422, not 500 (see API test FUNC-028)."""
        from backend.routers.voice import transcribe_audio_endpoint
        from backend.src.config.settings import settings
        from io import BytesIO
        from fastapi import HTTPException, UploadFile
        from starlette.datastructures import Headers

        settings.VOICE_MIN_UPLOAD_BYTES = 64
        settings.VOICE_MAX_UPLOAD_BYTES = 2 * 1024 * 1024
        f = UploadFile(
            filename="x.webm",
            file=BytesIO(b"\x00\x01"),
            headers=Headers({"content-type": "audio/webm"}),
        )
        with self.assertRaises(HTTPException) as ctx:
            await transcribe_audio_endpoint(file=f)
        self.assertEqual(ctx.exception.status_code, 422)

