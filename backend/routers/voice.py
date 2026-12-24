"""Voice API: multipart audio upload → transcript text (STT).

**Provider** is selected by `VOICE_STT_PROVIDER` (google, deepgram, sarvam, soniox). Credentials and limits
are environment-driven (`GOOGLE_*`, `DEEPGRAM_*`, `VOICE_MAX_UPLOAD_BYTES`, `VOICE_MIN_UPLOAD_BYTES`, etc.).

**QA**
- **413**: payload larger than max bytes.
- **422**: payload too small, corrupt, or unsupported audio (client should re-record).
- **503**: provider not configured (`RuntimeError` from service layer).

When `API_REQUIRE_JWT=true`, clients must send the same Bearer token as for chat.
"""

import logging
import traceback
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from backend.services.voice_service import get_voice_service
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/voice", tags=["voice"])

# Starlette: newer names avoid DeprecationWarning; older installs only have the legacy aliases.
_HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", None)
if _HTTP_413 is None:
    _HTTP_413 = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
_HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", None)
if _HTTP_422 is None:
    _HTTP_422 = status.HTTP_422_UNPROCESSABLE_ENTITY


def _transcribe_with_fallback(
    content: bytes,
    file: UploadFile,
    language_code: str,
    sample_rate_hertz: int,
) -> str:
    """Run primary STT and optional Google fallback when Deepgram returns empty."""
    voice_service = get_voice_service()
    if getattr(settings, "VOICE_LOG_STT_PROVIDER", True):
        logger.info("STT provider: %s", getattr(voice_service, "provider_name", voice_service.__class__.__name__))
    mime = file.content_type or "audio/webm"
    transcript = voice_service.transcribe_audio(
        content,
        sample_rate_hertz=sample_rate_hertz,
        language_code=language_code,
        mime_type=mime,
    )
    if (
        not (transcript or "").strip()
        and getattr(settings, "VOICE_STT_FALLBACK_TO_GOOGLE_ON_EMPTY", True)
        and voice_service.__class__.__name__ == "DeepgramVoiceService"
    ):
        try:
            from backend.services.voice_service import GoogleVoiceService

            g = GoogleVoiceService()
            transcript2 = g.transcribe_audio(
                content,
                sample_rate_hertz=sample_rate_hertz,
                language_code=language_code,
                mime_type=mime,
            )
            if (transcript2 or "").strip():
                logger.info("STT fallback: Deepgram empty, Google succeeded.")
                transcript = transcript2
        except Exception as e:
            logger.warning("STT fallback to Google failed: %s", type(e).__name__)
    if getattr(settings, "VOICE_LOG_TRANSCRIPT_PREVIEW", False):
        preview = (transcript or "").replace("\n", " ").strip()[:120]
        logger.info("Transcript preview len=%d", len(preview))
    return transcript


@router.post(
    "/transcribe",
    summary="Transcribe uploaded audio to text",
    response_description="JSON object with a single `transcript` string.",
)
async def transcribe_audio_endpoint(
    file: Annotated[UploadFile, File()],
    language_code: Annotated[
        str, Query(description="BCP-47 language, e.g. en-IN, hi-IN")
    ] = "en-IN",
    sample_rate_hertz: Annotated[int, Query(ge=8000, le=96000)] = 48000,
):
    """Transcribe uploaded audio (e.g. WebM/Acme from MediaRecorder) via configured STT provider.

    Provider is selected via settings `VOICE_STT_PROVIDER`:
    - google (default): Google Cloud Speech-to-Text
    - deepgram: Deepgram STT (paid; supports multilingual detection)
    - sarvam: Sarvam Saaras STT (REST)
    - soniox: Soniox STT (REST)
    """
    try:
        max_bytes = int(getattr(settings, "VOICE_MAX_UPLOAD_BYTES", 2 * 1024 * 1024) or (2 * 1024 * 1024))
        # Read with a hard cap to prevent runaway recordings from incurring STT costs.
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=_HTTP_413,
                detail=f"Audio too large. Max upload is {max_bytes} bytes.",
            )
        min_bytes = int(getattr(settings, "VOICE_MIN_UPLOAD_BYTES", 32) or 32)
        if len(content) < min_bytes:
            raise HTTPException(
                status_code=_HTTP_422,
                detail=(
                    f"Audio payload too small or empty (minimum {min_bytes} bytes). "
                    "Send a valid recording in a supported format (e.g. WebM/Acme, WAV)."
                ),
            )
        _fn = file.filename or ""
        logger.info(
            "Transcribe request",
            extra={
                "filename_len": len(_fn),
                "size": len(content),
                "language_code_len": len(language_code),
            },
        )

        transcript = _transcribe_with_fallback(content, file, language_code, sample_rate_hertz)
        return {"transcript": transcript}
    except RuntimeError as e:
        logger.error("Voice STT not configured: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        ) from e
    except HTTPException:
        # Preserve explicit HTTP errors (e.g. upload too large) instead of wrapping into 500.
        raise
    except Exception as e:
        error_trace = traceback.format_exc()
        logger.error("Transcription failed: %s", e)
        logger.error(error_trace)
        # Bad/corrupt/unsupported audio should not surface as 500 (client error).
        raise HTTPException(
            status_code=_HTTP_422,
            detail=(
                "Unable to transcribe the uploaded audio. "
                "The file may be corrupt, not a supported codec, or not a valid recording."
            ),
        ) from e
