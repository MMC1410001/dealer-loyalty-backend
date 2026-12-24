"""FastAPI application entry: routers, CORS, rate limiting, optional JWT protection, lifespan warm-up.

**Routers** (see ``backend/routers/``): ``auth``, ``chat``, ``voice``, ``feedback``.

**Middleware order** (outermost last registered): CORS → rate limit → slash normalization → JWT
(see inline comments in this file).

**OpenAPI / docs**: ``GET /docs`` (Swagger UI), ``GET /redoc``, ``GET /openapi.json``.
"""

import logging
import os
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.base import BaseHTTPMiddleware

from backend.routers import auth, chat, feedback, voice

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

API_TITLE = "Acme Paints Product Assistant API"
API_VERSION = "1.0.0"

# Shown at top of Swagger UI / OpenAPI — aimed at QA, integrators, and new developers.
API_DESCRIPTION = """
## Overview
HTTP API for the Acme Paints product assistant: phone OTP login, RAG chat (sync and SSE stream),
chat sessions, speech-to-text upload, and per-message feedback.

## Authentication (Bearer JWT)
When the server sets **`API_JWT_SECRET`** and **`API_REQUIRE_JWT=true`**, these prefixes require the header
**`Authorization: Bearer`** followed by the `access_token` string from verify-otp: `/api/chat`, `/api/voice`, `/api/feedback`.

- Obtain **`access_token`** from **`POST /api/auth/verify-otp`** (field is omitted if JWT is not configured).
- **`/api/auth/*`**, **`/health`**, **`/`**, **`/info`**, and OpenAPI paths are not JWT-gated.
- If JWT is required but the server has no secret, protected routes return **503** with a configuration message.

When JWT is optional but a valid Bearer token is sent, **`user_id` / `persona` from the token override**
query/body on chat session routes (see router docstrings).

## Typical client flow
1. **`POST /api/auth/request-otp`** with a whitelisted 10-digit phone.
2. **`POST /api/auth/verify-otp`** with phone + 6-digit OTP → store **`user_id`**, **`session_id`**, and **`access_token`** if present.
3. **`POST /api/chat/query`** or **`/api/chat/query/stream`** with JSON body; add Bearer header when enforced.
4. Optional: **`POST /api/voice/transcribe`** (multipart file), **`POST /api/feedback/{message_id}`**.

## QA — common HTTP status codes
| Code | Where | Meaning |
|------|--------|---------|
| **400** | Feedback | Invalid `rating` value |
| **401** | Auth / JWT | Bad OTP; missing or invalid Bearer when JWT required |
| **403** | Auth | Phone not whitelisted, inactive account, or OTP request throttled |
| **404** | Chat sessions | Unknown `session_id` |
| **413** | Voice | Audio larger than `VOICE_MAX_UPLOAD_BYTES` |
| **422** | Voice / Pydantic | Unprocessable audio or request validation failure |
| **429** | Global | Rate limit (`ENABLE_RATE_LIMIT=true`) |
| **500** | Any | Unexpected server error (generic message to client) |
| **503** | Voice / JWT | STT not configured; or JWT enforcement misconfigured |

## Configuration pointers
- **CORS**: `CORS_ORIGINS` (JSON array in env). Use explicit origins in production.
- **Rate limit**: `ENABLE_RATE_LIMIT`, `DEFAULT_RATE_LIMIT`.
- **Pipeline**: `GET /info` returns whether **router+composer** or **legacy** flow is active.
"""

OPENAPI_TAGS_METADATA = [
    {
        "name": "meta",
        "description": "Service metadata: root banner, health probe, pipeline info. No authentication required.",
    },
    {
        "name": "auth",
        "description": (
            "Phone-based OTP login. Persona and display name come from MongoDB `whitelisted_users`. "
            "After `verify-otp`, persist `user_id` and optional `access_token` for subsequent API calls."
        ),
    },
    {
        "name": "chat",
        "description": (
            "Product Q&A (`/query`, `/query/stream`) and session CRUD. "
            "Use `session_id` from the body for threaded follow-ups. "
            "When a JWT is present, effective user/persona may be taken from the token (see app description)."
        ),
    },
    {
        "name": "voice",
        "description": (
            "Speech-to-text: upload audio (e.g. WebM from `MediaRecorder`). "
            "Provider is `VOICE_STT_PROVIDER` (google, deepgram, sarvam, soniox). "
            "Expect **422** for corrupt/too-small audio, **503** if STT is not configured."
        ),
    },
    {
        "name": "feedback",
        "description": (
            "Submit helpful / not_helpful for an assistant turn. "
            "`message_id` is the identifier returned on chat responses (assistant message)."
        ),
    },
]


class NormalizeRepeatedSlashesMiddleware(BaseHTTPMiddleware):
    """Collapse duplicate slashes in the URL path (e.g. ``//api/chat/query`` → ``/api/chat/query``).

    Prevents 404s when a client concatenates base URL and path with an extra slash. Runs inside CORS
    and rate limiting; does not change query strings.
    """

    async def dispatch(self, request, call_next):
        path = request.scope.get("path", "")
        if "//" in path:
            request.scope["path"] = re.sub(r"/{2,}", "/", path)
        return await call_next(request)


def _warmup_router_composer_pipeline() -> None:
    """Pre-warm router + composer + RAG + LLM (best-effort)."""
    try:
        from backend.app.router import route
        from backend.app.answer.composer import compose
        from backend.app.memory import ConversationState

        state = ConversationState()
        _, resolved = route("what is the warranty for calista", state)
        compose(resolved, state)
        logger.info("Router+composer pipeline warmed up (catalog, JSON, RAG)")
    except Exception as e:
        logger.warning("Router+composer warm-up failed (first request may be slower): %s", e)
    try:
        from backend.app.kb.rag_retriever import get_rag_retriever

        rag = get_rag_retriever()
        rag.retrieve("warranty calista", intent="WARRANTY", top_k=2)
        logger.info("RAG embeddings warmed up")
    except Exception as e:
        logger.debug("RAG warm-up skipped: %s", e)
    try:
        from backend.app.kb.collection_shade_master import warm_collection_shade_index

        warm_collection_shade_index()
    except Exception as e:
        logger.debug("Collection Shade Master warm-up skipped: %s", e)
    try:
        from backend.src.generation.llm_service import get_llm_service

        get_llm_service()
        logger.info("LLM service warmed up")
    except Exception as e:
        logger.debug("LLM warm-up skipped: %s", e)


def _warmup_legacy_classifier() -> None:
    """Pre-warm hybrid classifier (best-effort)."""
    try:
        from backend.src.retrieval.hybrid_classifier import get_hybrid_classifier

        clf = get_hybrid_classifier()
        clf.classify("what is the warranty for calista")
        logger.info("Classifier and semantic router warmed up")
    except Exception as e:
        logger.warning("Classifier warm-up failed (first request may be slower): %s", e)


def _shutdown_app_resources() -> None:
    try:
        from backend.app.executors import shutdown_executors

        shutdown_executors(wait=True)
        logger.info("Chat thread pools shut down")
    except Exception as e:
        logger.warning("Executor shutdown skipped: %s", e)
    logger.info("App shutdown")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm the active pipeline so first user request is fast."""
    from backend.src.config.langsmith_tracing import apply_langsmith_env

    apply_langsmith_env()

    from backend.src.config.settings import settings as app_settings

    if getattr(app_settings, "USE_ROUTER_COMPOSER", True):
        _warmup_router_composer_pipeline()
    else:
        _warmup_legacy_classifier()
    yield
    _shutdown_app_resources()


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    openapi_tags=OPENAPI_TAGS_METADATA,
)

from backend.middleware.api_jwt import ApiJwtAuthMiddleware
from backend.middleware.cors_strict import StrictCorsMiddleware
from backend.middleware.rate_limit import RateLimitMiddleware
from backend.middleware.response_hardening import ResponseHardeningMiddleware
from backend.middleware.security_headers import SecurityHeadersMiddleware

from backend.src.config.settings import settings as app_settings

# Starlette runs last-registered middleware first. Register CORS last so it is outermost
# (handles preflight and adds headers for all responses, including errors from inner layers).
app.add_middleware(ApiJwtAuthMiddleware)
app.add_middleware(NormalizeRepeatedSlashesMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(ResponseHardeningMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(StrictCorsMiddleware)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(feedback.router)
app.include_router(voice.router)


@app.get("/", summary="Service banner", tags=["meta"])
async def root():
    """Minimal JSON with API title, version, and running status. Suitable for smoke checks."""
    return {
        "message": API_TITLE,
        "version": API_VERSION,
        "status": "running",
    }


@app.get("/health", summary="Liveness probe", tags=["meta"])
async def health():
    """Kubernetes/load-balancer style liveness. Does not verify MongoDB, STT, or LLM backends."""
    return {"status": "healthy"}


@app.get("/info", summary="Pipeline and version info", tags=["meta"])
async def info():
    """Return which answer pipeline is active (**router_composer** vs **legacy_agent**) and a short description.

    Use this after deploys to confirm `USE_ROUTER_COMPOSER` and related behavior without sending a chat query.
    """
    from backend.src.config.settings import settings as app_settings
    use_router_composer = getattr(app_settings, "USE_ROUTER_COMPOSER", True)
    return {
        "message": API_TITLE,
        "version": API_VERSION,
        "pipeline": "router_composer" if use_router_composer else "legacy_agent",
        "description": "router+composer (catalog, JSON, RAG)" if use_router_composer else "LangGraph agent + hybrid classifier",
    }


if __name__ == "__main__":
    import uvicorn

    # Default bind loopback; set UVICORN_HOST=0.0.0.0 in containers when you must listen on all interfaces.
    uvicorn.run(
        app,
        host=os.environ.get("UVICORN_HOST", "127.0.0.1"),
        port=int(os.environ.get("UVICORN_PORT", "8000")),
    )
