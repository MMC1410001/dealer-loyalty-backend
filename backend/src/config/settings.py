"""Configuration settings for Acme Paints Product Bot.

All constants, thresholds, and configuration values are centralized here.
AI agents MUST use these constants instead of hardcoding values.
"""

import json
import logging
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Literal, Optional

from dotenv import load_dotenv


# Load environment variables: backend/.env first, then project root .env (so root .env is read)
_load_env_dir = Path(__file__).resolve().parent.parent.parent  # backend/
load_dotenv(_load_env_dir / ".env")
load_dotenv(_load_env_dir.parent / ".env")  # project root .env

_BACKEND_ROOT = _load_env_dir
_REPO_ROOT = _load_env_dir.parent


def _pem_looks_complete(pem: str) -> bool:
    text = (pem or "").strip()
    return bool(text) and "BEGIN" in text and "END" in text


def _read_pem_file(path: Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _resolve_jwt_pem(
    env_pem: str,
    env_path: str,
    default_path: Path,
    *,
    backend_root: Path,
    repo_root: Path,
) -> str:
    """Load a PEM from env, optional file path, or default secrets file.

    Multiline PEM values in ``.env`` are truncated by python-dotenv (only the first line
    is kept). Prefer ``API_JWT_*_KEY_PATH`` or ``backend/secrets/jwt_*.pem`` defaults.
    """
    if _pem_looks_complete(env_pem):
        return env_pem.strip()
    candidates: List[Path] = []
    raw_path = (env_path or "").strip()
    if raw_path:
        p = Path(raw_path)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend([backend_root / p, repo_root / p, backend_root / p.name])
    candidates.append(default_path)
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        loaded = _read_pem_file(resolved)
        if _pem_looks_complete(loaded):
            if not _pem_looks_complete(env_pem):
                logging.getLogger(__name__).info("Loaded JWT key from %s", resolved)
            return loaded
    return (env_pem or "").strip()


def _parse_cors_origins_env(raw: Optional[str], *, allow_all: bool) -> List[str]:
    """Return CORS origin allowlist from env JSON. Never defaults to reflective ``*`` with credentials."""
    if allow_all:
        return ["*"]
    if not raw or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
            return [str(x).strip() for x in parsed if str(x).strip()]
        logging.getLogger(__name__).warning(
            "CORS_ORIGINS must be a JSON array of strings; using empty allowlist"
        )
    except (json.JSONDecodeError, TypeError):
        logging.getLogger(__name__).warning(
            "Invalid CORS_ORIGINS JSON; using empty allowlist"
        )
    return []


# Apply DNS Patch for Qdrant Cloud (Fixes local DNS blocking issue)
try:
    from backend.src.config.dns_patch import apply_patch
    apply_patch()
except ImportError:
    pass


@dataclass
class Settings:
    """Application settings and constants."""

    # Project paths
    PROJECT_ROOT: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )
    DATA_DIR: Path = field(default_factory=lambda: Path("data"))
    PDF_DIR: Path = field(default_factory=lambda: Path("data/pdfs"))
    QDRANT_PATH: Path = field(default_factory=lambda: Path("data/qdrant_db"))
    LOGS_DIR: Path = field(default_factory=lambda: Path("logs"))

    # API Configuration
    GOOGLE_API_KEY: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", "")
    )
    # Google Cloud Speech-to-Text service account JSON (path). Falls back to GOOGLE_APPLICATION_CREDENTIALS, then backend/credentials/…
    GOOGLE_STT_CREDENTIALS_PATH: str = field(
        default_factory=lambda: os.getenv("GOOGLE_STT_CREDENTIALS_PATH", "").strip()
    )
    # Google Cloud Speech-to-Text tuning (see voice_service + Cloud STT pricing docs)
    STT_RECOGNITION_MODEL: str = field(
        default_factory=lambda: (os.getenv("STT_RECOGNITION_MODEL", "latest_short") or "latest_short").strip()
    )
    STT_USE_ENHANCED: bool = field(
        default_factory=lambda: os.getenv("STT_USE_ENHANCED", "false").lower() in ("1", "true", "yes")
    )
    STT_ENABLE_SPEECH_CONTEXTS: bool = field(
        default_factory=lambda: os.getenv("STT_ENABLE_SPEECH_CONTEXTS", "true").lower() in ("1", "true", "yes")
    )
    STT_SPEECH_CONTEXT_BOOST: float = field(
        default_factory=lambda: float(os.getenv("STT_SPEECH_CONTEXT_BOOST", "15") or "15")
    )
    STT_PHRASE_HINTS_EXTRA: str = field(
        default_factory=lambda: os.getenv("STT_PHRASE_HINTS_EXTRA", "").strip()
    )
    STT_VOICE_SEARCH_METADATA: bool = field(
        default_factory=lambda: os.getenv("STT_VOICE_SEARCH_METADATA", "true").lower() in ("1", "true", "yes")
    )
    # Post-process every STT transcript (all providers) using catalog sub-brands / fuzzy fixes.
    STT_TRANSCRIPT_NORMALIZE: bool = field(
        default_factory=lambda: os.getenv("STT_TRANSCRIPT_NORMALIZE", "true").lower() in ("1", "true", "yes")
    )
    # Load display names from product_catalog.json as STT phrase hints (strong product-name accuracy).
    STT_LOAD_PRODUCT_CATALOG_HINTS: bool = field(
        default_factory=lambda: os.getenv("STT_LOAD_PRODUCT_CATALOG_HINTS", "true").lower() in ("1", "true", "yes")
    )
    STT_CATALOG_PHRASES_MAX: int = field(
        default_factory=lambda: int(os.getenv("STT_CATALOG_PHRASES_MAX", "280") or "280")
    )
    STT_CATALOG_PHRASE_MIN_LEN: int = field(
        default_factory=lambda: int(os.getenv("STT_CATALOG_PHRASE_MIN_LEN", "3") or "3")
    )
    STT_CATALOG_PHRASE_MAX_LEN: int = field(
        default_factory=lambda: int(os.getenv("STT_CATALOG_PHRASE_MAX_LEN", "96") or "96")
    )
    STT_CATALOG_SPEECH_CONTEXT_BOOST: float = field(
        default_factory=lambda: float(os.getenv("STT_CATALOG_SPEECH_CONTEXT_BOOST", "18") or "18")
    )
    # Spoken-style phrases from alias_map.json (e.g. "one pure elegance", "calista ever clear").
    STT_INCLUDE_ALIAS_MAP_HINTS: bool = field(
        default_factory=lambda: os.getenv("STT_INCLUDE_ALIAS_MAP_HINTS", "true").lower() in ("1", "true", "yes")
    )
    STT_ALIAS_HINTS_MAX: int = field(
        default_factory=lambda: int(os.getenv("STT_ALIAS_HINTS_MAX", "240") or "240")
    )
    # Enable multilingual hints for Google STT by sending alternative_language_codes.
    # Useful for Hinglish where user mixes Hindi + English in one utterance.
    STT_ENABLE_MULTILINGUAL: bool = field(
        default_factory=lambda: os.getenv("STT_ENABLE_MULTILINGUAL", "true").lower() in ("1", "true", "yes")
    )
    # Comma-separated BCP-47 codes to consider as alternatives (e.g. "hi-IN,en-IN").
    # The primary `language_code` is always passed separately; this list is used as fallback candidates.
    STT_ALTERNATIVE_LANGUAGE_CODES: str = field(
        default_factory=lambda: os.getenv("STT_ALTERNATIVE_LANGUAGE_CODES", "hi-IN,en-IN").strip()
    )

    # Speech-to-text provider for /api/voice/transcribe
    # Options:
    # - "google": Google Cloud Speech-to-Text (existing behavior; may be used as the "free/legacy" option)
    # - "deepgram": Deepgram STT (paid; good multilingual coverage via language detection)
    # - "sarvam": Sarvam Saaras STT (REST)
    # - "soniox": Soniox STT (REST)
    VOICE_STT_PROVIDER: str = field(
        default_factory=lambda: (os.getenv("VOICE_STT_PROVIDER", "google") or "google").strip().lower()
    )
    # Deepgram configuration (only used when VOICE_STT_PROVIDER=deepgram)
    DEEPGRAM_API_KEY: str = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", "").strip())
    DEEPGRAM_MODEL: str = field(
        default_factory=lambda: (os.getenv("DEEPGRAM_MODEL", "nova-3") or "nova-3").strip()
    )
    # When true, Deepgram will auto-detect language (multilingual). When false, we pass a language hint derived from language_code.
    DEEPGRAM_DETECT_LANGUAGE: bool = field(
        default_factory=lambda: os.getenv("DEEPGRAM_DETECT_LANGUAGE", "true").lower() in ("1", "true", "yes")
    )
    # Restrict Deepgram language behavior for Hinglish use-cases.
    # If detect_language picks an unexpected language (e.g. de), we retry with a fixed fallback language.
    DEEPGRAM_ALLOWED_LANGUAGES: str = field(
        default_factory=lambda: os.getenv("DEEPGRAM_ALLOWED_LANGUAGES", "hi,en").strip()
    )
    DEEPGRAM_FALLBACK_LANGUAGE: str = field(
        default_factory=lambda: os.getenv("DEEPGRAM_FALLBACK_LANGUAGE", "hi").strip()
    )
    # Improve product/sub-brand recognition without affecting language detection.
    # Deepgram supports keyword boosting like "Acme Paints:2.5".
    DEEPGRAM_ENABLE_KEYWORDS: bool = field(
        default_factory=lambda: os.getenv("DEEPGRAM_ENABLE_KEYWORDS", "true").lower() in ("1", "true", "yes")
    )
    DEEPGRAM_KEYWORDS_MAX: int = field(
        default_factory=lambda: int(os.getenv("DEEPGRAM_KEYWORDS_MAX", "80") or "80")
    )
    DEEPGRAM_KEYWORD_BOOST: float = field(
        default_factory=lambda: float(os.getenv("DEEPGRAM_KEYWORD_BOOST", "2.2") or "2.2")
    )

    # Sarvam Saaras STT configuration (only used when VOICE_STT_PROVIDER=sarvam)
    SARVAM_API_KEY: str = field(default_factory=lambda: os.getenv("SARVAM_API_KEY", "").strip())
    SARVAM_STT_MODEL: str = field(
        default_factory=lambda: (os.getenv("SARVAM_STT_MODEL", "saaras:v2") or "saaras:v2").strip()
    )
    SARVAM_STT_MODE: str = field(
        default_factory=lambda: (os.getenv("SARVAM_STT_MODE", "codemix") or "codemix").strip().lower()
    )
    SARVAM_STT_URL: str = field(
        default_factory=lambda: (os.getenv("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text").strip())
    )

    # Soniox STT configuration (only used when VOICE_STT_PROVIDER=soniox)
    SONIOX_API_KEY: str = field(default_factory=lambda: os.getenv("SONIOX_API_KEY", "").strip())
    SONIOX_STT_MODEL: str = field(
        default_factory=lambda: (os.getenv("SONIOX_STT_MODEL", "stt-rt-preview") or "stt-rt-preview").strip()
    )
    SONIOX_STT_URL: str = field(
        default_factory=lambda: (os.getenv("SONIOX_STT_URL", "https://api.example.com/v1/transcribe").strip())
    )

    # Logging: keep safe defaults (do not log full user transcripts).
    VOICE_LOG_STT_PROVIDER: bool = field(
        default_factory=lambda: os.getenv("VOICE_LOG_STT_PROVIDER", "true").lower() in ("1", "true", "yes")
    )
    VOICE_LOG_TRANSCRIPT_PREVIEW: bool = field(
        default_factory=lambda: os.getenv("VOICE_LOG_TRANSCRIPT_PREVIEW", "false").lower() in ("1", "true", "yes")
    )
    # If Deepgram returns an empty transcript, optionally retry with Google STT (when credentials exist).
    VOICE_STT_FALLBACK_TO_GOOGLE_ON_EMPTY: bool = field(
        default_factory=lambda: os.getenv("VOICE_STT_FALLBACK_TO_GOOGLE_ON_EMPTY", "true").lower()
        in ("1", "true", "yes")
    )

    # Voice upload guardrail: cap audio payload size so "forgot recording" doesn't create runaway STT costs.
    # Default targets ~1 minute of typical WebM/Acme from MediaRecorder; tune per frontend bitrate.
    VOICE_MAX_UPLOAD_BYTES: int = field(
        default_factory=lambda: int(os.getenv("VOICE_MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)) or str(2 * 1024 * 1024))
    )
    # Reject tiny / empty payloads before STT (avoids 500 on garbage bytes; API tests use minimal buffers).
    VOICE_MIN_UPLOAD_BYTES: int = field(
        default_factory=lambda: int(os.getenv("VOICE_MIN_UPLOAD_BYTES", "32") or "32")
    )

    # LLM/Embedding provider: "google" (Gemini), "openai" (OpenAI API), or "azure" (Azure OpenAI)
    LLM_PROVIDER: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "google").lower()
    )
    # Dense embeddings for RAG / Qdrant queries: "google" | "openai" | "azure".
    # Empty = use LLM_PROVIDER (legacy). Set to google when Qdrant was indexed with Gemini but chat uses OpenAI.
    EMBEDDING_PROVIDER: str = field(
        default_factory=lambda: (os.getenv("EMBEDDING_PROVIDER") or "").strip().lower()
    )

    # OpenAI (used when LLM_PROVIDER=openai) - standard api.openai.com
    OPENAI_API_KEY: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    OPENAI_MODEL: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o")
    )
    OPENAI_EMBEDDING_MODEL: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    )

    # Azure OpenAI (used when LLM_PROVIDER=azure)
    # Endpoint e.g. https://YOUR_RESOURCE.openai.azure.com
    AZURE_OPENAI_ENDPOINT: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", "")
    )
    AZURE_OPENAI_API_KEY: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", "")
    )
    # API version for Azure (e.g. 2024-08-01-preview for gpt-4o)
    AZURE_OPENAI_API_VERSION: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    )
    # Deployment names (as created in Azure portal for your model)
    AZURE_OPENAI_CHAT_DEPLOYMENT: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
    )
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
    )

    # Qdrant Configuration
    # Remote: set QDRANT_URL (and QDRANT_API_KEY for cloud). Empty/unset = local embedded DB at QDRANT_PATH.
    # Do not commit deployment endpoints in code; configure via environment.
    QDRANT_URL: str = field(
        default_factory=lambda: (os.getenv("QDRANT_URL") or "").strip()
    )
    QDRANT_API_KEY: str = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY", "")
    )
    QDRANT_COLLECTION_NAME: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "acme_paints_improved_v1.0")
    )
    QDRANT_VECTOR_NAME: str = field(
        default_factory=lambda: os.getenv("QDRANT_VECTOR_NAME", "")
    )
    # Empty = use collection's default (unnamed) vector. Hybrid RAG is skipped when empty (avoids useless embeds on collections without named "dense"/"sparse").
    # For full hybrid collections created with HybridIndexer, set QDRANT_VECTOR_NAME=dense.
    QDRANT_TIMEOUT: int = 120  # Connection timeout in seconds (increased for slow networks)
    # HNSW ef at query time: lower = faster vector search, slightly lower recall. Tune vs Qdrant CPU/RAM.
    QDRANT_HNSW_EF_SEARCH: int = field(
        default_factory=lambda: int(os.getenv("QDRANT_HNSW_EF_SEARCH", "72") or 72)
    )
    EMBEDDING_DIMENSION: int = 3072  # Gemini embedding-001 / Azure text-embedding-3-large both use 3072

    # MongoDB Configuration
    MONGODB_URI: str = field(
        default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    )
    MONGODB_DB: str = field(
        default_factory=lambda: os.getenv("MONGODB_DB", "acme_paints")
    )

    # Redis Configuration
    # REDIS_URL: str = field(
    #     default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    # )
    
    # Rate Limiting (requests per minute)
    ENABLE_RATE_LIMIT: bool = field(
        default_factory=lambda: os.getenv("ENABLE_RATE_LIMIT", "false").lower() == "true"
    )
    DEFAULT_RATE_LIMIT: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_RATE_LIMIT", "60"))
    )
    # OTP verify: strict per-phone limits (VAPT 5.8 — default 5 attempts / 5 minutes).
    OTP_VERIFY_RATE_LIMIT: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_RATE_LIMIT", "5") or "5")
    )
    OTP_VERIFY_RATE_WINDOW_SECONDS: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_RATE_WINDOW_SECONDS", "300") or "300")
    )
    OTP_VERIFY_MAX_FAILURES: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_MAX_FAILURES", "5") or "5")
    )
    OTP_VERIFY_LOCKOUT_MINUTES: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_LOCKOUT_MINUTES", "15") or "15")
    )
    OTP_VERIFY_IP_RATE_LIMIT: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_IP_RATE_LIMIT", "10") or "10")
    )
    OTP_VERIFY_IP_RATE_WINDOW_SECONDS: int = field(
        default_factory=lambda: int(os.getenv("OTP_VERIFY_IP_RATE_WINDOW_SECONDS", "300") or "300")
    )
    OTP_REQUEST_IP_RATE_LIMIT: int = field(
        default_factory=lambda: int(os.getenv("OTP_REQUEST_IP_RATE_LIMIT", "15") or "15")
    )
    OTP_REQUEST_IP_RATE_WINDOW_SECONDS: int = field(
        default_factory=lambda: int(os.getenv("OTP_REQUEST_IP_RATE_WINDOW_SECONDS", "300") or "300")
    )
    OTP_EXPIRE_MINUTES: int = field(
        default_factory=lambda: int(os.getenv("OTP_EXPIRE_MINUTES", "5") or "5")
    )

    @property
    def use_remote_qdrant(self) -> bool:
        """Check if remote Qdrant should be used."""
        return bool(self.QDRANT_URL and self.QDRANT_URL.strip())

    # Chunking Configuration
    CHUNK_SIZE: int = 384  # Tokens (256-384 range per architecture)
    CHUNK_OVERLAP: int = 77  # ~20% overlap

    # Model Configuration (used when LLM_PROVIDER=google)
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    LLM_MODEL: str = "gemini-3-flash-preview"
    SMALLTALK_LLM_MODEL: str = "gemini-2.5-flash"
    LLM_TEMPERATURE: float = 0.1  # Low temperature for factual responses
    # When true, /api/chat/query/stream streams Gemini (or other LangChain chat) output via SSE
    LLM_STREAMING_ENABLED: bool = field(
        default_factory=lambda: os.getenv("LLM_STREAMING_ENABLED", "true").lower() in ("1", "true", "yes")
    )
    # Cap simultaneous in-process LLM calls (all providers). Reduces vendor-side queueing under load.
    LLM_MAX_CONCURRENT_REQUESTS: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_CONCURRENT_REQUESTS", "48") or 48)
    )
    # Main RAG LLM (LLM_PROVIDER=google): cut Gemini internal "thinking" latency vs defaults
    # (Gemini 3: API thinking_level=minimal; Gemini 2.5: thinking_budget=0). Set false to use model defaults.
    LLM_GEMINI_MINIMIZE_THINKING: bool = field(
        default_factory=lambda: os.getenv("LLM_GEMINI_MINIMIZE_THINKING", "true").lower() in ("1", "true", "yes")
    )
    # SDK default bind cap when no per-request override is applied
    LLM_MAX_OUTPUT_TOKENS: int = 8192
    # Tier caps (env-tunable): sized to avoid mid-answer UI truncation while still beating "everything = 8192".
    # LOW = greetings / ultra-short; MED = typical factual; WARRANTY / HIGH = tables & comparisons.
    LLM_MAX_OUTPUT_TOKENS_LOW: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS_LOW", "900"))
    )
    LLM_MAX_OUTPUT_TOKENS_MED: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS_MED", "3072"))
    )
    LLM_MAX_OUTPUT_TOKENS_HIGH: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS_HIGH", "6144"))
    )
    LLM_MAX_OUTPUT_TOKENS_WARRANTY: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS_WARRANTY", "3584"))
    )
    LLM_MAX_OUTPUT_TOKENS_PITCH: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS_PITCH", "4096"))
    )
    # query_type=comparison (esp. Gemini 3 preview): high max_output can inflate "completion" via reasoning; tune down for cost.
    LLM_COMPARISON_MAX_OUTPUT_TOKENS: int = field(
        default_factory=lambda: int(os.getenv("LLM_COMPARISON_MAX_OUTPUT_TOKENS", "3072"))
    )
    LLM_COMPARISON_MAX_OUTPUT_TOKENS_LONG: int = field(
        default_factory=lambda: int(os.getenv("LLM_COMPARISON_MAX_OUTPUT_TOKENS_LONG", "3584"))
    )

    # Context budget: prefer enough signal that answers complete without missing key chunk facts.
    LLM_CONTEXT_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHARS", "6200"))
    )
    LLM_CONTEXT_MAX_CHARS_COMPARISON: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHARS_COMPARISON", "7200"))
    )
    LLM_CONTEXT_MAX_CHUNKS: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHUNKS", "12"))
    )
    LLM_RAG_CHUNK_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("LLM_RAG_CHUNK_MAX_CHARS", "380"))
    )
    LLM_RAG_CHUNK_MAX_CHARS_PIS: int = field(
        default_factory=lambda: int(os.getenv("LLM_RAG_CHUNK_MAX_CHARS_PIS", "2400"))
    )
    # Certification / TDS / MSDS tables (SRI, VOC, etc.) need full rows — default RAG trim is too aggressive.
    LLM_RAG_CHUNK_MAX_CHARS_CERT: int = field(
        default_factory=lambda: int(os.getenv("LLM_RAG_CHUNK_MAX_CHARS_CERT", "4500"))
    )
    # Brochure / non-PIS RAG for INTERNAL_COMPARISON (multi-product tables need more than default 380).
    LLM_RAG_CHUNK_MAX_CHARS_COMPARISON_BROCHURE: int = field(
        default_factory=lambda: int(os.getenv("LLM_RAG_CHUNK_MAX_CHARS_COMPARISON_BROCHURE", "1400"))
    )
    LLM_STRUCTURED_BODY_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("LLM_STRUCTURED_BODY_MAX_CHARS", "4200"))
    )
    # Competitor / flipbook-heavy turns: structured blob is primary; smaller cap cuts prompt tokens.
    LLM_STRUCTURED_BODY_MAX_CHARS_COMPETITOR: int = field(
        default_factory=lambda: int(os.getenv("LLM_STRUCTURED_BODY_MAX_CHARS_COMPETITOR", "2600"))
    )
    # Merged memory + recent-turn digest injected into the LLM; tail is kept when over budget.
    SESSION_CONTEXT_SUMMARY_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_CONTEXT_SUMMARY_MAX_CHARS", "2500"))
    )
    # Sliding window: max Q&A pairs loaded from Mongo for context paths (routing digest, LLM history).
    # Full thread remains in DB; archive_session still loads all pairs when archiving.
    SESSION_CONTEXT_DB_MAX_PAIRS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_CONTEXT_DB_MAX_PAIRS", "32"))
    )
    # Recent-turn text digest merged into ConversationState.context_summary (agent_service).
    SESSION_RECENT_SUMMARY_MAX_TURNS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_RECENT_SUMMARY_MAX_TURNS", "5"))
    )
    SESSION_RECENT_SUMMARY_Q_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_RECENT_SUMMARY_Q_CHARS", "300"))
    )
    SESSION_RECENT_SUMMARY_A_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_RECENT_SUMMARY_A_CHARS", "350"))
    )
    # Optional GET /sessions/{id}/messages cap (0 = return full thread, same as before).
    SESSION_API_MESSAGES_MAX_PAIRS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_API_MESSAGES_MAX_PAIRS", "0"))
    )
    # Memory summarizer: verbatim turn length and stored summary injected into prompts.
    SESSION_VERBATIM_MESSAGE_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_VERBATIM_MESSAGE_MAX_CHARS", "320"))
    )
    SESSION_MEMORY_SUMMARY_IN_PROMPT_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_MEMORY_SUMMARY_IN_PROMPT_MAX_CHARS", "1400"))
    )
    SUMMARIZATION_PROMPT_MAX_TURNS: int = field(
        default_factory=lambda: int(os.getenv("SUMMARIZATION_PROMPT_MAX_TURNS", "8"))
    )
    SUMMARIZATION_TURN_MESSAGE_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("SUMMARIZATION_TURN_MESSAGE_MAX_CHARS", "420"))
    )
    # Injected "Recent:" block in RAG generation prompts (user+assistant lines).
    LLM_CONVERSATION_HISTORY_MAX_MESSAGES: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONVERSATION_HISTORY_MAX_MESSAGES", "6"))
    )
    LLM_CONVERSATION_HISTORY_MAX_MSG_CHARS: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONVERSATION_HISTORY_MAX_MSG_CHARS", "200"))
    )
    # Q&A pairs loaded for final LLM pre-generation history (each pair = user + assistant).
    SESSION_LLM_HISTORY_MAX_TURNS: int = field(
        default_factory=lambda: int(os.getenv("SESSION_LLM_HISTORY_MAX_TURNS", "3"))
    )
    # Intent-aware LLM context (RAG chunks passed to final generation): trim noisy RAG for JSON-heavy intents.
    LLM_CONTEXT_MAX_CHUNKS_PRICING: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHUNKS_PRICING", "4"))
    )
    LLM_CONTEXT_MAX_CHUNKS_WARRANTY: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHUNKS_WARRANTY", "14"))
    )
    LLM_CONTEXT_MAX_CHUNKS_CERTIFICATION: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHUNKS_CERTIFICATION", "14"))
    )
    # INTERNAL_COMPARISON / WARRANTY_COMPARISON (non-flipbook): cap RAG chunks into the final LLM to control cost.
    LLM_CONTEXT_MAX_CHUNKS_COMPARISON: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_MAX_CHUNKS_COMPARISON", "8"))
    )

    # When true, return composer markdown tables directly (no LLM). Default false so JSON/SQL rows are
    # rewritten into conversational answers; set true only for latency/cost experiments.
    COMPOSER_SHORTCIRCUIT_LLM: bool = field(
        default_factory=lambda: os.getenv("COMPOSER_SHORTCIRCUIT_LLM", "false").lower()
        in ("1", "true", "yes")
    )
    # In-process repeat-query cache (same persona + query + product ids + single intent). Multi-worker: each process has its own cache.
    RESPONSE_CACHE_ENABLED: bool = field(
        default_factory=lambda: os.getenv("RESPONSE_CACHE_ENABLED", "true").lower()
        in ("1", "true", "yes")
    )
    RESPONSE_CACHE_MAX_ENTRIES: int = field(
        default_factory=lambda: int(os.getenv("RESPONSE_CACHE_MAX_ENTRIES", "512"))
    )
    RESPONSE_CACHE_TTL_SECONDS: float = field(
        default_factory=lambda: float(os.getenv("RESPONSE_CACHE_TTL_SECONDS", "180"))
    )
    # In-process query embedding cache (exact stripped query + model id). Cuts duplicate Gemini embedding calls under load.
    EMBEDDING_QUERY_CACHE_ENABLED: bool = field(
        default_factory=lambda: os.getenv("EMBEDDING_QUERY_CACHE_ENABLED", "true").lower()
        in ("1", "true", "yes")
    )
    EMBEDDING_QUERY_CACHE_MAX_ENTRIES: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_QUERY_CACHE_MAX_ENTRIES", "4096"))
    )
    EMBEDDING_QUERY_CACHE_TTL_SECONDS: float = field(
        default_factory=lambda: float(os.getenv("EMBEDDING_QUERY_CACHE_TTL_SECONDS", "300"))
    )
    # Reserved: second LLM pass to compress RAG before main generation (extra latency/cost; not implemented).
    LLM_COMPRESS_CONTEXT_ENABLED: bool = field(
        default_factory=lambda: os.getenv("LLM_COMPRESS_CONTEXT_ENABLED", "false").lower()
        in ("1", "true", "yes")
    )
    # When false (default): skip legacy markdown "fixup" that can split prose on hyphens / merge headings oddly.
    LLM_AGGRESSIVE_MARKDOWN_FIXUP: bool = field(
        default_factory=lambda: os.getenv("LLM_AGGRESSIVE_MARKDOWN_FIXUP", "false").lower()
        in ("1", "true", "yes")
    )
    # Optional JSON object merged into AzureChatOpenAI model_kwargs (e.g. preview cache controls). Validate against your API version.
    AZURE_OPENAI_MODEL_KWARGS_JSON: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_MODEL_KWARGS_JSON", "").strip()
    )

    # Confidence Thresholds (CRITICAL — tune via settings / env in one place, do not scatter literals)
    # Note: 0.60 threshold works better with Gemini embeddings which tend to have
    # lower similarity scores than other embedding models. Lowered from 0.65 to 0.60
    # because valid data was being rejected at 63% confidence.
    RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.60
    RETRIEVAL_CONFIDENCE_THRESHOLD_COMPETITOR: float = 0.50
    LLM_CONFIDENCE_THRESHOLD: float = 0.8
    COMBINED_CONFIDENCE_HIGH: float = 0.8
    COMBINED_CONFIDENCE_LOW: float = 0.60  # Lowered from 0.65 to match RETRIEVAL_CONFIDENCE_THRESHOLD

    # Retrieval Configuration
    TOP_K_RESULTS: int = 10
    # FlashRank: max chunks scored before intent/filename boosts; lower = faster CPU, small recall risk.
    RERANK_CANDIDATE_POOL_MAX: int = field(
        default_factory=lambda: int(os.getenv("RERANK_CANDIDATE_POOL_MAX", "36") or 36)
    )
    # Truncate chunk text in reranker input (cross-encoder is dominated by early tokens; cuts CPU time).
    RERANK_PASSAGE_MAX_CHARS: int = field(
        default_factory=lambda: max(400, int(os.getenv("RERANK_PASSAGE_MAX_CHARS", "1400") or 1400))
    )
    SEARCH_TYPE: Literal["similarity", "mmr", "hybrid"] = "hybrid"
    # Router RAG (RAGRetriever): use HybridSearch (dense + BM25 + RRF + FlashRank) when the collection supports it.
    # Set RAG_RETRIEVER_USE_HYBRID=false to force legacy dense-only Qdrant query (e.g. collections without sparse vectors).
    RAG_RETRIEVER_USE_HYBRID: bool = field(
        default_factory=lambda: os.getenv("RAG_RETRIEVER_USE_HYBRID", "true").lower()
        in ("1", "true", "yes")
    )
    # Advisory / scenario questions: retrieve brochure overview first, then PIS/warranty for product IDs seen in top brochure hits.
    ENABLE_BROCHURE_FIRST_ADVISORY: bool = field(
        default_factory=lambda: os.getenv("ENABLE_BROCHURE_FIRST_ADVISORY", "true").lower()
        in ("1", "true", "yes")
    )

    # OCR Configuration
    OCR_CONFIDENCE_THRESHOLD: float = 0.6  # Minimum confidence for OCR text

    # Retry Configuration (for external APIs)
    MAX_RETRIES: int = 3
    RETRY_MIN_WAIT: int = 2  # seconds
    RETRY_MAX_WAIT: int = 8  # seconds

    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Access Levels
    ACCESS_LEVEL_PUBLIC: str = "public"
    ACCESS_LEVEL_DEALER_RESTRICTED: str = "dealer_restricted"
    ACCESS_LEVEL_INTERNAL_ONLY: str = "internal_only"

    # Document Types
    DOC_TYPE_TDS: str = "tds"
    DOC_TYPE_MSDS: str = "msds"
    DOC_TYPE_BROCHURE: str = "brochure"
    DOC_TYPE_PRICING: str = "pricing"
    DOC_TYPE_WARRANTY: str = "warranty"
    DOC_TYPE_PIS: str = "pis"  # Product Information Sheet

    # Personas
    PERSONA_DEALER: str = "dealer"
    PERSONA_INTERNAL: str = "internal"

    # Web search (Brave) – when RAG has no info, optionally suggest whitelisted website links
    BRAVE_SEARCH_API_KEY: str = field(
        default_factory=lambda: os.getenv("BRAVE_SEARCH_API_KEY", "")
    )
    # Comma-separated hostnames only (no https://). Default: Acme + Prime + named competitors + wood + waterproofing.
    WEB_SEARCH_DOMAINS: str = field(
        default_factory=lambda: os.getenv(
            "WEB_SEARCH_DOMAINS",
            "acmepaints.com,acmepaintsprime.com,"
            "rivalpaints.com,bergerpaints.com,nerolac.com,jswpaints.in,nipponpaint.co.in,dulux.in,indigopaints.com,"
            "sircapaints.com,icapidilite.com,pidilite.com",
        )
    )
    WEB_SEARCH_MAX_RESULTS: int = field(
        default_factory=lambda: int(os.getenv("WEB_SEARCH_MAX_RESULTS", "8"))
    )
    # One Brave `q` uses (site:… OR …); cap roots so query stays within BRAVE_WEB_SEARCH_MAX_QUERY_CHARS.
    WEB_SEARCH_DOMAIN_CAP: int = field(
        default_factory=lambda: int(os.getenv("WEB_SEARCH_DOMAIN_CAP", "16"))
    )
    BRAVE_WEB_SEARCH_MAX_QUERY_CHARS: int = field(
        default_factory=lambda: int(os.getenv("BRAVE_WEB_SEARCH_MAX_QUERY_CHARS", "450"))
    )
    WEB_SEARCH_SNIPPET_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("WEB_SEARCH_SNIPPET_MAX_CHARS", "480"))
    )
    # auto (default): Brave web fallback searches only acmepaints.com / acmepaintsprime.com unless the query
    # clearly asks about competitors, equivalents, or wood/waterproofing allowlist sites. always = legacy
    # full WEB_SEARCH_DOMAINS. never = Acme/Prime only.
    WEB_SEARCH_NON_ACME_ALLOWLIST: str = field(
        default_factory=lambda: (os.getenv("WEB_SEARCH_NON_ACME_ALLOWLIST", "auto") or "auto").strip().lower()
    )
    # Extra Brave call on router+composer COMPETITOR_COMPARISON: pull allowlisted competitor-site snippets
    # to supplement flipbook/mapping (fills gaps vs competitor claims).
    WEB_SEARCH_SUPPLEMENT_COMPETITOR_COMPARISON: bool = field(
        default_factory=lambda: os.getenv("WEB_SEARCH_SUPPLEMENT_COMPETITOR_COMPARISON", "true").strip().lower()
        in ("1", "true", "yes", "on")
    )
    WEB_SEARCH_COMPETITOR_SUPPLEMENT_MAX_RESULTS: int = field(
        default_factory=lambda: int(os.getenv("WEB_SEARCH_COMPETITOR_SUPPLEMENT_MAX_RESULTS", "6"))
    )
    # Freshness filter for competitor supplement queries (pd/pw/pm/py or date range).
    WEB_SEARCH_FRESHNESS_COMPETITOR: str = field(
        default_factory=lambda: (os.getenv("WEB_SEARCH_FRESHNESS_COMPETITOR", "pm") or "pm").strip()
    )
    WEB_SEARCH_SUPPLEMENT_MAX_CHARS: int = field(
        default_factory=lambda: int(os.getenv("WEB_SEARCH_SUPPLEMENT_MAX_CHARS", "4000"))
    )
    # Link shown when RAG has no answer but a product was detected (product information sheet / paint products)
    PRODUCT_INFO_BASE_URL: str = field(
        default_factory=lambda: os.getenv("PRODUCT_INFO_BASE_URL", "https://api.example.com/architects-and-interior-designers/tools-and-resources/product-information-sheet")
    )
    # Link shown when we find no relevant answer (optional; if set, included in fallback message)
    ACME_FLEX_URL: str = field(
        default_factory=lambda: os.getenv("ACME_FLEX_URL", "https://api.example.com/")
    )
    ACMEPAINTS_WEBSITE_URL: str = field(
        default_factory=lambda: os.getenv("ACMEPAINTS_WEBSITE_URL", "https://api.example.com")
    )
    # More specific than homepage for shade cards / colour tools (used in fallback helper sections).
    ACME_SHADES_TOOLS_URL: str = field(
        default_factory=lambda: os.getenv(
            "ACME_SHADES_TOOLS_URL",
            "https://api.example.com/colour-catalogue",
        ).strip()
    )
    PRIME_WEBSITE_URL: str = field(
        default_factory=lambda: os.getenv("PRIME_WEBSITE_URL", "https://api.example.com")
    )
    WARRANTY_PORTAL_URL: str = field(
        default_factory=lambda: os.getenv("WARRANTY_PORTAL_URL", "https://api.example.com/warranty").strip()
    )

    # CORS Origins (JSON array in env, e.g. ["https://api.example.com"])
    CORS_ORIGINS: list[str] = field(default_factory=list)  # filled in __post_init__
    # Dev-only: allow any origin (never enable in production with credentials).
    CORS_ALLOW_ALL: bool = field(
        default_factory=lambda: os.getenv("CORS_ALLOW_ALL", "false").lower() in ("1", "true", "yes")
    )

    # API Bearer JWT (issued on /api/auth/verify-otp when secret is set; enforced when API_REQUIRE_JWT=true).
    # Production MUST use asymmetric signing (RS256/ES256). HS256 is allowed only for local/dev fallback.
    API_JWT_SECRET: str = field(
        default_factory=lambda: (os.getenv("API_JWT_SECRET", "") or "").strip()
    )
    API_JWT_ALGORITHM: str = field(
        default_factory=lambda: (os.getenv("API_JWT_ALGORITHM", "RS256") or "RS256").strip().upper()
    )
    # PEM keys for RS256/ES256. For RS256, PRIVATE signs, PUBLIC verifies.
    API_JWT_PRIVATE_KEY_PEM: str = field(
        default_factory=lambda: (os.getenv("API_JWT_PRIVATE_KEY_PEM", "") or "").strip()
    )
    API_JWT_PUBLIC_KEY_PEM: str = field(
        default_factory=lambda: (os.getenv("API_JWT_PUBLIC_KEY_PEM", "") or "").strip()
    )
    API_JWT_PRIVATE_KEY_PATH: str = field(
        default_factory=lambda: (os.getenv("API_JWT_PRIVATE_KEY_PATH", "") or "").strip()
    )
    API_JWT_PUBLIC_KEY_PATH: str = field(
        default_factory=lambda: (os.getenv("API_JWT_PUBLIC_KEY_PATH", "") or "").strip()
    )
    API_JWT_ALLOW_HS256: bool = field(
        default_factory=lambda: os.getenv("API_JWT_ALLOW_HS256", "false").lower() in ("1", "true", "yes")
    )
    API_REQUIRE_JWT: bool = field(
        default_factory=lambda: os.getenv("API_REQUIRE_JWT", "false").lower() in ("1", "true", "yes")
    )
    API_JWT_EXPIRE_MINUTES: int = field(
        default_factory=lambda: int(os.getenv("API_JWT_EXPIRE_MINUTES", "30") or "30")
    )
    API_JWT_AUDIENCE: str = field(
        default_factory=lambda: (os.getenv("API_JWT_AUDIENCE", "acme-paints-api") or "acme-paints-api").strip()
    )
    # How many simultaneous device logins share valid JWTs (desktop + mobile, etc.).
    MAX_CONCURRENT_AUTH_SESSIONS: int = field(
        default_factory=lambda: max(1, int(os.getenv("MAX_CONCURRENT_AUTH_SESSIONS", "3") or "3"))
    )
    # When true, verify-otp returns only {ok: true} (+ cookie); profile via GET /api/auth/me.
    API_AUTH_MINIMAL_LOGIN_RESPONSE: bool = field(
        default_factory=lambda: os.getenv("API_AUTH_MINIMAL_LOGIN_RESPONSE", "true").lower() in ("1", "true", "yes")
    )
    # HttpOnly cookie delivery (recommended): token not exposed to JS unless API_AUTH_RETURN_TOKEN_IN_BODY=true.
    API_AUTH_USE_HTTPONLY_COOKIE: bool = field(
        default_factory=lambda: os.getenv("API_AUTH_USE_HTTPONLY_COOKIE", "true").lower()
        in ("1", "true", "yes")
    )
    API_AUTH_RETURN_TOKEN_IN_BODY: bool = field(
        default_factory=lambda: os.getenv("API_AUTH_RETURN_TOKEN_IN_BODY", "false").lower()
        in ("1", "true", "yes")
    )
    API_AUTH_COOKIE_NAME: str = field(
        default_factory=lambda: (os.getenv("API_AUTH_COOKIE_NAME", "acme_paints_access") or "acme_paints_access").strip()
    )
    API_AUTH_COOKIE_SECURE: bool = field(
        default_factory=lambda: os.getenv("API_AUTH_COOKIE_SECURE", "true").lower() in ("1", "true", "yes")
    )
    API_REFRESH_TOKEN_COOKIE_NAME: str = field(
        default_factory=lambda: (os.getenv("API_REFRESH_TOKEN_COOKIE_NAME", "acme_paints_refresh") or "acme_paints_refresh").strip()
    )
    API_REFRESH_TOKEN_EXPIRE_DAYS: int = field(
        default_factory=lambda: int(os.getenv("API_REFRESH_TOKEN_EXPIRE_DAYS", "14") or "14")
    )
    # Bind verify-otp to the login_challenge from request-otp (mitigates replay of captured auth responses).
    AUTH_REQUIRE_LOGIN_CHALLENGE: bool = field(
        default_factory=lambda: os.getenv("AUTH_REQUIRE_LOGIN_CHALLENGE", "true").lower() in ("1", "true", "yes")
    )
    API_ENFORCE_RESOURCE_OWNERSHIP: bool = field(
        default_factory=lambda: os.getenv("API_ENFORCE_RESOURCE_OWNERSHIP", "true").lower() in ("1", "true", "yes")
    )
    SECURITY_FRAME_ANCESTORS: str = field(
        default_factory=lambda: (os.getenv("SECURITY_FRAME_ANCESTORS", "none") or "none").strip()
    )
    # When true (required behind nginx/ingress on dev/uat/prod), HSTS and X-Content-Type-Options
    # are set only at the edge — app emits CSP, frame denial, referrer, etc. (VAPT 5.9).
    SECURITY_EDGE_OWNS_TRANSPORT_HEADERS: bool = field(
        default_factory=lambda: os.getenv("SECURITY_EDGE_OWNS_TRANSPORT_HEADERS", "false").lower()
        in ("1", "true", "yes")
    )
    SECURITY_HSTS_ENABLED: bool = field(
        default_factory=lambda: os.getenv("SECURITY_HSTS_ENABLED", "true").lower() in ("1", "true", "yes")
    )
    SECURITY_HSTS_MAX_AGE: int = field(
        default_factory=lambda: int(os.getenv("SECURITY_HSTS_MAX_AGE", "31536000") or "31536000")
    )
    SECURITY_HSTS_INCLUDE_SUBDOMAINS: bool = field(
        default_factory=lambda: os.getenv("SECURITY_HSTS_INCLUDE_SUBDOMAINS", "true").lower()
        in ("1", "true", "yes")
    )
    SECURITY_HSTS_PRELOAD: bool = field(
        default_factory=lambda: os.getenv("SECURITY_HSTS_PRELOAD", "true").lower() in ("1", "true", "yes")
    )
    SECURITY_API_NO_STORE: bool = field(
        default_factory=lambda: os.getenv("SECURITY_API_NO_STORE", "true").lower() in ("1", "true", "yes")
    )
    SECURITY_HEADERS_ENABLED: bool = field(
        default_factory=lambda: os.getenv("SECURITY_HEADERS_ENABLED", "true").lower() in ("1", "true", "yes")
    )
    DISABLE_API_RESPONSE_COMPRESSION: bool = field(
        default_factory=lambda: os.getenv("DISABLE_API_RESPONSE_COMPRESSION", "true").lower()
        in ("1", "true", "yes")
    )

    # MTalkz SMS API Configuration
    MTALKZ_API_KEY: str = field(
        default_factory=lambda: os.getenv("MTALKZ_API_KEY", "")
    )
    MTALKZ_SENDER_ID: str = field(
        default_factory=lambda: os.getenv("MTALKZ_SENDER_ID", "")
    )
    MTALKZ_TEMPLATE_ID: str = field(
        default_factory=lambda: os.getenv("MTALKZ_TEMPLATE_ID", "")
    )
    MTALKZ_API_URL: str = field(
        default_factory=lambda: os.getenv("MTALKZ_API_URL", "https://api.example.com/api-with-templateid")
    )
    # When true: /api/auth/verify-otp accepts AUTH_TEST_OTP_CODES without a prior SMS/DB OTP row (API automation).
    # Uses whitelist profile when the phone is listed; otherwise AUTH_DEV_DEFAULT_* — never enable in production.
    AUTH_ALLOW_TEST_OTP_BYPASS: bool = field(
        default_factory=lambda: os.getenv("AUTH_ALLOW_TEST_OTP_BYPASS", "false").lower() in ("1", "true", "yes")
    )
    # Comma-separated 6-digit OTPs for AUTH_ALLOW_TEST_OTP_BYPASS (default covers common JS test fixtures).
    AUTH_TEST_OTP_CODES: str = field(
        default_factory=lambda: (os.getenv("AUTH_TEST_OTP_CODES", "000000,123456") or "000000,123456").strip()
    )
    # Local/dev only: skip Mongo whitelist check and do not call MTalkz; OTP is logged server-side.
    # Never enable in production.
    AUTH_OTP_DEV_MODE: bool = field(
        default_factory=lambda: os.getenv("AUTH_OTP_DEV_MODE", "false").lower() in ("1", "true", "yes")
    )
    AUTH_DEV_DEFAULT_PERSONA: str = field(
        default_factory=lambda: os.getenv("AUTH_DEV_DEFAULT_PERSONA", "dealer")
    )
    AUTH_DEV_DEFAULT_NAME: str = field(
        default_factory=lambda: os.getenv("AUTH_DEV_DEFAULT_NAME", "Dev User")
    )


    # KB paths (for app/kb modules)
    KB_PRODUCT_CATALOG: str = field(
        default_factory=lambda: os.getenv("KB_PRODUCT_CATALOG", "backend/kb/product_catalog/product_catalog.json")
    )
    KB_ALIAS_MAP: str = field(
        default_factory=lambda: os.getenv("KB_ALIAS_MAP", "backend/kb/product_catalog/alias_map.json")
    )
    KB_JSON_DB: str = field(
        default_factory=lambda: os.getenv("KB_JSON_DB", "backend/kb/json/json_index.sqlite")
    )
    USE_ROUTER_COMPOSER: bool = field(
        default_factory=lambda: os.getenv("USE_ROUTER_COMPOSER", "true").lower() in ("1", "true", "yes")
    )
    # When True, use a small LLM call with conversation history to refine comparison intent (internal vs competitor vs warranty).
    # Optional LLM refinement for ambiguous comparison routing; disable with false to save cost.
    USE_LLM_INTENT_REFINEMENT: bool = field(
        default_factory=lambda: os.getenv("USE_LLM_INTENT_REFINEMENT", "true").lower() in ("1", "true", "yes")
    )

    # LangSmith: traces LangChain LLM calls for evals / parameter tuning. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
    LANGSMITH_TRACING: bool = field(
        default_factory=lambda: os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "false")).lower()
        in ("1", "true", "yes")
    )
    LANGSMITH_API_KEY: str = field(
        default_factory=lambda: os.getenv("LANGSMITH_API_KEY", os.getenv("LANGCHAIN_API_KEY", ""))
    )
    LANGSMITH_PROJECT: str = field(
        default_factory=lambda: os.getenv("LANGSMITH_PROJECT", os.getenv("LANGCHAIN_PROJECT", "acme-paints"))
    )

    # Product image base URL (e.g. GCS bucket). The frontend can display images by
    # concatenating this base with a product_id or SKU that comes from metadata.
    # Example: PRODUCT_IMAGE_BASE_URL="https://storage.googleapis.com/acme-product-chatbot/product-images"
    # → image URL = f"{PRODUCT_IMAGE_BASE_URL.rstrip('/')}/{product_id}".
    PRODUCT_IMAGE_BASE_URL: str = field(
        default_factory=lambda: os.getenv("PRODUCT_IMAGE_BASE_URL", os.getenv("GCS_LINK", "")).rstrip("/")
    )

    def __post_init__(self) -> None:
        """Initialize paths relative to project root."""
        self.CORS_ORIGINS = _parse_cors_origins_env(
            os.getenv("CORS_ORIGINS"),
            allow_all=self.CORS_ALLOW_ALL,
        )
        if self.CORS_ALLOW_ALL:
            logging.getLogger(__name__).warning(
                "CORS_ALLOW_ALL is enabled — do not use in production (credentialed CORS risk)."
            )
        elif self.API_REQUIRE_JWT and not self.CORS_ORIGINS:
            logging.getLogger(__name__).warning(
                "CORS_ORIGINS is empty; browser clients on another origin will not receive CORS headers."
            )

        if self.API_REQUIRE_JWT and not (self.API_JWT_SECRET or "").strip():
            logging.getLogger(__name__).error(
                "API_REQUIRE_JWT is true but API_JWT_SECRET is empty; protected routes will return 503."
            )
        elif (self.API_JWT_SECRET or "").strip() and len((self.API_JWT_SECRET or "").strip()) < 32:
            logging.getLogger(__name__).warning(
                "API_JWT_SECRET is shorter than 32 characters; use at least 256 bits in production."
            )

        self.API_JWT_PRIVATE_KEY_PEM = _resolve_jwt_pem(
            self.API_JWT_PRIVATE_KEY_PEM,
            self.API_JWT_PRIVATE_KEY_PATH,
            self.PROJECT_ROOT / "secrets" / "jwt_private.pem",
            backend_root=_BACKEND_ROOT,
            repo_root=_REPO_ROOT,
        )
        self.API_JWT_PUBLIC_KEY_PEM = _resolve_jwt_pem(
            self.API_JWT_PUBLIC_KEY_PEM,
            self.API_JWT_PUBLIC_KEY_PATH,
            self.PROJECT_ROOT / "secrets" / "jwt_public.pem",
            backend_root=_BACKEND_ROOT,
            repo_root=_REPO_ROOT,
        )
        if self.API_JWT_ALGORITHM in ("RS256", "ES256") and not _pem_looks_complete(
            self.API_JWT_PRIVATE_KEY_PEM
        ):
            logging.getLogger(__name__).error(
                "API_JWT_PRIVATE_KEY_PEM is missing or incomplete for %s; "
                "set API_JWT_PRIVATE_KEY_PATH or place backend/secrets/jwt_private.pem",
                self.API_JWT_ALGORITHM,
            )

        self.DATA_DIR = self.PROJECT_ROOT / self.DATA_DIR
        self.PDF_DIR = self.PROJECT_ROOT / self.PDF_DIR
        self.QDRANT_PATH = self.PROJECT_ROOT / self.QDRANT_PATH
        self.LOGS_DIR = self.PROJECT_ROOT / self.LOGS_DIR

        # Create directories if they don't exist
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.PDF_DIR.mkdir(parents=True, exist_ok=True)
        self.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)


# Singleton instance
settings = Settings()
