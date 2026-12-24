"""Speech-to-text service implementations (Google, Deepgram, Sarvam, Soniox) used by ``backend.routers.voice``.

Factory ``get_voice_service()`` picks the provider from ``VOICE_STT_PROVIDER``. Transcription methods raise
``RuntimeError`` when credentials or env are missing (**503** at HTTP layer). Network/API failures may surface as
generic transcription **422** from the router.
"""

import json
import logging

import os
import threading
from pathlib import Path
from typing import Callable, List, Optional

import requests

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

_DEFAULT_STT_JSON = "acmepaintsai-4c95e11383e2.json"

# Domain phrases (dealer / warranty / competitor) — second SpeechContext, moderate boost.
_DEFAULT_STT_PHRASES: tuple[str, ...] = (
    "Acme Paints",
    "Acme Paints Prime",
    "Acme",
    "warranty",
    "guarantee",
    "DPL",
    "MRP",
    "dealer price",
    "dealer price list",
    "pricing",
    "Ultima",
    "Ultimate",
    "Shield",
    "WeatherCoat",
    "True Look",
    "Prime",
    "Acme",
    "PIS",
    "product information",
    "coverage",
    "dilution",
    "compare",
    "comparison",
    "competitor",
    "Rival Paints",
    "Nerolac",
    "Berger",
    "shades",
    "bases",
    "interior",
    "exterior",
    "rewards",
    "heroes reward",
    "Calista",
    "Allwood",
    "Alldry",
    "Prime",
    "One",
    "Style",
)

_stt_catalog_phrases_lock = threading.Lock()
_stt_catalog_phrases_cache: Optional[List[str]] = None

# Sub-brands that are too ambiguous alone for STT (still used in "Sub + product" combos).
_STT_SKIP_STANDALONE_SUBBRAND: frozenset[str] = frozenset({"one"})


def _resolve_kb_relative_path(rel: str) -> Path:
    """Resolve paths like backend/kb/... relative to repo or backend/ (same rules as product_catalog)."""
    root = settings.PROJECT_ROOT
    raw = (rel or "").strip()
    if not raw:
        return (root / "kb" / "product_catalog" / "alias_map.json").resolve()
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    if raw.replace("\\", "/").startswith("backend/"):
        return (root.parent / raw).resolve()
    return (root / p).resolve()


def _resolve_stt_credentials_path() -> Path | None:
    """Pick first existing credentials file: env GOOGLE_STT_CREDENTIALS_PATH, GOOGLE_APPLICATION_CREDENTIALS, or default under backend/credentials/."""
    candidates: list[Path] = []

    if settings.GOOGLE_STT_CREDENTIALS_PATH:
        p = Path(settings.GOOGLE_STT_CREDENTIALS_PATH).expanduser()
        candidates.append(p if p.is_absolute() else settings.PROJECT_ROOT / p)

    gac = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if gac:
        p = Path(gac).expanduser()
        candidates.append(p if p.is_absolute() else settings.PROJECT_ROOT / p)

    candidates.append(settings.PROJECT_ROOT / "credentials" / _DEFAULT_STT_JSON)

    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _clip_phrase(text: str, max_len: int) -> str:
    t = text.strip()
    if len(t) <= max_len:
        return t
    cut = t[:max_len].rsplit(" ", 1)[0].strip()
    return cut if cut else t[:max_len].strip()


def _phrase_too_generic_for_catalog(phrase: str) -> bool:
    """Skip single generic tokens that are not useful as standalone STT hints."""
    try:
        from backend.app.kb.product_catalog import ALIAS_WORD_BLOCKLIST

        parts = phrase.strip().split()
        if len(parts) == 1 and parts[0].lower() in ALIAS_WORD_BLOCKLIST:
            return True
    except Exception:
        pass
    return False


def _title_product_words(name: str) -> str:
    """Turn catalog ALL-CAPS lines into spoken-style Title Case for phrase hints."""
    parts = (name or "").replace("/", " ").split()
    return " ".join(p[:1].upper() + p[1:].lower() if p else "" for p in parts).strip()


def _sub_plus_product_spoken(sub: str, base_name: str) -> str:
    """e.g. One + PURE ELEGANCE -> 'One Pure Elegance' (how users say it)."""
    sub = (sub or "").strip()
    base = (base_name or "").strip()
    if not sub or not base:
        return ""
    s_low, b_low = sub.casefold(), base.casefold()
    if b_low == s_low or b_low.startswith(s_low + " "):
        return _title_product_words(base)
    sub_spoken = sub[:1].upper() + sub[1:].lower() if len(sub) > 1 else sub.upper()
    body = _title_product_words(base)
    return f"{sub_spoken} {body}".strip()


def _stt_combo_base_usable(base: str) -> bool:
    """Skip SKU-like bases (e.g. 298600) so tier-2 does not fill the phrase budget before real names."""
    t = (base or "").strip()
    if len(t) < 2:
        return False
    return any(ch.isalpha() for ch in t)


def _load_alias_map_phrases(
    seen: set[str],
    push: Callable[[str], bool],
    min_len: int,
    max_len: int,
    max_aliases: int,
) -> None:
    if not getattr(settings, "STT_INCLUDE_ALIAS_MAP_HINTS", True):
        return
    path = _resolve_kb_relative_path(getattr(settings, "KB_ALIAS_MAP", "backend/kb/product_catalog/alias_map.json"))
    if not path.is_file():
        logger.warning("STT: alias map not found at %s", path)
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("STT: could not read alias map: %s", e)
        return
    keys = [k for k in data.keys() if isinstance(k, str)]
    multi = [k for k in keys if " " in k.strip()]
    multi.sort(key=lambda s: (len(s), s.casefold()))
    n = 0
    for k in multi:
        if n >= max_aliases:
            break
        t = _clip_phrase(k.strip(), max_len)
        if len(t) < min_len:
            continue
        if _phrase_too_generic_for_catalog(t):
            continue
        ck = t.casefold()
        if ck in seen:
            continue
        if push(t):
            n += 1
    logger.info("STT: merged %d alias-map phrase hints (max=%d)", n, max_aliases)


def _load_catalog_phrases_once() -> List[str]:
    """Tiered hints so short brands (Calista) and spoken lines (One Pure Elegance) are not evicted.

    1) Unique subBrandName (except ambiguous standalone like ``One``).
    2) Unique ``SubBrand + Product`` spoken combo (covers catalog split fields).
    3) Multi-word keys from ``alias_map.json`` (user phrasing).
    4) Remaining unique baseProductName / product_name, longest-first until ``STT_CATALOG_PHRASES_MAX``.
    """
    try:
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
    except Exception as e:
        logger.warning("STT: could not load product catalog for phrase hints: %s", e)
        return []

    min_len = int(getattr(settings, "STT_CATALOG_PHRASE_MIN_LEN", 3) or 3)
    max_len = int(getattr(settings, "STT_CATALOG_PHRASE_MAX_LEN", 96) or 96)
    budget = int(getattr(settings, "STT_CATALOG_PHRASES_MAX", 280) or 280)
    max_aliases = int(getattr(settings, "STT_ALIAS_HINTS_MAX", 240) or 240)

    ordered: List[str] = []
    seen: set[str] = set()

    def add(phrase: str) -> bool:
        p = _clip_phrase(phrase.strip(), max_len)
        if len(p) < min_len or _phrase_too_generic_for_catalog(p):
            return False
        k = p.casefold()
        if k in seen:
            return False
        seen.add(k)
        ordered.append(p)
        return True

    # --- Tier 1: sub-brands (always keep Calista, Allwood, …) ---
    for _pid, entry in cat._by_id.items():
        sub = (entry.get("subBrandName") or "").strip()
        if not sub or len(sub) < min_len:
            continue
        sub = _clip_phrase(sub, max_len)
        if len(sub.split()) == 1 and sub.casefold() in _STT_SKIP_STANDALONE_SUBBRAND:
            continue
        add(sub)

    # --- Tier 2: spoken "SubBrand + base product" (e.g. One Pure Elegance) ---
    for _pid, entry in cat._by_id.items():
        if len(ordered) >= budget:
            break
        sub = (entry.get("subBrandName") or "").strip()
        base = (entry.get("baseProductName") or "").strip()
        if not sub or not base or not _stt_combo_base_usable(base):
            continue
        combo = _sub_plus_product_spoken(sub, base)
        if combo and len(combo) >= min_len:
            add(combo)

    # --- Tier 3: alias map (natural queries / speech) ---
    _load_alias_map_phrases(seen, add, min_len, max_len, max_aliases)

    # --- Tier 4: remaining product display names (longer names first; fill remaining budget) ---
    remainder: List[str] = []
    for _pid, entry in cat._by_id.items():
        for key in ("baseProductName", "product_name"):
            name = (entry.get(key) or "").strip()
            if not name:
                continue
            name = _clip_phrase(name, max_len)
            if len(name) < min_len or _phrase_too_generic_for_catalog(name):
                continue
            k = name.casefold()
            if k in seen:
                continue
            remainder.append(name)
    remainder.sort(key=len, reverse=True)
    for name in remainder:
        if len(ordered) >= budget:
            break
        add(name)

    out = ordered[:budget]
    logger.info(
        "STT: built %d tiered catalog+alias phrase hints (budget=%d; includes sub-brands + combos + aliases)",
        len(out),
        budget,
    )
    return out


def _get_cached_catalog_phrases() -> List[str]:
    global _stt_catalog_phrases_cache
    if _stt_catalog_phrases_cache is not None:
        return _stt_catalog_phrases_cache
    with _stt_catalog_phrases_lock:
        if _stt_catalog_phrases_cache is not None:
            return _stt_catalog_phrases_cache
        _stt_catalog_phrases_cache = _load_catalog_phrases_once()
        return _stt_catalog_phrases_cache


def invalidate_stt_catalog_phrase_cache() -> None:
    """Call after hot-reloading catalog in long-running processes (optional)."""
    global _stt_catalog_phrases_cache
    with _stt_catalog_phrases_lock:
        _stt_catalog_phrases_cache = None


def _domain_phrase_list() -> List[str]:
    phrases = list(_DEFAULT_STT_PHRASES)
    extra = getattr(settings, "STT_PHRASE_HINTS_EXTRA", "") or ""
    for part in extra.split(","):
        t = part.strip()
        if t and t not in phrases:
            phrases.append(t)
    seen: set[str] = set()
    out: List[str] = []
    for p in phrases:
        key = p.casefold()
        if key in seen or not p.strip():
            continue
        seen.add(key)
        out.append(p.strip())
    return out[:120]


def _short_brand_phrase_list() -> List[str]:
    """Small high-boost list for short sub-brands (e.g. Calista) to avoid common-word substitutions."""
    catalog = _get_cached_catalog_phrases()
    if not catalog:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for p in catalog:
        t = (p or "").strip()
        if not t or " " in t:
            continue
        if len(t) < 3 or len(t) > 14:
            continue
        if not any(ch.isalpha() for ch in t):
            continue
        k = t.casefold()
        if k in seen:
            continue
        seen.add(k)
        out.append(t)
        if len(out) >= 40:
            break
    return out


def _subbrand_variant_phrases(brands: List[str]) -> List[str]:
    """Extra variants for sub-brands that are frequently misrecognized by STT."""
    variants: List[str] = []
    seen: set[str] = set()

    def add(v: str) -> None:
        t = (v or "").strip()
        if not t:
            return
        k = t.casefold()
        if k in seen:
            return
        seen.add(k)
        variants.append(t)

    for b in brands:
        bl = (b or "").strip()
        if not bl:
            continue
        k = bl.casefold()

        # Known pain points: short brand names turning into common words.
        if k == "calista":
            add("Callista")
            add("Kallista")
            add("Kalista")
            add("Collista")
        if k == "alldry":
            add("All dry")
            add("All try")
            add("Old dry")
            add("Al dry")
        if k == "allwood":
            add("All wood")

    return variants[:40]


def _finalize_transcript(transcript: str) -> str:
    """Catalog-aware spelling fixes after any STT provider returns text."""
    raw = (transcript or "").strip()
    if not raw:
        return raw
    try:
        from backend.app.kb.stt_transcript import normalize_voice_transcript

        return normalize_voice_transcript(raw)
    except Exception as e:
        logger.debug("STT transcript normalize skipped: %s", e)
        return raw


def _google_speech_module():
    """Import google.cloud.speech lazily (Deepgram-only deployments shouldn't require it)."""
    from google.cloud import speech  # type: ignore

    return speech


def _build_speech_contexts() -> List[object]:
    """Separate contexts: catalog names (higher boost) + domain/dealer phrases."""
    speech = _google_speech_module()
    contexts: List[speech.SpeechContext] = []

    if getattr(settings, "STT_LOAD_PRODUCT_CATALOG_HINTS", True):
        catalog = _get_cached_catalog_phrases()
        if catalog:
            short = _short_brand_phrase_list()
            if short:
                s_boost = float(getattr(settings, "STT_SHORT_BRAND_SPEECH_CONTEXT_BOOST", 20.0) or 20.0)
                s_boost = max(0.0, min(s_boost, 20.0))
                contexts.append(speech.SpeechContext(phrases=short, boost=s_boost))

            variants = _subbrand_variant_phrases(short)
            if variants:
                v_boost = float(getattr(settings, "STT_SHORT_BRAND_VARIANTS_BOOST", 20.0) or 20.0)
                v_boost = max(0.0, min(v_boost, 20.0))
                contexts.append(speech.SpeechContext(phrases=variants, boost=v_boost))

            c_boost = float(getattr(settings, "STT_CATALOG_SPEECH_CONTEXT_BOOST", 18.0) or 18.0)
            c_boost = max(0.0, min(c_boost, 20.0))
            contexts.append(speech.SpeechContext(phrases=catalog, boost=c_boost))

    domain = _domain_phrase_list()
    if domain:
        d_boost = float(getattr(settings, "STT_SPEECH_CONTEXT_BOOST", 15.0) or 15.0)
        d_boost = max(0.0, min(d_boost, 20.0))
        contexts.append(speech.SpeechContext(phrases=domain, boost=d_boost))

    return contexts


def _recognition_metadata_voice_search() -> Optional[object]:
    """Tell STT the use case is short voice search-style queries (better priors for some models)."""
    if not getattr(settings, "STT_VOICE_SEARCH_METADATA", True):
        return None
    try:
        # Imported lazily so Deepgram-only deployments don't require google-cloud-speech at runtime.
        from google.cloud import speech

        return speech.RecognitionMetadata(
            interaction_type=speech.RecognitionMetadata.InteractionType.VOICE_SEARCH,
        )
    except Exception as e:
        logger.debug("STT RecognitionMetadata not applied: %s", e)
        return None


def _deepgram_language_from_bcp47(language_code: str) -> str:
    """Deepgram language param is usually base language (en, hi, mr...).
    Keep it conservative: use primary subtag only.
    """
    lc = (language_code or "").strip()
    if not lc:
        return "en"
    primary = lc.split("-", 1)[0].strip().lower()
    return primary or "en"


def _deepgram_terms() -> list[str]:
    """Build a small decoding-bias term list for Deepgram.

    Used for:
    - `keywords` (supports `term:intensifier` on many models)
    - `keyterm` (nova-3 compatibility; typically expects plain terms)

    Goal: improve recognition of Acme Paints product names, sub-brands, and competitor brands.
    Constraint: keep list bounded; do not treat terms as language hints.
    """
    max_k = int(getattr(settings, "DEEPGRAM_KEYWORDS_MAX", 80) or 80)
    max_k = max(0, min(max_k, 160))
    if max_k <= 0:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def add(p: str) -> None:
        t = (p or "").strip()
        if not t:
            return
        k = t.casefold()
        if k in seen:
            return
        seen.add(k)
        out.append(t)

    # Highest value: brand / subbrands / frequent competitors
    add("Acme Paints")
    for b in (_short_brand_phrase_list() or [])[:32]:
        add(b)
    for v in (_subbrand_variant_phrases(_short_brand_phrase_list() or []) or [])[:24]:
        add(v)
    for p in (_domain_phrase_list() or [])[:40]:
        # Domain list already includes competitor brand names etc.
        add(p)

    return out[:max_k]


def _deepgram_keyword_params_for_model(model: str) -> tuple[str, list[str]]:
    """Return (param_name, values) for Deepgram decoding bias terms.

    NOTE: nova-3 has a known incompatibility with `keywords` and prefers `keyterm`.
    - For `keywords`: we include `term:intensifier`
    - For `keyterm`: we send plain terms (no :boost suffix)
    """
    m = (model or "").strip().lower()
    terms = _deepgram_terms()
    if not terms:
        return "keywords", []
    if "nova-3" in m:
        return "keyterm", terms
    boost = float(getattr(settings, "DEEPGRAM_KEYWORD_BOOST", 2.2) or 2.2)
    boost = max(1.0, min(boost, 5.0))
    return "keywords", [f"{t}:{boost:g}" for t in terms]


class BaseVoiceService:
    def transcribe_audio(
        self,
        audio_content: bytes,
        sample_rate_hertz: int = 48000,
        language_code: str = "en-IN",
        mime_type: str = "audio/webm",
    ) -> str:
        raise NotImplementedError

    @property
    def provider_name(self) -> str:
        return self.__class__.__name__


def _extract_transcript_from_json(payload: object) -> str:
    """Best-effort transcript extraction across providers."""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, list):
        parts = [_extract_transcript_from_json(x) for x in payload]
        return " ".join([p for p in parts if p]).strip()
    if not isinstance(payload, dict):
        return ""
    # Common top-level direct keys
    for key in (
        "transcript",
        "text",
        "final_transcript",
        "display_text",
        "recognized_text",
    ):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    # Common nested containers
    for key in (
        "result",
        "results",
        "data",
        "response",
        "output",
        "utterances",
        "segments",
        "channels",
        "alternatives",
        "words",
    ):
        if key in payload:
            t = _extract_transcript_from_json(payload.get(key))
            if t:
                return t
    return ""


class GoogleVoiceService(BaseVoiceService):
    def __init__(self):
        self.credentials_path = _resolve_stt_credentials_path()
        self.client = None
        if not self.credentials_path:
            logger.error(
                "Google STT: no service account file found. Place JSON in backend/credentials/%s "
                "or set GOOGLE_STT_CREDENTIALS_PATH / GOOGLE_APPLICATION_CREDENTIALS.",
                _DEFAULT_STT_JSON,
            )
            return
        try:
            # Imported lazily so Deepgram-only deployments don't require google-cloud-speech at runtime.
            from google.cloud import speech
            from google.oauth2 import service_account

            self._speech = speech
            self.credentials = service_account.Credentials.from_service_account_file(
                str(self.credentials_path)
            )
            self.client = speech.SpeechClient(credentials=self.credentials)
            logger.info("Google Cloud Speech client initialized (%s).", self.credentials_path)
        except Exception as e:
            logger.error("Failed to initialize Google Cloud Speech client: %s", e)
            self.client = None

    def transcribe_audio(
        self,
        audio_content: bytes,
        sample_rate_hertz: int = 48000,
        language_code: str = "en-IN",
        mime_type: str = "audio/webm",
    ) -> str:
        if not self.client:
            raise RuntimeError(
                "Speech client is not initialized. Add credentials under backend/credentials/ or set GOOGLE_STT_CREDENTIALS_PATH."
            )

        speech = self._speech
        audio = speech.RecognitionAudio(content=audio_content)
        model = (getattr(settings, "STT_RECOGNITION_MODEL", None) or "latest_short").strip()
        use_enhanced = bool(getattr(settings, "STT_USE_ENHANCED", False))

        def _alt_langs(primary: str) -> list[str]:
            if not bool(getattr(settings, "STT_ENABLE_MULTILINGUAL", True)):
                return []
            raw = (getattr(settings, "STT_ALTERNATIVE_LANGUAGE_CODES", "") or "").strip()
            candidates = [c.strip() for c in raw.split(",") if c and c.strip()]
            out: list[str] = []
            p = (primary or "").strip()
            for c in candidates:
                if not c or c == p:
                    continue
                if c not in out:
                    out.append(c)
            # If caller passed en-IN or hi-IN, force the paired language as a strong fallback.
            if p.lower() == "en-in" and "hi-IN" not in out:
                out.insert(0, "hi-IN")
            if p.lower() == "hi-in" and "en-IN" not in out:
                out.insert(0, "en-IN")
            return out[:3]

        config_kwargs: dict = {
            "encoding": speech.RecognitionConfig.AudioEncoding.WEBM_ACME,
            "sample_rate_hertz": sample_rate_hertz,
            "language_code": language_code,
            "enable_automatic_punctuation": True,
        }
        alt = _alt_langs(language_code)
        if alt:
            config_kwargs["alternative_language_codes"] = alt
        if model:
            config_kwargs["model"] = model
        if use_enhanced:
            config_kwargs["use_enhanced"] = True

        if getattr(settings, "STT_ENABLE_SPEECH_CONTEXTS", True):
            speech_contexts = _build_speech_contexts()
            if speech_contexts:
                config_kwargs["speech_contexts"] = speech_contexts

        meta = _recognition_metadata_voice_search()
        if meta is not None:
            config_kwargs["metadata"] = meta

        config = speech.RecognitionConfig(**config_kwargs)

        try:
            response = self.client.recognize(config=config, audio=audio)
            transcript = ""
            for result in response.results:
                transcript += result.alternatives[0].transcript
            return _finalize_transcript(transcript)
        except Exception as e:
            logger.error("Error during transcription: %s", e)
            raise


class DeepgramVoiceService(BaseVoiceService):
    def __init__(self):
        self.api_key = (getattr(settings, "DEEPGRAM_API_KEY", "") or "").strip()
        self.model = (getattr(settings, "DEEPGRAM_MODEL", "") or "nova-2").strip()
        self.detect_language = bool(getattr(settings, "DEEPGRAM_DETECT_LANGUAGE", True))
        if not self.api_key:
            logger.error("Deepgram STT: missing DEEPGRAM_API_KEY.")

    def transcribe_audio(
        self,
        audio_content: bytes,
        sample_rate_hertz: int = 48000,
        language_code: str = "en-IN",
        mime_type: str = "audio/webm",
    ) -> str:
        if not self.api_key:
            raise RuntimeError("Deepgram is not configured. Set DEEPGRAM_API_KEY or switch VOICE_STT_PROVIDER=google.")
        # Deepgram "listen" API: we send raw bytes. We also pass through the upload MIME type
        # so WebM/Acme vs WAV mismatches don't degrade language detection or decoding.
        def _allowed_langs() -> set[str]:
            raw = (getattr(settings, "DEEPGRAM_ALLOWED_LANGUAGES", "") or "").strip()
            parts = [p.strip().lower() for p in raw.split(",") if p and p.strip()]
            return {p for p in parts if p}

        fallback_lang = (getattr(settings, "DEEPGRAM_FALLBACK_LANGUAGE", "hi") or "hi").strip().lower()
        allowed = _allowed_langs() or {"hi", "en"}

        params: dict = {
            "model": self.model or "nova-2",
            "punctuate": "true",
            "smart_format": "true",
        }
        if self.detect_language:
            params["detect_language"] = "true"
        else:
            params["language"] = _deepgram_language_from_bcp47(language_code)
        # Keyword boosting for product/sub-brand recognition (does NOT decide language; only decoding bias).
        if bool(getattr(settings, "DEEPGRAM_ENABLE_KEYWORDS", True)):
            try:
                pname, vals = _deepgram_keyword_params_for_model(self.model)
                if vals:
                    # Deepgram accepts repeated params; requests will encode list correctly.
                    # Keep it conservative to avoid URL-length limits and hard-to-debug 400s.
                    params[pname] = vals[: min(len(vals), int(getattr(settings, "DEEPGRAM_KEYWORDS_MAX", 80) or 80), 35)]
            except Exception as e:
                logger.debug("Deepgram keywords skipped: %s", e)
        try:
            # Some clients send a MIME with codec parameters (e.g. "audio/webm;codecs=acme").
            # Deepgram expects a base media type.
            ct = (mime_type or "audio/webm").split(";", 1)[0].strip() or "audio/webm"
            def _call(p: dict) -> dict:
                r = requests.post(
                    "https://api.deepgram.com/v1/listen",
                    params=p,
                    headers={
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": ct,
                    },
                    data=audio_content,
                    timeout=45,
                )
                r.raise_for_status()
                return r.json()

            data = _call(params)
            # Response shape: results.channels[0].alternatives[0].transcript
            alt0 = (
                (((data or {}).get("results") or {}).get("channels") or [{}])[0]
                .get("alternatives", [{}])[0]
            )
            transcript = (alt0.get("transcript", "") or "").strip() if isinstance(alt0, dict) else ""

            # Guardrail: language detection sometimes picks a wrong language (e.g. German) for Hindi/Hinglish audio.
            # If detected_language is outside our allowed set, retry with a fixed fallback (Hindi by default).
            try:
                ch0 = (((data or {}).get("results") or {}).get("channels") or [{}])[0] or {}
                det = (ch0.get("detected_language") or "").strip().lower()
                if self.detect_language and det and det not in allowed:
                    logger.warning(
                        "Deepgram detected_language=%s not in allowed=%s; retrying with language=%s (no detect_language).",
                        det,
                        ",".join(sorted(allowed)),
                        fallback_lang,
                    )
                    p2 = dict(params)
                    p2.pop("detect_language", None)
                    p2["language"] = fallback_lang
                    data2 = _call(p2)
                    alt2 = (
                        (((data2 or {}).get("results") or {}).get("channels") or [{}])[0]
                        .get("alternatives", [{}])[0]
                    )
                    t2 = (alt2.get("transcript", "") or "").strip() if isinstance(alt2, dict) else ""
                    if t2:
                        data = data2
                        transcript = t2
            except Exception:
                pass

            if not transcript:
                # Provide a useful diagnostic without logging the whole transcript.
                try:
                    rid = (((data or {}).get("metadata") or {}).get("request_id")) or ""
                    dur = (((data or {}).get("metadata") or {}).get("duration")) or ""
                    words = alt0.get("words") if isinstance(alt0, dict) else None
                    wlen = len(words) if isinstance(words, list) else 0
                    logger.warning(
                        "Deepgram returned empty transcript (request_id=%s duration=%s words=%d model=%s detect_language=%s)",
                        rid,
                        dur,
                        wlen,
                        self.model,
                        self.detect_language,
                    )
                except Exception:
                    logger.warning("Deepgram returned empty transcript (model=%s).", self.model)
            return _finalize_transcript(transcript)
        except requests.RequestException as e:
            # Include response body when present (Deepgram often returns a JSON error explaining which param is invalid).
            body = ""
            try:
                resp = getattr(e, "response", None)
                if resp is not None:
                    body = (resp.text or "")[:800]
            except Exception:
                body = ""
            logger.error("Deepgram transcription request failed: %s%s", e, f" | body={body}" if body else "")
            raise
        except Exception as e:
            logger.error("Deepgram transcription parse failed: %s", e)
            raise


class SarvamVoiceService(BaseVoiceService):
    def __init__(self):
        self.api_key = (getattr(settings, "SARVAM_API_KEY", "") or "").strip()
        self.model = (getattr(settings, "SARVAM_STT_MODEL", "") or "saaras:v3").strip()
        self.mode = (getattr(settings, "SARVAM_STT_MODE", "") or "codemix").strip().lower()
        self.url = (getattr(settings, "SARVAM_STT_URL", "") or "https://api.sarvam.ai/speech-to-text").strip()
        if not self.api_key:
            logger.error("Sarvam STT: missing SARVAM_API_KEY.")

    def transcribe_audio(
        self,
        audio_content: bytes,
        sample_rate_hertz: int = 48000,
        language_code: str = "en-IN",
        mime_type: str = "audio/webm",
    ) -> str:
        if not self.api_key:
            raise RuntimeError("Sarvam STT is not configured. Set SARVAM_API_KEY or switch VOICE_STT_PROVIDER.")
        ct = (mime_type or "audio/webm").split(";", 1)[0].strip() or "audio/webm"
        files = {
            "file": ("audio.webm", audio_content, ct),
        }
        data = {
            "model": self.model,
            "mode": self.mode or "codemix",
            "language_code": language_code,
            "sample_rate_hertz": str(sample_rate_hertz),
        }
        try:
            r = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data=data,
                timeout=60,
            )
            r.raise_for_status()
            payload = r.json()
            transcript = _extract_transcript_from_json(payload)
            if not transcript:
                logger.warning("Sarvam STT returned empty transcript.")
            return _finalize_transcript(transcript)
        except requests.RequestException as e:
            body = ""
            try:
                resp = getattr(e, "response", None)
                if resp is not None:
                    body = (resp.text or "")[:800]
            except Exception:
                body = ""
            logger.error("Sarvam transcription request failed: %s%s", e, f" | body={body}" if body else "")
            raise
        except Exception as e:
            logger.error("Sarvam transcription parse failed: %s", e)
            raise


class SonioxVoiceService(BaseVoiceService):
    def __init__(self):
        self.api_key = (getattr(settings, "SONIOX_API_KEY", "") or "").strip()
        self.model = (getattr(settings, "SONIOX_STT_MODEL", "") or "stt-rt-preview").strip()
        self.url = (getattr(settings, "SONIOX_STT_URL", "") or "https://api.example.com/v1/transcribe").strip()
        if not self.api_key:
            logger.error("Soniox STT: missing SONIOX_API_KEY.")

    def transcribe_audio(
        self,
        audio_content: bytes,
        sample_rate_hertz: int = 48000,
        language_code: str = "en-IN",
        mime_type: str = "audio/webm",
    ) -> str:
        if not self.api_key:
            raise RuntimeError("Soniox STT is not configured. Set SONIOX_API_KEY or switch VOICE_STT_PROVIDER.")
        ct = (mime_type or "audio/webm").split(";", 1)[0].strip() or "audio/webm"
        files = {
            "file": ("audio.webm", audio_content, ct),
        }
        data = {
            "model": self.model,
            "language": (language_code or "en-IN"),
            "sample_rate_hz": str(sample_rate_hertz),
        }
        try:
            r = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data=data,
                timeout=60,
            )
            r.raise_for_status()
            payload = r.json()
            transcript = _extract_transcript_from_json(payload)
            if not transcript:
                logger.warning("Soniox STT returned empty transcript.")
            return _finalize_transcript(transcript)
        except requests.RequestException as e:
            body = ""
            try:
                resp = getattr(e, "response", None)
                if resp is not None:
                    body = (resp.text or "")[:800]
            except Exception:
                body = ""
            logger.error("Soniox transcription request failed: %s%s", e, f" | body={body}" if body else "")
            raise
        except Exception as e:
            logger.error("Soniox transcription parse failed: %s", e)
            raise


_voice_service_instance: BaseVoiceService | None = None


def get_voice_service() -> BaseVoiceService:
    global _voice_service_instance
    if _voice_service_instance is None:
        prov = (getattr(settings, "VOICE_STT_PROVIDER", "google") or "google").strip().lower()
        if prov == "deepgram":
            _voice_service_instance = DeepgramVoiceService()
        elif prov == "sarvam":
            _voice_service_instance = SarvamVoiceService()
        elif prov == "soniox":
            _voice_service_instance = SonioxVoiceService()
        else:
            _voice_service_instance = GoogleVoiceService()
    return _voice_service_instance
