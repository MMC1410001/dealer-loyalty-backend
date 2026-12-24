"""Dense embedding clients for RAG / Qdrant / hybrid search.

Decoupled from ``LLM_PROVIDER``: set ``EMBEDDING_PROVIDER=google`` when the vector
index was built with Gemini embeddings but chat uses ``LLM_PROVIDER=openai``.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_VALID = frozenset({"google", "openai", "azure"})
_GEMINI_EMBEDDING_DEFAULT_MODEL = "models/gemini-embedding-001"


def retrieval_embedding_provider() -> str:
    """Return ``google`` | ``openai`` | ``azure`` for dense retrieval embeddings.

    If ``EMBEDDING_PROVIDER`` is unset or empty, follows ``LLM_PROVIDER`` (legacy behavior).
    """
    try:
        from backend.src.config.settings import settings as _s

        ep = (getattr(_s, "EMBEDDING_PROVIDER", "") or "").strip().lower()
        if ep in _VALID:
            return ep
        if ep:
            logger.warning(
                "Invalid EMBEDDING_PROVIDER=%r; using LLM_PROVIDER for retrieval embeddings",
                ep,
            )
        lp = (_s.LLM_PROVIDER or "google").strip().lower()
        return lp if lp in _VALID else "google"
    except Exception:
        ep = (os.getenv("EMBEDDING_PROVIDER") or "").strip().lower()
        if ep in _VALID:
            return ep
        lp = (os.getenv("LLM_PROVIDER") or "google").lower()
        return lp if lp in _VALID else "google"


def dense_embedding_model_key() -> str:
    """Model id for query-embedding cache keys and cost hints."""
    p = retrieval_embedding_provider()
    try:
        from backend.src.config.settings import settings as _s

        if p == "openai":
            return getattr(_s, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
        if p == "azure":
            return getattr(_s, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
        return getattr(_s, "EMBEDDING_MODEL", _GEMINI_EMBEDDING_DEFAULT_MODEL)
    except Exception:
        if p == "openai":
            return os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
        if p == "azure":
            return os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
        return os.getenv("EMBEDDING_MODEL", _GEMINI_EMBEDDING_DEFAULT_MODEL)


def create_langchain_dense_embeddings() -> Any:
    """Return a LangChain embeddings instance for Qdrant dense / hybrid dense queries."""
    provider = retrieval_embedding_provider()

    if provider == "azure":
        try:
            from langchain_openai import AzureOpenAIEmbeddings
            from backend.src.config.settings import settings as _s

            return AzureOpenAIEmbeddings(
                azure_endpoint=_s.AZURE_OPENAI_ENDPOINT.rstrip("/"),
                api_key=_s.AZURE_OPENAI_API_KEY,
                api_version=getattr(_s, "AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
                azure_deployment=getattr(_s, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
                chunk_size=16,
            )
        except Exception:
            from langchain_openai import AzureOpenAIEmbeddings

            return AzureOpenAIEmbeddings(
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
                azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
                chunk_size=16,
            )

    if provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
            from backend.src.config.settings import settings as _s

            return OpenAIEmbeddings(
                api_key=_s.OPENAI_API_KEY,
                model=getattr(_s, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
                chunk_size=16,
            )
        except Exception:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                api_key=os.getenv("OPENAI_API_KEY", ""),
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
                chunk_size=16,
            )

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    try:
        from backend.src.config.settings import settings as _s

        api_key = _s.GOOGLE_API_KEY
        model = getattr(_s, "EMBEDDING_MODEL", _GEMINI_EMBEDDING_DEFAULT_MODEL)
    except Exception:
        api_key = os.getenv("GOOGLE_API_KEY", "")
        model = os.getenv("EMBEDDING_MODEL", _GEMINI_EMBEDDING_DEFAULT_MODEL)
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key or "",
    )
