"""Optional LangSmith / LangChain tracing (set env before LLM clients are constructed)."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def apply_langsmith_env() -> None:
    """If LANGSMITH_TRACING is on and API key is set, enable LangChain tracing to LangSmith."""
    from backend.src.config.settings import settings

    if not getattr(settings, "LANGSMITH_TRACING", False):
        return
    key = (getattr(settings, "LANGSMITH_API_KEY", "") or "").strip()
    if not key:
        logger.warning("LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY (or LANGCHAIN_API_KEY) is empty; tracing off")
        return
    project = (getattr(settings, "LANGSMITH_PROJECT", "") or "acme-paints").strip()
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = key
    os.environ["LANGCHAIN_PROJECT"] = project
    logger.info("LangSmith tracing enabled (LANGCHAIN_PROJECT=%s)", project)
