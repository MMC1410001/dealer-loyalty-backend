"""Shared Qdrant client connection helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from qdrant_client import QdrantClient

from backend.src.config.exceptions import QdrantConnectionError
from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


@dataclass(frozen=True)
class QdrantConnectionInfo:
    client: QdrantClient
    mode: str
    info: str


def connect_qdrant(
    *,
    qdrant_url: Optional[str] = None,
    qdrant_path: Optional[PathLike] = None,
    timeout: Optional[int] = None,
) -> QdrantConnectionInfo:
    """Create a Qdrant client for remote URL or local path (settings fallback)."""
    use_remote = qdrant_url or settings.use_remote_qdrant
    remote_url = (qdrant_url or settings.QDRANT_URL or "").strip()
    timeout_val = settings.QDRANT_TIMEOUT if timeout is None else timeout
    api_key = settings.QDRANT_API_KEY or None

    try:
        if use_remote and remote_url:
            client = QdrantClient(url=remote_url, timeout=timeout_val, api_key=api_key)
            logger.info("Connected to remote Qdrant at %s", remote_url)
            return QdrantConnectionInfo(client=client, mode="remote", info=remote_url)
        local_path = str(qdrant_path or settings.QDRANT_PATH)
        client = QdrantClient(path=local_path, timeout=timeout_val)
        logger.info("Connected to local Qdrant at %s", local_path)
        return QdrantConnectionInfo(client=client, mode="local", info=local_path)
    except Exception as e:
        raise QdrantConnectionError(f"Failed to connect to Qdrant: {e}") from e
