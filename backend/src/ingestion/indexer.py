"""Qdrant vector database indexer.

Handles collection creation, embedding generation, and chunk indexing.
"""

import logging
import time
from pathlib import Path
from typing import Optional

from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from backend.src.config.settings import settings
from backend.src.config.qdrant_connection import connect_qdrant
from backend.src.config.exceptions import IndexingError
from backend.src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class QdrantIndexer:
    """Index document chunks into Qdrant vector database."""

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION_NAME,
        qdrant_url: Optional[str] = None,
        qdrant_path: Optional[Path] = None,
    ):
        """Initialize Qdrant indexer.

        Supports both remote Qdrant server and local storage.
        Remote is preferred if QDRANT_URL is set.

        Args:
            collection_name: Name of the Qdrant collection.
            qdrant_url: URL for remote Qdrant server (overrides settings).
            qdrant_path: Path for local Qdrant storage (fallback).
        """
        self.collection_name = collection_name

        conn = connect_qdrant(qdrant_url=qdrant_url, qdrant_path=qdrant_path)
        self.client = conn.client
        self.connection_mode = conn.mode
        self.connection_info = conn.info

        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )

        logger.info("Initialized Gemini embeddings model: %s", settings.EMBEDDING_MODEL)

    def create_collection(self, recreate: bool = False) -> None:
        """Create Qdrant collection if it doesn't exist.

        Args:
            recreate: If True, delete and recreate existing collection.
        """
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if exists and recreate:
            logger.warning("Deleting existing collection: %s", self.collection_name)
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=settings.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                "Created collection %s with %d dimensions",
                self.collection_name,
                settings.EMBEDDING_DIMENSION,
            )
        else:
            logger.info("Collection %s already exists", self.collection_name)

    def delete_by_document_id(self, document_id: str) -> None:
        """Remove all points whose payload document_id matches (e.g. PDF removed from corpus)."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
        )
        logger.info("Deleted points for document_id=%s in %s", document_id, self.collection_name)

    def index_chunks(self, chunks: list[Chunk], batch_size: int = 20) -> int:
        """Index chunks into Qdrant.

        Args:
            chunks: List of chunks to index.
            batch_size: Number of chunks to process at once (reduced for network stability).

        Returns:
            Number of chunks indexed.

        Raises:
            IndexingError: If indexing fails after retries.
        """
        if not chunks:
            logger.warning("No chunks to index")
            return 0

        # Ensure collection exists
        self.create_collection()

        total_indexed = 0
        max_retries = settings.MAX_RETRIES

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            # Retry logic for network issues
            for attempt in range(max_retries):
                try:
                    # Generate embeddings for batch
                    texts = [chunk.text for chunk in batch]
                    embeddings = self.embeddings.embed_documents(texts)

                    # Create points for Qdrant
                    points = []
                    for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                        # Truncate embedding to target dimension if needed
                        if len(embedding) > settings.EMBEDDING_DIMENSION:
                            embedding = embedding[: settings.EMBEDDING_DIMENSION]

                        # Stable ID from chunk_id to avoid collisions across batches/sources
                        point_id = hash(chunk.chunk_id) & 0x7FFFFFFFFFFFFFFF
                        point = PointStruct(
                            id=point_id,
                            vector=embedding,
                            payload={
                                **chunk.to_payload(),
                                "text": chunk.text,  # Include text for retrieval
                            },
                        )
                        points.append(point)

                    # Upsert to Qdrant
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=points,
                    )

                    total_indexed += len(points)
                    logger.info(
                        "Indexed batch %d-%d (%d chunks)",
                        i,
                        i + len(batch),
                        len(points),
                    )
                    break  # Success, exit retry loop

                except Exception as e:
                    if attempt < max_retries - 1:
                        wait_time = settings.RETRY_MIN_WAIT * (2 ** attempt)
                        logger.warning(
                            "Batch %d failed (attempt %d/%d): %s. Retrying in %ds...",
                            i, attempt + 1, max_retries, str(e)[:100], wait_time
                        )
                        time.sleep(wait_time)
                    else:
                        raise IndexingError(f"Failed to index batch {i} after {max_retries} attempts: {e}")

        logger.info(
            "Indexing complete: %d chunks in collection %s",
            total_indexed,
            self.collection_name,
        )

        return total_indexed

    def get_collection_stats(self) -> dict:
        """Get statistics about the collection.

        Returns:
            Dictionary with collection statistics.
        """
        try:
            info = self.client.get_collection(self.collection_name)
            stats = {
                "name": self.collection_name,
                "points_count": info.points_count,
                "status": info.status,
            }
            # vectors_count removed in newer qdrant-client; points_count is the main metric
            if hasattr(info, "vectors_count"):
                stats["vectors_count"] = info.vectors_count
            return stats
        except Exception as e:
            logger.error("Failed to get collection stats: %s", e)
            return {"error": str(e)}

    def search(
        self,
        query: str,
        limit: int = settings.TOP_K_RESULTS,
        access_level: Optional[str] = None,
    ) -> list[dict]:
        """Search for similar chunks.

        Args:
            query: Search query text.
            limit: Maximum number of results.
            access_level: Filter by access level (for RBAC).

        Returns:
            List of search results with scores.
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)

        # Truncate if needed
        if len(query_embedding) > settings.EMBEDDING_DIMENSION:
            query_embedding = query_embedding[: settings.EMBEDDING_DIMENSION]

        # Build filter for RBAC
        query_filter = None
        if access_level:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="access_level",
                        match=MatchValue(value=access_level),
                    )
                ]
            )

        # Search using query_points (new API in qdrant-client 1.16+)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            query_filter=query_filter,
        )

        # Format results
        formatted = []
        for result in results.points:
            formatted.append(
                {
                    "id": result.id,
                    "score": result.score,
                    "text": result.payload.get("text", ""),
                    "product_name": result.payload.get("product_name", ""),
                    "product_family": result.payload.get("product_family", "unknown"),
                    "document_type": result.payload.get("document_type", ""),
                    "page_number": result.payload.get("page_number", 0),
                    "access_level": result.payload.get("access_level", ""),
                    "chunk_id": result.payload.get("chunk_id", ""),
                    "version": result.payload.get("version", "1.0"),
                }
            )

        return formatted
