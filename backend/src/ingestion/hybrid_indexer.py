"""Hybrid Qdrant vector database indexer with BM25 sparse vectors.

Handles collection creation with both dense (Gemini) and sparse (BM25) vectors
for improved retrieval accuracy using hybrid search.
"""

import logging
import time
from pathlib import Path
from typing import Optional

from qdrant_client.http.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    Modifier,
    SparseVector,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from fastembed import SparseTextEmbedding

from backend.src.config.settings import settings
from backend.src.config.qdrant_connection import connect_qdrant
from backend.src.config.exceptions import IndexingError
from backend.src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class HybridIndexer:
    """Index document chunks with both dense and sparse vectors for hybrid search."""

    # Vector names for the collection
    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION_NAME,
        qdrant_url: Optional[str] = None,
        qdrant_path: Optional[Path] = None,
    ):
        """Initialize hybrid indexer.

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

        # Initialize dense embeddings (Gemini)
        self.dense_embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )
        logger.info("Initialized Gemini dense embeddings: %s", settings.EMBEDDING_MODEL)

        # Initialize sparse embeddings (BM25)
        self.sparse_embeddings = SparseTextEmbedding(model_name="Qdrant/bm25")
        logger.info("Initialized BM25 sparse embeddings: Qdrant/bm25")

    def create_collection(self, recreate: bool = False) -> None:
        """Create Qdrant collection with hybrid vector configuration.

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
            # Create collection with BOTH dense and sparse vectors
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: VectorParams(
                        size=settings.EMBEDDING_DIMENSION,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                        modifier=Modifier.IDF,  # Important for BM25
                    )
                },
            )
            logger.info(
                "Created hybrid collection %s with dense (%d dims) + sparse (BM25) vectors",
                self.collection_name,
                settings.EMBEDDING_DIMENSION,
            )
        else:
            logger.info("Collection %s already exists", self.collection_name)

    def delete_by_document_id(self, document_id: str) -> None:
        """Remove all points whose payload document_id matches."""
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

    def _generate_sparse_vectors(self, texts: list[str]) -> list[SparseVector]:
        """Generate BM25 sparse vectors for texts.

        Args:
            texts: List of text strings.

        Returns:
            List of SparseVector objects.
        """
        sparse_embeddings = list(self.sparse_embeddings.embed(texts))
        sparse_vectors = []

        for sparse_emb in sparse_embeddings:
            sparse_vectors.append(
                SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist(),
                )
            )

        return sparse_vectors

    def index_chunks(self, chunks: list[Chunk], batch_size: int = 20) -> int:
        """Index chunks with both dense and sparse vectors.

        Args:
            chunks: List of chunks to index.
            batch_size: Number of chunks to process at once.

        Returns:
            Number of chunks indexed.

        Raises:
            IndexingError: If indexing fails after retries.
        """
        if not chunks:
            logger.warning("No chunks to index")
            return 0

        # Ensure collection exists with hybrid config
        self.create_collection()

        total_indexed = 0
        max_retries = settings.MAX_RETRIES

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            for attempt in range(max_retries):
                try:
                    texts = [chunk.text for chunk in batch]

                    # Generate DENSE embeddings (Gemini)
                    dense_embeddings = self.dense_embeddings.embed_documents(texts)

                    # Generate SPARSE embeddings (BM25)
                    sparse_vectors = self._generate_sparse_vectors(texts)

                    # Create points with both vector types
                    points = []
                    for j, (chunk, dense_emb, sparse_vec) in enumerate(
                        zip(batch, dense_embeddings, sparse_vectors)
                    ):
                        # Truncate dense embedding if needed
                        if len(dense_emb) > settings.EMBEDDING_DIMENSION:
                            dense_emb = dense_emb[: settings.EMBEDDING_DIMENSION]

                        # Generate unique point ID from chunk_id (hash to int)
                        point_id = hash(chunk.chunk_id) & 0x7FFFFFFFFFFFFFFF  # Positive 64-bit int

                        point = PointStruct(
                            id=point_id,
                            vector={
                                self.DENSE_VECTOR_NAME: dense_emb,
                                self.SPARSE_VECTOR_NAME: sparse_vec,
                            },
                            payload={
                                **chunk.to_payload(),
                                "text": chunk.text,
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
                        "Indexed batch %d-%d (%d chunks) with hybrid vectors",
                        i,
                        i + len(batch),
                        len(points),
                    )
                    break

                except Exception as e:
                    if attempt < max_retries - 1:
                        wait_time = settings.RETRY_MIN_WAIT * (2 ** attempt)
                        logger.warning(
                            "Batch %d failed (attempt %d/%d): %s. Retrying in %ds...",
                            i, attempt + 1, max_retries, str(e)[:100], wait_time
                        )
                        time.sleep(wait_time)
                    else:
                        raise IndexingError(
                            f"Failed to index batch {i} after {max_retries} attempts: {e}"
                        )

        logger.info(
            "Hybrid indexing complete: %d chunks in collection %s",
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
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "status": info.status,
                "vector_config": "hybrid (dense + sparse)",
            }
        except Exception as e:
            logger.error("Failed to get collection stats: %s", e)
            return {"error": str(e)}
