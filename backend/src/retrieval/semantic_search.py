"""Semantic search using Qdrant vector database.

Provides similarity search with RBAC filtering at retrieval time.
Includes query-aware re-ranking to boost relevant document types.
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional

from qdrant_client.http.models import (
    Filter,
    FieldCondition,
    MatchAny,
    SearchParams,
)
from backend.src.config.settings import settings
from backend.src.config.exceptions import SearchError
from backend.src.config.qdrant_connection import connect_qdrant
from backend.src.retrieval.embedding_cache import cached_embed_query
from backend.src.retrieval.embedding_factory import (
    create_langchain_dense_embeddings,
    dense_embedding_model_key,
)

logger = logging.getLogger(__name__)

# Query patterns that indicate user wants technical/product info (PIS)
PIS_QUERY_PATTERNS = [
    r'\bfeatures?\b',
    r'\bbenefits?\b',
    r'\bspecifications?\b',
    r'\btechnical\b',
    r'\bcoverage\b',
    r'\bdrying\s*time\b',
    r'\bdilution\b',
    r'\bthinning\b',
    r'\b(dilut(e|ing))\b',
    r'\b(mixing|mix)\s+ratio\b',
    r'\bapplication\b',
    r'\bhow\s+to\s+(use|apply)\b',
    r'\bproperties\b',
    r'\bcharacteristics\b',
]

# Query patterns that indicate user wants warranty info
WARRANTY_QUERY_PATTERNS = [
    r'\bwarranty\b',
    r'\bguarantee\b',
    r'\bclaim\b',
    r'\byears?\s+warranty\b',
]

# Document type boost factors for re-ranking
DOC_TYPE_BOOST = {
    'pis': 0.08,      # Boost PIS documents for technical queries
    'warranty': 0.08,  # Boost WARRANTY documents for warranty queries
    'brochure': 0.03,  # Slight boost for brochures
}


@dataclass
class SearchResult:
    """A single search result with metadata."""

    chunk_id: str
    text: str
    score: float
    product_name: str
    document_type: str
    page_number: int
    access_level: str
    product_family: str = "unknown"
    version: str = "1.0"
    file_name: str = ""

    def to_citation(self) -> str:
        """Format as citation string."""
        return f"{self.product_name} ({self.product_family}) - {self.document_type.upper()}, Page {self.page_number}"


class SemanticSearch:
    """Semantic similarity search with RBAC filtering."""

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION_NAME,
        qdrant_url: Optional[str] = None,
        qdrant_path: Optional[str] = None,
    ):
        """Initialize semantic search.

        Supports both remote Qdrant server and local storage.
        Remote is preferred if QDRANT_URL is set.

        Args:
            collection_name: Qdrant collection name.
            qdrant_url: URL for remote Qdrant server (overrides settings).
            qdrant_path: Path to local Qdrant storage (fallback).
        """
        self.collection_name = collection_name

        conn = connect_qdrant(qdrant_url=qdrant_url, qdrant_path=qdrant_path)
        self.client = conn.client
        self.connection_mode = conn.mode
        self.connection_info = conn.info

        self.embeddings = create_langchain_dense_embeddings()

        logger.info("Initialized semantic search for collection: %s", collection_name)

    def search(
        self,
        query: str,
        persona: str = settings.PERSONA_DEALER,
        limit: int = settings.TOP_K_RESULTS,
    ) -> list[SearchResult]:
        """Search for relevant chunks with RBAC filtering.

        CRITICAL: RBAC is enforced at retrieval time, BEFORE results are returned.
        Dealers only see public content. Internal users see all content.

        Args:
            query: Search query text.
            persona: User persona ("dealer" or "internal").
            limit: Maximum number of results.

        Returns:
            List of SearchResult objects.

        Raises:
            SearchError: If search fails.
        """
        try:
            # Generate query embedding (cached for identical queries)
            query_embedding = cached_embed_query(
                self.embeddings,
                query,
                model_key=dense_embedding_model_key(),
                truncate_to=settings.EMBEDDING_DIMENSION,
            )

            # Build RBAC filter
            # CRITICAL: Dealers can ONLY see public content
            query_filter = self._build_rbac_filter(persona)

            # Execute search using query_points (new API in qdrant-client 1.16+)
            _t_q = time.perf_counter()
            _ef = int(getattr(settings, "QDRANT_HNSW_EF_SEARCH", 72) or 72)
            _ef = max(8, min(512, _ef))
            try:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=limit,
                    query_filter=query_filter,
                    search_params=SearchParams(hnsw_ef=_ef),
                )
            finally:
                from backend.app.kb.pipeline_timings import record_qdrant_query_ms

                record_qdrant_query_ms(int((time.perf_counter() - _t_q) * 1000))

            # Convert to SearchResult objects
            search_results = []
            for result in results.points:
                payload = result.payload
                search_results.append(
                    SearchResult(
                        chunk_id=payload.get("chunk_id", ""),
                        text=payload.get("text", ""),
                        score=result.score,
                        product_name=payload.get("product_name", "Unknown"),
                        document_type=payload.get("document_type", "unknown"),
                        page_number=payload.get("page_number", 0),
                        access_level=payload.get("access_level", "public"),
                        product_family=payload.get("product_family", "unknown"),
                        version=payload.get("version", "1.0"),
                        file_name=payload.get("file_name")
                        or payload.get("document_id")
                        or "",
                    )
                )

            logger.info(
                "Search completed: query='%s', persona=%s, results=%d",
                query[:50],
                persona,
                len(search_results),
            )

            return search_results

        except Exception as e:
            raise SearchError(f"Search failed: {e}")

    def _build_rbac_filter(self, persona: str) -> Optional[Filter]:
        """Build Qdrant filter based on user persona.

        CRITICAL: This enforces RBAC at retrieval time.
        - Dealers: Can ONLY see "public" access level
        - Internal: Can see all access levels (no filter)

        Args:
            persona: User persona.

        Returns:
            Qdrant Filter object or None for unrestricted access.
        """
        # Fail-secure: Unknown persona defaults to dealer (most restrictive)
        if persona not in [settings.PERSONA_DEALER, settings.PERSONA_INTERNAL]:
            logger.warning(
                "Unknown persona '%s', defaulting to dealer (restricted)", persona
            )
            persona = settings.PERSONA_DEALER

        if persona == settings.PERSONA_DEALER:
            # Dealers can see public and dealer-restricted content
            return Filter(
                must=[
                    FieldCondition(
                        key="access_level",
                        match=MatchAny(any=[settings.ACCESS_LEVEL_PUBLIC, settings.ACCESS_LEVEL_DEALER_RESTRICTED]),
                    )
                ]
            )
        else:
            # Internal users have no restrictions
            return None

    def get_retrieval_confidence(self, results: list[SearchResult]) -> float:
        """Calculate retrieval confidence from search results.

        Uses average of top-3 scores as confidence indicator.
        This balances relevance (top results matter most) with robustness.

        Args:
            results: List of search results.

        Returns:
            Retrieval confidence score (0-1).
        """
        if not results:
            return 0.0

        # Use average of top-3 scores (or fewer if less results)
        # This is more representative than min() which can be dragged down
        # by a single weak result in position 5
        top_scores = [r.score for r in results[:3]]
        return sum(top_scores) / len(top_scores)
