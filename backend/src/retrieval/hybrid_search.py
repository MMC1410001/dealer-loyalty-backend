"""Hybrid search using Qdrant with dense + sparse vectors and RRF fusion.

Combines semantic (dense) search with keyword (BM25 sparse) search
for improved retrieval accuracy. Includes query expansion for better
document type matching.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    Prefetch,
    FusionQuery,
    Fusion,
    SparseVector,
    SearchParams,
)
from fastembed import SparseTextEmbedding

from backend.src.config.settings import settings
from backend.src.config.qdrant_connection import connect_qdrant
from backend.src.retrieval.embedding_factory import (
    create_langchain_dense_embeddings,
    dense_embedding_model_key,
    retrieval_embedding_provider,
)
from backend.src.config.exceptions import SearchError
from backend.src.retrieval.hybrid_classifier import get_hybrid_classifier, QueryIntent
from backend.src.retrieval.embedding_cache import cached_embed_query
from backend.src.retrieval.reranker import get_reranker

logger = logging.getLogger(__name__)

# Query-expansion constants (Sonar: avoid duplicated literals)
_KW_TECHNICAL_INFORMATION = "technical information"
_KW_MIXING_RATIO = "mixing ratio"

# Query expansion patterns - add keywords to improve BM25 matching
QUERY_EXPANSIONS = {
    # Features queries -> add PIS-specific keywords
    r'\bfeatures?\b': ['product benefits', 'features'],
    r'\bbenefits?\b': ['product benefits', 'features'],
    r'\bspecifications?\b': [_KW_TECHNICAL_INFORMATION, 'product details'],
    r'\bcoverage\b': ['coverage sq.m', _KW_TECHNICAL_INFORMATION],
    r'\bdrying\s*time\b': ['drying time', 'surface dry', 'recoating time', _KW_TECHNICAL_INFORMATION],
    r'\bdilution\b': ['dilution', 'application', 'thinning', _KW_MIXING_RATIO],
    r'\bthinning\b': ['dilution', 'thinning', 'application', _KW_MIXING_RATIO, 'water'],
    r'\b(dilut(e|ing))\b': ['dilution', 'thinning', 'application', 'mixing'],
    r'\b(mixing|mix)\s+ratio\b': ['dilution', _KW_MIXING_RATIO, 'application', 'thinning'],
    r'\bhow\s+(much|to)\s+water\b': ['dilution', 'mixing', 'application', 'thinning'],
    r'\bmix\s+with\s+water\b': ['dilution', _KW_MIXING_RATIO, 'application', 'thinning'],
    r'\bhow\s+to\s+(use|apply)\b': ['directions for use', 'process to apply', 'painting steps', 'topcoat application'],
    r'\bdirections?\s+(?:for|of|to)\s+use\b': ['directions for use', 'pre painting steps', 'painting steps', 'surface preparation'],
    r'\b(?:usage|application)\s+instructions?\b': ['directions for use', 'painting steps', 'process to apply'],
    r'\bapply\b': ['directions for use', 'process to apply', 'painting steps', 'topcoat'],
    r'\b(?:reward|loyalty|contractor|dealer)\s+(?:points?|tokens?|benefits?)\b': [
        'reward points token contractor benefit base benefit total heroes reward summary',
    ],
    r'\b\d{1,4}\s*(?:x|by)\s*\d{1,4}\b': [
        'coverage litres liters paint required coats datasheet',
    ],
    r'\bhow\s+(?:much|many)\s+(?:ltr|litre|liter|litres?|liters?)\b': [
        'coverage paint quantity litres required coats',
    ],
    r'\bloyalty\s+(?:program|programme)\b': ['loyalty rewards program colour stars fast track tier qualification gift trip'],
    r'\b(?:colou?r|colour)\s+stars?\b': ['colour stars loyalty program fast track tier acme blue bronze silver gold'],
    r'\bfast\s+track\b': ['fast track loyalty colour stars qualification window tier points'],
    r'\bcolou?rs?\b': ['shades available', 'bases available', 'tintable'],
    r'\bshades?\b': ['shades available', 'bases available', 'tintable'],
    # WARRANTY queries -> add warranty-specific keywords to find the actual duration/period
    r'\bwarranty\s*(period|duration|years?|how\s*long)?\b': ['warranty years chalking flaking peeling shade fading fungal growth replacement cost'],
    r'\bguarantee\s*(period|duration|years?)?\b': ['warranty years chalking flaking peeling shade fading'],
    r'\bhow\s+(long|many\s+years)\s+.*(warranty|guarantee)\b': ['warranty years chalking flaking peeling'],
    # PRICING queries -> add pricing-specific keywords to find price lists in training docs
    # CRITICAL: "dealer price" must map to "DPL" (Dealer Price List) - this is the exact term in documents
    r'\bdealer\s+price\b': ['DPL Dealer Price List ₹ price cost'],
    r'\bdpl\b': ['DPL Dealer Price List dealer price'],
    r'\bprice\b': ['₹ price DPL MRP cost Interior Category Premium All prices including GST'],
    r'\bpricing\b': ['₹ price DPL MRP cost Interior Category Premium All prices including GST'],
    r'\bcost\b': ['₹ price DPL MRP cost Interior Category Premium All prices'],
    r'\bmrp\b': ['₹ price DPL MRP cost All prices including GST'],
    r'\bhow\s+much\b': ['₹ price DPL MRP cost Interior Category Premium'],
}

# Document type boost patterns for post-retrieval re-ranking
# When these patterns match the query, boost the specified document types
# Also apply penalties to discourage wrong doc types
DOC_TYPE_BOOST_PATTERNS = {
    # Brand/overview queries should boost brochure and penalize warranty
    r'\bwhat\s+products?\b': {'brochure': 0.35, 'pis': 0.15, 'warranty': -0.25},
    r'\bproduct\s+(range|families|lineup|portfolio)\b': {'brochure': 0.40, 'warranty': -0.30},
    r'\bacme\s+acme\s+(has|have|offer)\b': {'brochure': 0.35, 'warranty': -0.25},
    r'\bbrand\s+(overview|families)\b': {'brochure': 0.40, 'warranty': -0.30},
    r'\bproduct\s+categories\b': {'brochure': 0.40, 'warranty': -0.30},
    # Technical/features queries should boost PIS and penalize WARRANTY
    r'\bfeatures?\b': {'pis': 0.30, 'brochure': 0.10, 'warranty': -0.20},
    r'\bbenefits?\b': {'pis': 0.30, 'brochure': 0.10, 'warranty': -0.20},
    r'\bspecifications?\b': {'pis': 0.35, 'warranty': -0.25},
    r'\bcoverage\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bdrying\s*time\b': {'pis': 0.35, 'warranty': -0.25},
    r'\bdilution\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bthinning\b': {'pis': 0.30, 'warranty': -0.20},
    r'\b(dilut(e|ing))\b': {'pis': 0.30, 'warranty': -0.20},
    r'\b(mixing|mix)\s+ratio\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bhow\s+(much|to)\s+water\b': {'pis': 0.28, 'warranty': -0.18},
    r'\bmix\s+with\s+water\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bhow\s+to\s+(use|apply)\b': {'pis': 0.40, 'warranty': -0.30},
    r'\bdirections?\s+(?:for|of|to)\s+use\b': {'pis': 0.42, 'warranty': -0.30},
    r'\b(?:usage|application)\s+instructions?\b': {'pis': 0.38, 'warranty': -0.25},
    r'\bapply\b': {'pis': 0.35, 'warranty': -0.25},
    r'\bloyalty\s+(?:program|programme)\b': {'pis': 0.20, 'brochure': 0.15},
    r'\b(?:colou?r|colour)\s+stars?\b': {'pis': 0.22, 'brochure': 0.12},
    r'\btechnical\b': {'pis': 0.30, 'tds': 0.15, 'warranty': -0.20},
    r'\bapplication\b': {'pis': 0.25, 'warranty': -0.15},
    r'\bcolou?rs?\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bshades?\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bproduct\s+information\b': {'pis': 0.25, 'warranty': -0.15},
    r'\bproduct\s+details\b': {'pis': 0.25, 'warranty': -0.15},
    r'\btell\s+me\s+about\b': {'pis': 0.20, 'brochure': 0.10},
    r'\bwhat\s+is\b': {'pis': 0.20, 'brochure': 0.10},
    # Warranty queries should boost warranty docs and penalize PIS
    r'\bwarranty\b': {'warranty': 0.45, 'pis': -0.25},
    r'\bguarantee\b': {'warranty': 0.40, 'pis': -0.20},
    r'\bclaim\b': {'warranty': 0.35, 'pis': -0.15},
    r'\bcover(s|age)?\b': {'warranty': 0.30},  # "what does warranty cover"
    # Pricing queries - boost pricing/training docs
    r'\bdealer\s+price\b': {'pricing': 0.40, 'training': 0.35, 'pis': -0.20},
    r'\bdpl\b': {'pricing': 0.45, 'training': 0.40, 'pis': -0.25},
    r'\bprice\b': {'pricing': 0.30, 'training': 0.25},
    r'\bmrp\b': {'pricing': 0.35, 'training': 0.30},
}


def _filename_overlap_boost(query: str, file_name: str) -> float:
    """Light boost when substantive query tokens appear in the source file name (path)."""
    if not file_name or not query:
        return 0.0
    fn = file_name.lower()
    boost = 0.0
    for m in re.finditer(r"\b[a-z0-9]{4,}\b", query.lower()):
        if m.group() in fn:
            boost += 0.035
    return min(boost, 0.14)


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
    # Full Qdrant payload when available (router RAG post-filters need doc_type, clause_topic, etc.)
    payload: Optional[Dict[str, Any]] = None

    def to_citation(self) -> str:
        """Format as citation string."""
        return f"{self.product_name} ({self.product_family}) - {self.document_type.upper()}, Page {self.page_number}"


@dataclass
class SearchMetrics:
    """Metrics from a search operation for cost/latency tracking."""

    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    embedding_latency_ms: int = 0
    search_latency_ms: int = 0
    total_latency_ms: int = 0
    chunks_retrieved: int = 0
    chunks_after_rerank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "embedding_tokens": self.embedding_tokens,
            "embedding_cost_usd": self.embedding_cost_usd,
            "embedding_latency_ms": self.embedding_latency_ms,
            "search_latency_ms": self.search_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "chunks_retrieved": self.chunks_retrieved,
            "chunks_after_rerank": self.chunks_after_rerank,
        }


# Gemini embedding pricing (per token) as of Jan 2025
# gemini-embedding-001: Free tier up to 1500 requests/min, then $0.00001 per 1K tokens
# For tracking purposes, we'll use the paid rate
EMBEDDING_PRICING = {
    "models/gemini-embedding-001": 0.00000001,  # $0.00001 per 1K tokens = $0.00000001 per token
    "models/text-embedding-004": 0.00000001,
}
# OpenAI text-embedding-3-large ~$0.13 / 1M tokens (order-of-magnitude for logging)
_OPENAI_EMBED_COST_PER_TOKEN = 0.13 / 1_000_000


class HybridSearch:
    """Hybrid search combining dense (semantic) and sparse (BM25) vectors."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION_NAME,  # Updated to V2 collection
        qdrant_url: Optional[str] = None,
        qdrant_path: Optional[str] = None,
    ):
        """Initialize hybrid search.

        Args:
            collection_name: Qdrant collection name.
            qdrant_url: URL for remote Qdrant server.
            qdrant_path: Path to local Qdrant storage.
        """
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME

        conn = connect_qdrant(qdrant_url=qdrant_url, qdrant_path=qdrant_path)
        self.client = conn.client
        self.connection_mode = conn.mode
        self.connection_info = conn.info

        # Dense query embeddings (may differ from LLM_PROVIDER; see EMBEDDING_PROVIDER)
        self.dense_embeddings = create_langchain_dense_embeddings()
        self._dense_embed_provider = retrieval_embedding_provider()

        # Initialize sparse embeddings (BM25)
        self.sparse_embeddings = SparseTextEmbedding(model_name="Qdrant/bm25")

        logger.info(
            "Initialized hybrid search for collection: %s (dense embeddings: %s)",
            collection_name,
            self._dense_embed_provider,
        )

    def _expand_query(self, query: str) -> str:
        """Expand query with relevant keywords for better BM25 matching.

        Args:
            query: Original query text.

        Returns:
            Expanded query with additional keywords.
        """
        query_lower = query.lower()
        expansions = []

        for pattern, keywords in QUERY_EXPANSIONS.items():
            if re.search(pattern, query_lower):
                expansions.extend(keywords)

        if expansions:
            # Add unique expansions to the query
            unique_expansions = list(dict.fromkeys(expansions))
            expanded = f"{query} {' '.join(unique_expansions)}"
            logger.debug("Query expanded: '%s' -> '%s'", query, expanded)
            return expanded

        return query

    @staticmethod
    def _merge_doc_type_boost(boosts: dict, doc_type: str, boost: float) -> None:
        """Merge a doc_type boost into the aggregate dict."""
        if boost >= 0:
            boosts[doc_type] = max(boosts.get(doc_type, 0.0), boost)
            return
        current = boosts.get(doc_type, 0.0)
        if current >= 0:
            boosts[doc_type] = boost
        else:
            boosts[doc_type] = min(current, boost)

    def _get_doc_type_boosts(self, query: str) -> dict:
        """Get document type boost factors based on query patterns.

        Args:
            query: Search query text.

        Returns:
            Dictionary mapping document types to boost factors.
        """
        query_lower = query.lower()
        boosts = {}

        for pattern, doc_boosts in DOC_TYPE_BOOST_PATTERNS.items():
            if re.search(pattern, query_lower):
                for doc_type, boost in doc_boosts.items():
                    # For positive boosts, use max; for penalties, use min (most severe)
                    self._merge_doc_type_boost(boosts, doc_type, float(boost))

        return boosts

    def _extract_product_name_from_query(self, query: str) -> Optional[str]:
        """Extract product name mentioned in the query.

        Args:
            query: Search query text.

        Returns:
            Extracted product name or None.
        """
        query_lower = query.lower()

        # Known product name patterns (ordered by specificity - longer names first)
        known_products = [
            "one pure elegance soft",
            "style color smart shine",
            "style power bright shine",
            "calista neo star shine",
            "allwood melamine ultra clear",
            "allwood italian pu clear gloss",
            "allwood italian pu clear matt",
            "allwood italian pu white gloss",
            "allwood italian pu white matt",
            "style color fresh",
            "style color smart",
            "style power bright",
            "style power fit",
            "style cover max",
            "one pure elegance",
            "one pure legend",
            "one true life",
            "one true vision",
            "calista ever clear matt",
            "calista ever clear",
            "calista ever wash",
            "calista neo star",
            "calista perfect choice",
            "calista sparkle",
            "allwood melamine",
            "allwood softtouch",
            "allwood pu interior",
            "allwood wood filler",
            "alldry wall",
        ]

        for product in known_products:
            if product in query_lower:
                return product

        # Prime line SKUs (d20, e10, …) — matches hybrid_classifier._resolve_prime_line_sku
        m = re.search(r"\b(?:prime\s+)?([deinb])(\d{1,2})\b", query_lower)
        if m:
            return f"prime {m.group(1)}{m.group(2)}"

        return None

    def _rerank_results(
        self,
        results: list[SearchResult],
        query: str,
        boost_product_name: Optional[str] = None,
    ) -> list[SearchResult]:
        """Re-rank results by boosting relevant document types and product names.

        Args:
            results: Initial search results.
            query: Original search query.
            boost_product_name: Catalog-resolved name substring to boost (overrides query-only extraction).

        Returns:
            Re-ranked list of SearchResult objects.
        """
        doc_type_boosts = self._get_doc_type_boosts(query)
        product_name = (boost_product_name or "").strip() or self._extract_product_name_from_query(query)
        query_lower = query.lower()

        is_dealer_price_query = bool(re.search(r"\bdealer\s+price\b|\bdpl\b", query_lower))

        # Apply boosts and re-sort
        boosted_results = []
        for result in results:
            boost = 0.0

            # Document type boost
            boost += doc_type_boosts.get(result.document_type, 0)

            boost += _filename_overlap_boost(query, result.file_name)

            # Product name boost - CRITICAL for accuracy
            if product_name:
                result_product_lower = result.product_name.lower()
                if product_name in result_product_lower:
                    # Strong boost for exact product match
                    boost += 0.35
                    logger.debug(
                        "Product name boost +0.35 for '%s' matching '%s'",
                        result.product_name,
                        product_name,
                    )

            if is_dealer_price_query:
                boost += self._dealer_price_content_boost(result.text)

            # Penalty for generic catalog documents when specific product is queried
            if product_name and "flip book" in result.product_name.lower():
                boost -= 0.25
                logger.debug(
                    "Catalog penalty -0.25 for '%s' (specific product '%s' queried)",
                    result.product_name,
                    product_name,
                )

            # Penalty for generic "Speak ACMESALES" training documents
            if "speak acmesales" in result.product_name.lower():
                boost -= 0.15

            boosted_score = result.score + boost

            # Create new result with boosted score
            boosted_result = SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=boosted_score,
                product_name=result.product_name,
                document_type=result.document_type,
                page_number=result.page_number,
                access_level=result.access_level,
                product_family=result.product_family,
                version=result.version,
                file_name=result.file_name,
                payload=getattr(result, "payload", None),
            )
            boosted_results.append(boosted_result)

        # Sort by boosted score descending
        boosted_results.sort(key=lambda x: x.score, reverse=True)

        if doc_type_boosts or product_name:
            logger.debug(
                "Re-ranked results with doc_type boosts: %s, product_name: %s",
                {k: f"+{v:.2f}" for k, v in doc_type_boosts.items()},
                product_name,
            )

        return boosted_results

    @staticmethod
    def _dealer_price_content_boost(text: str) -> float:
        """Boost hits that contain actual dealer pricing content (DPL tables)."""
        if not text:
            return 0.0
        text_lower = text.lower()
        if re.search(r"\bdpl\s*[:=]\s*[₹\d]", text_lower):
            return 0.50
        if "dealer price list" in text_lower:
            return 0.40
        return 0.0

    def search(
        self,
        query: str,
        persona: str = settings.PERSONA_DEALER,
        limit: int = settings.TOP_K_RESULTS,
        override_doc_types: Optional[list[str]] = None,
        comparison_families: Optional[list[str]] = None,
        return_metrics: bool = False,
        catalog_product_name: Optional[str] = None,
        catalog_product_family: Optional[str] = None,
    ) -> List[SearchResult] | Tuple[List[SearchResult], SearchMetrics]:
        """Search using hybrid (dense + sparse) with RRF fusion.

        Args:
            query: Search query text.
            persona: User persona for RBAC filtering.
            limit: Maximum number of results.
            override_doc_types: If provided, override the intent-based doc type filter.
                               Used for progressive filter broadening on retry.
            comparison_families: Product families to filter by for comparison queries.
            return_metrics: If True, return (results, metrics) tuple for cost tracking.

        Returns:
            List of SearchResult objects, or tuple (results, SearchMetrics) if return_metrics=True.

        Raises:
            SearchError: If search fails.
        """
        try:
            # Step 1: Classify query intent using Hybrid Classifier (Rule + Semantic)
            # Industry-standard: Filter by document type BEFORE search, not after
            classifier = get_hybrid_classifier()
            classification = classifier.classify(query)

            # Override comparison_families if passed from state (from classify_node)
            if comparison_families:
                classification.comparison_families = comparison_families

            boost_for_rerank: Optional[str] = None
            if (catalog_product_name or "").strip():
                from dataclasses import replace

                pn = catalog_product_name.strip()
                fam_raw = (catalog_product_family or "").strip().lower()
                fam = fam_raw or classification.product_family
                classification = replace(
                    classification,
                    product_name=pn,
                    product_family=fam,
                )
                boost_for_rerank = pn
                logger.info(
                    "Hybrid search: catalog product override name=%s family=%s",
                    pn,
                    fam,
                )

            logger.info(
                "Query intent: %s (confidence=%.2f, product=%s, method=%s, override_docs=%s)",
                classification.intent.value,
                classification.confidence,
                classification.product_name,
                classification.source,
                override_doc_types,
            )

            # Expand query for better BM25 keyword matching
            expanded_query = self._expand_query(query)

            # Track embedding time and cost
            embedding_start = time.time()

            _embed_model_key = dense_embedding_model_key()
            dense_embedding = cached_embed_query(
                self.dense_embeddings,
                query,
                model_key=_embed_model_key,
                truncate_to=settings.EMBEDDING_DIMENSION,
            )

            embedding_latency_ms = int((time.time() - embedding_start) * 1000)

            # Estimate embedding tokens (rough approximation: ~4 chars per token)
            embedding_tokens = len(query) // 4 + 1

            # Calculate embedding cost (rough; for telemetry)
            if self._dense_embed_provider == "google":
                embedding_pricing = EMBEDDING_PRICING.get(_embed_model_key, 0.00000001)
            else:
                embedding_pricing = _OPENAI_EMBED_COST_PER_TOKEN
            embedding_cost_usd = embedding_tokens * embedding_pricing

            # Generate sparse query embedding (BM25) - use EXPANDED query (local, no cost)
            sparse_embeddings = list(self.sparse_embeddings.embed([expanded_query]))
            sparse_embedding = sparse_embeddings[0]
            sparse_vector = SparseVector(
                indices=sparse_embedding.indices.tolist(),
                values=sparse_embedding.values.tolist(),
            )

            # Step 2: Build combined filter (RBAC + Intent-based document type)
            # Use override_doc_types if provided (from retry with broadened filter)
            query_filter = self._build_intent_filter(
                persona, classification, override_doc_types=override_doc_types
            )

            # Prefetch more candidates for better fusion
            prefetch_limit = limit * 4  # Get more candidates for RRF

            # IMPORTANT: Retrieve MORE results than limit to allow product boosting
            # to surface the correct product even if it ranks lower initially
            # When a product name is mentioned, we need to search deeper
            retrieval_limit = limit * 3 if classification.product_name else limit

            # Execute hybrid search with RRF fusion
            _t_q = time.perf_counter()
            _ef = int(getattr(settings, "QDRANT_HNSW_EF_SEARCH", 72) or 72)
            _ef = max(8, min(512, _ef))
            _qsp = SearchParams(hnsw_ef=_ef)
            try:
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        # Dense (semantic) search
                        Prefetch(
                            query=dense_embedding,
                            using=self.DENSE_VECTOR_NAME,
                            limit=prefetch_limit,
                            filter=query_filter,
                            params=_qsp,
                        ),
                        # Sparse (BM25 keyword) search
                        Prefetch(
                            query=sparse_vector,
                            using=self.SPARSE_VECTOR_NAME,
                            limit=prefetch_limit,
                            filter=query_filter,
                            params=_qsp,
                        ),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion
                    limit=retrieval_limit,  # Get more candidates for product boosting
                    with_payload=True,
                    search_params=_qsp,
                )
            finally:
                from backend.app.kb.pipeline_timings import record_qdrant_query_ms

                record_qdrant_query_ms(int((time.perf_counter() - _t_q) * 1000))

            # Convert to SearchResult objects
            search_results = []
            for result in results.points:
                payload = result.payload
                payload_dict = dict(payload) if isinstance(payload, dict) else {}
                search_results.append(
                    SearchResult(
                        chunk_id=payload_dict.get("chunk_id", ""),
                        text=payload_dict.get("text", ""),
                        score=result.score,
                        product_name=payload_dict.get("product_name", "Unknown"),
                        document_type=payload_dict.get("document_type", "unknown"),
                        page_number=payload_dict.get("page_number", 0),
                        access_level=payload_dict.get("access_level", "public"),
                        product_family=payload_dict.get("product_family", "unknown"),
                        version=payload_dict.get("version", "1.0"),
                        file_name=payload_dict.get("file_name")
                        or payload_dict.get("document_id")
                        or "",
                        payload=payload_dict or None,
                    )
                )

            # Step 3: Cross-encoder rerank on a wider pool, then intent/product/filename boosts
            reranker = get_reranker()
            rerank_start = time.time()
            _pool_cap = int(getattr(settings, "RERANK_CANDIDATE_POOL_MAX", 36) or 36)
            pool = min(len(search_results), max(16, min(80, _pool_cap)))
            to_rerank = search_results[:pool]
            reranked_results = reranker.rerank(
                query=query,
                results=to_rerank,
                top_k=pool,
            )
            rerank_latency_ms = int((time.time() - rerank_start) * 1000)
            logger.info("FlashRank reranking took %dms", rerank_latency_ms)

            final_results = self._rerank_results(
                reranked_results, query, boost_product_name=boost_for_rerank
            )[:limit]

            # Calculate total search latency
            total_latency_ms = int((time.time() - embedding_start) * 1000)
            search_latency_ms = total_latency_ms - embedding_latency_ms

            logger.info(
                "Hybrid search with intent filtering: query='%s', intent=%s, results=%d, "
                "embedding_cost=$%.8f, embedding_latency=%dms",
                query[:50],
                classification.intent.value,
                len(final_results),
                embedding_cost_usd,
                embedding_latency_ms,
            )

            if return_metrics:
                metrics = SearchMetrics(
                    embedding_tokens=embedding_tokens,
                    embedding_cost_usd=embedding_cost_usd,
                    embedding_latency_ms=embedding_latency_ms,
                    search_latency_ms=search_latency_ms,
                    total_latency_ms=total_latency_ms,
                    chunks_retrieved=len(search_results),
                    chunks_after_rerank=len(final_results),
                )
                return final_results, metrics

            return final_results

        except Exception as e:
            raise SearchError(f"Hybrid search failed: {e}")

    def hyde_search(
        self,
        query: str,
        persona: str = settings.PERSONA_DEALER,
        limit: int = settings.TOP_K_RESULTS,
    ) -> List[SearchResult]:
        """Perform search using Hypothetical Document Embeddings (HyDE).

        Generates a hypothetical answer using the LLM, then uses that answer's
        embedding for retrieval. Improves retrieval for zero-shot or complex queries.

        Args:
            query: User query.
            persona: User persona.
            limit: Max results.

        Returns:
            List of search results.
        """
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            logger.info("Generating HyDE document for query: '%s'", query)
            
            # 1. Generate hypothetical document
            llm = ChatGoogleGenerativeAI(
                model=settings.LLM_MODEL,
                google_api_key=settings.GOOGLE_API_KEY,
                temperature=0.7, # Higher temp for creativity
            )
            
            # Prompt to hallucinate a plausible answer (PIS/Technical style)
            # We want it to look like the target document (e.g. detailed specs)
            prompt = (
                f"Write a detailed technical product specification or warranty clause "
                f"that effectively answers this question: '{query}'. "
                f"Use precise technical terminology relevant to paints and coatings. "
                f"Do not refuse or explain, just write the document content."
            )
            
            response = llm.invoke(prompt)
            hypothetical_doc = response.content
            logger.info("HyDE generated doc length: %d chars", len(hypothetical_doc))
            
            # 2. Search using the hypothetical document as the query
            # We use the standard search but pass the full hypothetical doc
            # This aligns the vector space better than the short query
            results = self.search(
                query=hypothetical_doc, # Use generated text for dense retrieval
                persona=persona,
                limit=limit, 
                # Note: We might want to pass the original query for reranking logic?
                # Currently _rerank_results uses the query arg passed here.
                # Ideally: Search with HyDE vector, but rerank with ORIGINAL query.
                # However, our search() does both. 
                # Optimization: Duplicate search() logic or subclass it. 
                # For MVP: Re-calling rerank with original query manually below.
            )
            
            # 3. Re-Rank with ORIGINAL query (Critical Step)
            # The hypothetical doc got us the candidates, but relevance is determined by the actual query
            if results:
                reranker = get_reranker()
                reranked = reranker.rerank(query, results, top_k=limit)
                return reranked
                
            return results

        except Exception as e:
            logger.error("HyDE search failed: %s", e)
            # Fallback to normal search
            return self.search(query, persona, limit)

    def multi_query_search(
        self,
        query: str,
        persona: str = settings.PERSONA_DEALER,
        limit: int = settings.TOP_K_RESULTS,
    ) -> List[SearchResult]:
        """Perform Multi-Query Expansion search.
        
        Generates variations of the user query and fuses results.
        Improves recall for ambiguous queries.
        """
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            logger.info("Generating query variations for: '%s'", query)
            
            llm = ChatGoogleGenerativeAI(
                model=settings.LLM_MODEL,
                google_api_key=settings.GOOGLE_API_KEY,
                temperature=0.5,
            )
            
            prompt = (
                f"Generate 3 different search queries that mean the same thing as: '{query}'. "
                f"Focus on different technical keywords or phrasings. "
                f"Return only the 3 queries, separated by newlines."
            )
            
            response = llm.invoke(prompt)
            variations = [v.strip() for v in response.content.split('\n') if v.strip()]
            all_queries = [query] + variations[:3]
            
            logger.info("Multi-query variations: %s", all_queries)
            
            # Execute searches in parallel (could use asyncio.gather if async)
            all_results = []
            seen_chunk_ids = set()
            
            for q in all_queries:
                # Get more results per query to ensure diversity
                res = self.search(q, persona, limit=limit)
                for r in res:
                    if r.chunk_id not in seen_chunk_ids:
                        all_results.append(r)
                        seen_chunk_ids.add(r.chunk_id)
            
            # Rerank the combined pool against the ORIGINAL query
            if all_results:
                reranker = get_reranker()
                _rr_cap = int(getattr(settings, "RERANK_CANDIDATE_POOL_MAX", 36) or 36)
                _dedupe_cap = max(24, min(100, _rr_cap * 2))
                if len(all_results) > _dedupe_cap:
                    all_results = all_results[:_dedupe_cap]
                # Rerank the combined pool down to top_k
                final_results = reranker.rerank(query, all_results, top_k=limit)
                return final_results
                
            return []
            
        except Exception as e:
            logger.error("Multi-query search failed: %s", e)
            return self.search(query, persona, limit)

    def _build_intent_filter(
        self, persona: str, classification, override_doc_types: Optional[list[str]] = None
    ) -> Optional[Filter]:
        """Build combined filter with RBAC + intent-based document type.

        Industry-standard approach: Filter by document type BEFORE retrieval
        based on query intent classification.

        Args:
            persona: User persona for RBAC.
            classification: ClassificationResult with intent.
            override_doc_types: If provided, use this list instead of intent-based filter.
                               Used for progressive filter broadening on retry.

        Returns:
            Combined Qdrant Filter object.
        """
        conditions = []

        # RBAC filter
        if persona == settings.PERSONA_DEALER:
            conditions.append(
                FieldCondition(
                    key="access_level",
                    match=MatchAny(any=[settings.ACCESS_LEVEL_PUBLIC, settings.ACCESS_LEVEL_DEALER_RESTRICTED]),
                )
            )

        # If override_doc_types provided (from retry with broadened filter), use it
        if override_doc_types is not None:
            return self._build_override_intent_filter(conditions, classification, override_doc_types)

        # Intent-based document type filter using new QueryIntent enum
        if classification.intent == QueryIntent.PIS:
            # Filter to PIS documents for product info queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pis", "brochure"]),  # Allow brochures too
                )
            )
            logger.debug("Applied PIS document type filter")
        elif classification.intent == QueryIntent.WARRANTY:
            # Filter to WARRANTY documents for warranty queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="warranty"),
                )
            )
            logger.debug("Applied WARRANTY document type filter")
        elif classification.intent == QueryIntent.BROCHURE:
            # Filter to BROCHURE documents for brand overview queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="brochure"),
                )
            )
            logger.debug("Applied BROCHURE document type filter")
        elif classification.intent == QueryIntent.PRICING:
            # Filter to PRICING and TRAINING documents for price queries
            # Training docs contain dealer price lists
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pricing", "training"]),
                )
            )
            logger.debug("Applied PRICING document type filter")
        elif classification.intent == QueryIntent.COMPARISON:
            # Comparison queries need access to multiple product types
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pis", "brochure"]),
                )
            )
            # CRITICAL: For comparison queries, filter by the specific product families
            # mentioned in the query to avoid retrieving irrelevant products
            if classification.comparison_families and len(classification.comparison_families) >= 2:
                conditions.append(
                    FieldCondition(
                        key="product_family",
                        match=MatchAny(any=classification.comparison_families),
                    )
                )
                logger.debug(
                    "Applied COMPARISON filter: doc_types=%s, families=%s",
                    ["pis", "brochure"],
                    classification.comparison_families
                )
            else:
                logger.debug("Applied COMPARISON document type filter (no family filter)")
        elif classification.intent == QueryIntent.COMPETITOR:
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="flipbook_competitor"),
                )
            )
            logger.debug("Applied COMPETITOR document type filter (flipbook_competitor)")
        elif classification.intent == QueryIntent.PITCH:
            # Pitch: training/pricing docs + PIS + warranty + competitor flipbook (synthesize pitch from any)
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=[
                        "training", "pricing", "brochure", "pis",
                        "warranty", "flipbook_competitor",
                    ]),
                )
            )
            logger.debug(
                "Applied PITCH document type filter (training, pricing, brochure, pis, warranty, flipbook_competitor)"
            )
        elif classification.intent == QueryIntent.TECHNICAL:
            # Certificates, TDS, MSDS, warranty
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["tds", "msds", "warranty"]),
                )
            )
            logger.debug("Applied TECHNICAL document type filter (tds, msds, warranty)")
        # For GENERAL intent, no document type filter (search all)

        # When a specific product is detected, restrict to that product's family so we
        # don't return a different brand family (e.g. Prime when user asked for One Pure Elegance)
        if classification.product_name and classification.product_family and classification.product_family != "acme_paints":
            fam = classification.product_family
            # Match both casing styles (index may store "One" or "one")
            family_values = [fam, fam.title()] if fam != fam.title() else [fam]
            conditions.append(
                FieldCondition(
                    key="product_family",
                    match=MatchAny(any=family_values),
                )
            )
            logger.debug(
                "Applied product scope filter: product_family=%s (product=%s)",
                family_values,
                classification.product_name,
            )

        if conditions:
            return Filter(must=conditions)
        return None

    @staticmethod
    def _build_override_intent_filter(
        conditions: list,
        classification: Any,
        override_doc_types: list[str],
    ) -> Optional[Filter]:
        """Build filter for retry-time overrides (doc types are passed explicitly)."""
        if override_doc_types:
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=override_doc_types),
                )
            )
            logger.debug("Using OVERRIDE doc type filter: %s", override_doc_types)
        else:
            # Empty list means no doc type filter (search all)
            logger.debug("No doc type filter (broadened to ALL)")

        fams = getattr(classification, "comparison_families", None) or []
        if len(fams) >= 2:
            conditions.append(
                FieldCondition(
                    key="product_family",
                    match=MatchAny(any=fams),
                )
            )
            logger.debug("Applied comparison family filter: %s", fams)

        return Filter(must=conditions) if conditions else None

    def _boost_product_matches(
        self, results: list[SearchResult], product_name: Optional[str]
    ) -> list[SearchResult]:
        """Boost results that match the product name mentioned in query.

        Lightweight post-processing to prioritize matching products.

        Args:
            results: List of search results.
            product_name: Product name extracted from query (if any).

        Returns:
            Re-sorted list with product matches boosted.
        """
        if not product_name or not results:
            return results

        boosted_results = []
        for result in results:
            boost = 0.0
            result_product_lower = result.product_name.lower()

            # Boost for product name match (strong boost to ensure correct product ranks #1)
            if product_name in result_product_lower:
                boost += 0.5

            # Penalty for generic catalog documents
            if "flip book" in result_product_lower:
                boost -= 0.2
            if "speak acmesales" in result_product_lower:
                boost -= 0.15

            boosted_score = result.score + boost

            boosted_result = SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=boosted_score,
                product_name=result.product_name,
                document_type=result.document_type,
                page_number=result.page_number,
                access_level=result.access_level,
                product_family=result.product_family,
                version=result.version,
                file_name=result.file_name,
                payload=getattr(result, "payload", None),
            )
            boosted_results.append(boosted_result)

        # Sort by boosted score
        boosted_results.sort(key=lambda x: x.score, reverse=True)

        return boosted_results

    def get_retrieval_confidence(self, results: list[SearchResult], query: str = None, query_type: str = None) -> float:
        """Calculate retrieval confidence from search results.

        Uses a calibrated approach based on empirical score distributions:
        - Product-boosted scores (0.5+) indicate good retrieval
        - Large gap between #1 and #2 indicates clear winner
        - Scores above 0.7 with product boost are high confidence
        - Brand/overview queries get a confidence boost when brochure results match

        Args:
            results: List of search results.
            query: Optional query string (for logging).
            query_type: Optional LLM-classified query type (brand_overview, product_specific, etc.)

        Returns:
            Retrieval confidence score (0-1).
        """
        if not results:
            return 0.0

        top_score = results[0].score

        # Base confidence from score
        # - Scores >= 1.0 (strong product match + good RRF): 80%+ confidence
        # - Scores >= 0.7 (product match): 65%+ confidence
        # - Scores >= 0.5 (decent RRF): 55%+ confidence
        # - Lower scores: proportionally lower confidence
        if top_score >= 1.0:
            base_confidence = 0.80 + (top_score - 1.0) * 0.15  # 80-95%
        elif top_score >= 0.7:
            base_confidence = 0.65 + (top_score - 0.7) * 0.5  # 65-80%
        elif top_score >= 0.5:
            base_confidence = 0.55 + (top_score - 0.5) * 0.5  # 55-65%
        else:
            base_confidence = top_score * 1.1  # 0-55%

        # Bonus for clear winner (large gap to #2)
        if len(results) >= 2:
            gap = results[0].score - results[1].score
            gap_bonus = min(gap * 0.2, 0.15)  # Up to 15% bonus
        else:
            gap_bonus = 0.0

        # Bonus for brand/overview queries with brochure results
        query_type_bonus = 0.0
        if query_type == "brand_overview":
            brochure_count = sum(1 for r in results[:3] if r.document_type == "brochure")
            if brochure_count >= 2:
                query_type_bonus = 0.10
                logger.debug("Brand/overview query with %d brochure results, adding %.2f bonus",
                           brochure_count, query_type_bonus)

        # Bonus when we have enough chunks (avoid unnecessary retries)
        enough_chunks_bonus = 0.05 if len(results) >= 8 else 0.0

        confidence = min(base_confidence + gap_bonus + query_type_bonus + enough_chunks_bonus, 1.0)

        logger.debug(
            "Confidence: top_score=%.4f, base=%.4f, gap=%.4f, query_type=%.4f, chunks_bonus=%.4f, final=%.4f",
            top_score, base_confidence, gap_bonus, query_type_bonus, enough_chunks_bonus, confidence
        )

        return confidence


# HybridSearch cache keyed by collection name (avoids re-init; supports non-default RAG collections)
_hybrid_search_instances: Dict[str, HybridSearch] = {}


def get_hybrid_search(collection_name: Optional[str] = None) -> HybridSearch:
    """Get or create HybridSearch for the given collection (default: settings.QDRANT_COLLECTION_NAME).

    Caching avoids re-initializing embedding models on every search.
    """
    base = (collection_name or settings.QDRANT_COLLECTION_NAME) or ""
    key = f"{base}\x1f{retrieval_embedding_provider()}"
    inst = _hybrid_search_instances.get(key)
    if inst is None:
        inst = HybridSearch(collection_name=key)
        _hybrid_search_instances[key] = inst
    return inst
