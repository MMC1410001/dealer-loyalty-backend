"""Cross-encoder reranking using FlashRank for improved retrieval accuracy.

FlashRank is an industry-standard, lightweight cross-encoder reranker that:
- Runs on CPU (no GPU required)
- Has minimal dependencies (no PyTorch/Transformers)
- Uses ms-marco trained models for high accuracy
- Adds ~50-200ms latency for reranking

Reference: https://github.com/PrithivirajDamodaran/FlashRank
"""

import logging
from typing import Optional

from flashrank import Ranker, RerankRequest

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)


class FlashRankReranker:
    """Cross-encoder reranker using FlashRank.

    Uses ms-marco-MiniLM-L-12-v2 model which provides excellent
    balance of accuracy and speed for document reranking.
    """

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: Optional[str] = None,
    ):
        """Initialize the FlashRank reranker.

        Args:
            model_name: Name of the ranking model. Options:
                - "ms-marco-MiniLM-L-12-v2" (default, best accuracy)
                - "ms-marco-TinyBERT-L-2-v2" (faster, slightly less accurate)
            cache_dir: Directory to cache the model.
        """
        self.model_name = model_name

        # Set default cache directory if not provided
        if cache_dir is None:
            from pathlib import Path
            cache_dir = str(Path.home() / ".cache" / "flashrank")

        # Initialize FlashRank ranker
        self.ranker = Ranker(model_name=model_name, cache_dir=cache_dir)

        logger.info(
            "Initialized FlashRank reranker with model: %s",
            model_name,
        )

    def rerank(
        self,
        query: str,
        results: list,
        top_k: int = settings.TOP_K_RESULTS,
    ) -> list:
        """Rerank search results using cross-encoder scoring.

        Args:
            query: User's search query.
            results: List of SearchResult objects from initial retrieval.
            top_k: Number of top results to return after reranking.

        Returns:
            Reranked list of SearchResult objects.
        """
        if not results:
            return results

        # Prepare passages for FlashRank
        # FlashRank expects list of dicts with 'id' and 'text' keys
        passages = []
        cap = max(400, int(getattr(settings, "RERANK_PASSAGE_MAX_CHARS", 1400) or 1400))
        for i, result in enumerate(results):
            # Include metadata in the text for better context (filename helps keyword + product routing)
            fn = getattr(result, "file_name", None) or ""
            file_line = f"File: {fn}\n" if fn else ""
            body = result.text or ""
            if len(body) > cap:
                body = body[:cap] + "\n[...]"
            passage_text = (
                f"{file_line}Product: {result.product_name}\n"
                f"Document Type: {result.document_type}\n\n{body}"
            )
            passages.append({
                "id": i,
                "text": passage_text,
                "meta": {
                    "original_result": result,
                    "original_score": result.score,
                }
            })

        # Create rerank request
        rerank_request = RerankRequest(query=query, passages=passages)

        # Perform reranking
        reranked = self.ranker.rerank(rerank_request)

        # Convert back to SearchResult objects with updated scores
        from backend.src.retrieval.hybrid_search import SearchResult

        reranked_results = []
        for item in reranked[:top_k]:
            original_result = item["meta"]["original_result"]
            rerank_score = item["score"]  # FlashRank relevance score

            # Create new result with reranked score
            # We use the rerank score directly as it's more meaningful
            new_result = SearchResult(
                chunk_id=original_result.chunk_id,
                text=original_result.text,
                score=rerank_score,
                product_name=original_result.product_name,
                document_type=original_result.document_type,
                page_number=original_result.page_number,
                access_level=original_result.access_level,
                product_family=original_result.product_family,
                version=original_result.version,
                file_name=getattr(original_result, "file_name", "") or "",
                payload=getattr(original_result, "payload", None),
            )
            reranked_results.append(new_result)

            logger.debug(
                "Reranked: '%s' (%s) - original=%.4f, rerank=%.4f",
                original_result.product_name,
                original_result.document_type,
                original_result.score,
                rerank_score,
            )

        logger.info(
            "FlashRank reranked %d results for query '%s', returning top %d",
            len(results),
            query[:50],
            len(reranked_results),
        )

        return reranked_results


# Singleton instance for efficiency (model loaded once)
_reranker_instance: Optional[FlashRankReranker] = None


def get_reranker() -> FlashRankReranker:
    """Get or create the singleton FlashRank reranker instance.

    Returns:
        FlashRankReranker instance.
    """
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = FlashRankReranker()
    return _reranker_instance
