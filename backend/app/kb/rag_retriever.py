# backend/app/kb/rag_retriever.py
"""
Filter-first RAG retriever using Qdrant.
Filters by product (baseproduct_id or product_id/product_name) and doc_type by intent.
Returns chunks with citations: file_name and page_start-page_end.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# Use existing settings when running in backend; avoid hard dependency on backend.src in case of standalone app
try:
    from backend.src.config.settings import settings
    _QDRANT_URL = settings.QDRANT_URL
    _QDRANT_API_KEY = settings.QDRANT_API_KEY
    _QDRANT_COLLECTION = settings.QDRANT_COLLECTION_NAME
    _QDRANT_VECTOR_NAME = getattr(settings, "QDRANT_VECTOR_NAME", None)
    if _QDRANT_VECTOR_NAME is None:
        _QDRANT_VECTOR_NAME = os.getenv("QDRANT_VECTOR_NAME", "")
    # Empty = use collection's default (unnamed) vector; set to e.g. "dense" only if collection has named vectors
    _EMBEDDING_DIM = settings.EMBEDDING_DIMENSION
    _TOP_K = getattr(settings, "TOP_K_RESULTS", 10)
    _RAG_HYBRID_ENABLED = getattr(settings, "RAG_RETRIEVER_USE_HYBRID", True)
except Exception:
    _QDRANT_URL = os.getenv("QDRANT_URL", "")
    _QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
    _QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "acme_paints_improved_v1.0")
    _QDRANT_VECTOR_NAME = os.getenv("QDRANT_VECTOR_NAME", "")  # Empty = default (unnamed) vector
    _EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSION", "3072"))
    _TOP_K = int(os.getenv("TOP_K_RESULTS", "10"))
    _RAG_HYBRID_ENABLED = os.getenv("RAG_RETRIEVER_USE_HYBRID", "true").lower() in ("1", "true", "yes")


@dataclass
class RAGChunk:
    chunk_id: str
    text: str
    score: float
    file_name: str
    page_start: int
    page_end: int
    document_type: str
    product_name: str
    product_family: str
    payload: Dict[str, Any]


def _get_client():
    """Cached Qdrant client (one per process) to avoid repeated connection setup."""
    global _qdrant_client
    if _qdrant_client is None:
        with _client_lock:
            if _qdrant_client is None:
                from qdrant_client import QdrantClient

                url = (_QDRANT_URL or "").strip()
                if url:
                    _qdrant_client = QdrantClient(
                        url=url,
                        api_key=_QDRANT_API_KEY or None,
                        timeout=90,
                    )
                else:
                    try:
                        from backend.src.config.settings import settings as _s

                        local_path = str(_s.QDRANT_PATH)
                        timeout = int(getattr(_s, "QDRANT_TIMEOUT", 90))
                    except Exception:
                        local_path = os.getenv("QDRANT_LOCAL_PATH", "data/qdrant_db")
                        timeout = 90
                    _qdrant_client = QdrantClient(path=local_path, timeout=timeout)
    return _qdrant_client


_qdrant_client = None
_client_lock = threading.Lock()


def _qdrant_search_params_kw() -> Dict[str, Any]:
    """Latency-oriented HNSW search params (shared across RAG query_points calls)."""
    try:
        from qdrant_client.http.models import SearchParams
        from backend.src.config.settings import settings as _s

        ef = int(getattr(_s, "QDRANT_HNSW_EF_SEARCH", 72) or 72)
        ef = max(8, min(512, ef))
        return {"search_params": SearchParams(hnsw_ef=ef)}
    except Exception:
        return {}
_embeddings_instance = None
_embeddings_lock = threading.Lock()
# After a hybrid failure (wrong vector names / no sparse), skip hybrid for rest of process to avoid double embed + 400 every call.
_hybrid_broken_for_process = False


def _timed_qdrant_query_points(client: Any, **kwargs: Any) -> Any:
    """Qdrant ``query_points`` with wall time recorded for pipeline metrics."""
    t0 = time.perf_counter()
    try:
        return client.query_points(**kwargs)
    finally:
        from backend.app.kb.pipeline_timings import record_qdrant_query_ms

        record_qdrant_query_ms(int((time.perf_counter() - t0) * 1000))


def _get_embeddings():
    """Cached embeddings instance (one per process) to avoid repeated model init and connection."""
    global _embeddings_instance
    if _embeddings_instance is None:
        with _embeddings_lock:
            if _embeddings_instance is None:
                _embeddings_instance = _create_embeddings()
    return _embeddings_instance


def _create_embeddings():
    """Return dense embeddings for Qdrant (see ``EMBEDDING_PROVIDER`` vs ``LLM_PROVIDER``)."""
    from backend.src.retrieval.embedding_factory import create_langchain_dense_embeddings

    return create_langchain_dense_embeddings()


# Intents where we want multi-page coverage per document (PIS, warranty): fetch more, then expand per file.
FULL_DOCUMENT_INTENTS = frozenset({"PIS", "WARRANTY", "PRODUCT_INFO"})
# For these intents: initial vector search limit, max chunks per file, and total cap.
_EXPAND_POOL_LIMIT = 60
_MAX_CHUNKS_PER_FILE = 20
_EXPAND_TOTAL_CAP = 50

# Intent -> doc_type filter. Comparison split into three: internal (PIS+brochure), competitor (flipbook+mapping), warranty (warranty docs + warranty_comparison).
def _filename_overlap_boost(query: str, file_name: str) -> float:
    """Boost dense scores when query tokens match the source file name (router RAG path is dense-only)."""
    if not file_name or not query:
        return 0.0
    fn = file_name.lower()
    boost = 0.0
    for m in re.finditer(r"\b[a-z0-9]{4,}\b", query.lower()):
        if m.group() in fn:
            boost += 0.035
    return min(boost, 0.14)


DOC_TYPE_BY_INTENT = {
    "BROCHURE": ["brochure", "BROCHURE"],
    "WARRANTY": ["warranty", "WARRANTY"],
    "PRODUCT_INFO": ["pis", "brochure", "PIS", "BROCHURE"],
    "PIS": ["pis", "PIS"],
    "PITCH": ["pricing", "training", "pitch", "PRICING", "TRAINING", "PITCH"],
    "CERTIFICATION": ["tds", "msds", "certification", "TDS", "MSDS", "CERTIFICATION"],
    "INTERNAL_COMPARISON": ["pis", "brochure", "PIS", "BROCHURE"],
    "COMPETITOR_COMPARISON": [
        "flipbook", "flipbook_competitor", "flipbook_prime", "competition_mapping",
        "FLIPBOOK", "competitor",
    ],
    "WARRANTY_COMPARISON": ["warranty", "WARRANTY", "warranty_comparison"],
    "REWARDS": ["reward_summary_comparison", "schemes_rewards_program", "heroes_reward", "rewards_program", "reward"],
    "SHADES_BASES": ["shades_bases_comparison", "shades_bases"],
    "GENERAL": [],  # no filter
}


def _finalize_retrieved_chunks(
    out: List[RAGChunk],
    query: str,
    intent: Optional[str],
    top_k: int,
    use_expand: bool,
    *,
    apply_filename_overlap: bool,
) -> List[RAGChunk]:
    """Shared post-retrieval: optional filename overlap boost, warranty boosts, per-file expand, caps."""
    log = logging.getLogger(__name__)
    if apply_filename_overlap:
        for c in out:
            c.score = float(c.score) + _filename_overlap_boost(query, c.file_name)

    if intent == "WARRANTY" and any(
        w in query.lower() for w in ["exclusion", "process", "duration", "how long", "claim"]
    ):
        for c in out:
            if (c.payload.get("clause_topic") or "").lower() in [
                "exclusion", "process", "duration", "claim",
            ]:
                c.score = c.score + 0.1

    if use_expand and out:
        by_file: Dict[str, List[RAGChunk]] = defaultdict(list)
        for c in out:
            by_file[c.file_name].append(c)
        expanded: List[RAGChunk] = []
        for _fn, chunks in by_file.items():
            by_page = sorted(
                chunks,
                key=lambda c: (getattr(c, "page_start", 0) or 0, getattr(c, "page_end", 0) or 0),
            )
            expanded.extend(by_page[:_MAX_CHUNKS_PER_FILE])
        file_best: Dict[str, float] = {}
        for c in expanded:
            fn = c.file_name
            if fn not in file_best or c.score > file_best[fn]:
                file_best[fn] = c.score
        expanded.sort(
            key=lambda c: (
                -(file_best.get(c.file_name, 0)),
                c.file_name,
                getattr(c, "page_start", 0) or 0,
            ),
        )
        out = expanded[:_EXPAND_TOTAL_CAP]
    else:
        out.sort(key=lambda x: -x.score)
        out = out[:top_k]

    empty_count = sum(1 for c in out if not (getattr(c, "text", "") or "").strip())
    if empty_count > 0:
        log.warning(
            "RAG returned %d chunk(s) with empty text (payload may lack 'text'/'content'/'body'). Composer will have no sections. Add chunk body to ingestion payload.",
            empty_count,
        )
    return out


class RAGRetriever:
    """Filter-first Qdrant retrieval with intent-based doc_type and product filters."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        vector_name: Optional[str] = None,
    ):
        self.collection_name = collection_name or _QDRANT_COLLECTION
        self._url = qdrant_url or _QDRANT_URL
        self._api_key = qdrant_api_key or _QDRANT_API_KEY
        # Empty string = collection has single unnamed vector; do not pass using=
        self._vector_name = vector_name if vector_name is not None else _QDRANT_VECTOR_NAME

    def retrieve(
        self,
        query: str,
        intent: Optional[str] = None,
        baseproduct_id: Optional[str] = None,
        product_name: Optional[str] = None,
        top_k: int = _TOP_K,
        persona: str = "dealer",
    ) -> List[RAGChunk]:
        """
        Filter-first retrieval:
        - If product known, filter by baseproduct_id or product_id / product_name (whichever is stored).
        - Filter doc_type by intent: WARRANTY, PRODUCT_INFO/PIS, PITCH, CERTIFICATION.
        - For warranty intent, optionally boost clause_topic when query mentions exclusions/process/duration.
        - When RAG_RETRIEVER_USE_HYBRID is true: dense + sparse (BM25) + RRF + cross-encoder rerank via HybridSearch;
          falls back to dense-only Qdrant query on failure (e.g. collection without sparse vectors).
        """
        use_expand = intent in FULL_DOCUMENT_INTENTS
        search_limit = _EXPAND_POOL_LIMIT if use_expand else top_k

        global _hybrid_broken_for_process
        # HybridSearch queries using="dense" and "sparse". Single-vector collections use an unnamed default — no "dense" name — so hybrid always 400s and wastes an embedding before fallback.
        vector_name_configured = bool((_QDRANT_VECTOR_NAME or "").strip())
        use_hybrid = (
            _RAG_HYBRID_ENABLED
            and not _hybrid_broken_for_process
            and vector_name_configured
        )
        if not vector_name_configured and _RAG_HYBRID_ENABLED:
            logging.getLogger(__name__).debug(
                "RAG: skipping hybrid (QDRANT_VECTOR_NAME unset — collection uses default vector; use dense-only or set QDRANT_VECTOR_NAME=dense for named hybrid collections)."
            )

        if use_hybrid:
            try:
                return self._retrieve_hybrid(
                    query=query,
                    intent=intent,
                    baseproduct_id=baseproduct_id,
                    product_name=product_name,
                    top_k=top_k,
                    persona=persona,
                    use_expand=use_expand,
                    search_limit=search_limit,
                )
            except Exception as e:
                err_l = str(e).lower()
                if "not existing vector name" in err_l or "vector name error" in err_l:
                    _hybrid_broken_for_process = True
                    logging.getLogger(__name__).info(
                        "RAG: hybrid disabled for this process after vector config error; using dense-only. "
                        "Fix collection (dense+sparse) or set RAG_RETRIEVER_USE_HYBRID=false. Error: %s",
                        e,
                    )
                else:
                    logging.getLogger(__name__).warning(
                        "RAG: hybrid retrieval failed; falling back to dense-only. "
                        "Disable hybrid with RAG_RETRIEVER_USE_HYBRID=false if the collection has no sparse index. Error: %s",
                        e,
                    )

        return self._retrieve_dense_only(
            query=query,
            intent=intent,
            baseproduct_id=baseproduct_id,
            product_name=product_name,
            top_k=top_k,
            persona=persona,
            use_expand=use_expand,
            search_limit=search_limit,
        )

    def _retrieve_hybrid(
        self,
        query: str,
        intent: Optional[str],
        baseproduct_id: Optional[str],
        product_name: Optional[str],
        top_k: int,
        persona: str,
        use_expand: bool,
        search_limit: int,
    ) -> List[RAGChunk]:
        """Dense + BM25 + RRF + rerank (see HybridSearch); keeps full Qdrant payload on each chunk."""
        from backend.src.retrieval.hybrid_search import get_hybrid_search

        rq = (query or "").strip()
        pname = (product_name or "").strip()
        if pname and pname.lower() not in rq.lower():
            rq = f"{rq} {pname}".strip()

        catalog_family: Optional[str] = None
        bid = str(baseproduct_id or "").strip()
        if bid:
            try:
                from backend.app.kb.product_catalog import get_product_catalog

                cat = get_product_catalog()
                ent = getattr(cat, "_by_id", {}).get(bid)
                if isinstance(ent, dict):
                    sb = (ent.get("subBrandName") or "").strip()
                    if sb:
                        catalog_family = sb.lower()
            except Exception:
                pass

        doc_types = DOC_TYPE_BY_INTENT.get(intent or "GENERAL", [])
        override_doc_types = doc_types if doc_types else None
        per = persona if persona in ("dealer", "internal") else "dealer"

        hs = get_hybrid_search(self.collection_name)
        hybrid_results = hs.search(
            rq,
            persona=per,
            limit=search_limit,
            override_doc_types=override_doc_types,
            return_metrics=False,
            catalog_product_name=pname or None,
            catalog_product_family=catalog_family,
        )

        out: List[RAGChunk] = []
        for sr in hybrid_results:
            p = dict(sr.payload) if isinstance(sr.payload, dict) else {}
            page_num = p.get("page_number") or p.get("page_start") or int(getattr(sr, "page_number", 0) or 0)
            text = (p.get("text") or p.get("content") or p.get("body") or (sr.text or "")).strip()
            file_name = (
                sr.file_name
                or p.get("file_name")
                or p.get("product_name")
                or p.get("document_id")
                or "Unknown"
            )
            if not p:
                p = {
                    "chunk_id": sr.chunk_id,
                    "text": text or sr.text,
                    "file_name": file_name,
                    "page_number": page_num,
                    "page_start": page_num,
                    "page_end": page_num,
                    "document_type": sr.document_type,
                    "product_name": sr.product_name,
                    "product_family": sr.product_family,
                    "access_level": sr.access_level,
                }
            else:
                if not p.get("text") and text:
                    p = {**p, "text": text}
                if not p.get("chunk_id") and sr.chunk_id:
                    p = {**p, "chunk_id": sr.chunk_id}
            out.append(
                RAGChunk(
                    chunk_id=str(p.get("chunk_id", sr.chunk_id) or ""),
                    text=text,
                    score=float(sr.score or 0),
                    file_name=file_name,
                    page_start=int(page_num or 0),
                    page_end=int(p.get("page_end") or page_num or 0),
                    document_type=str(p.get("document_type") or sr.document_type or "unknown"),
                    product_name=str(p.get("product_name") or sr.product_name or "Unknown"),
                    product_family=str(p.get("product_family") or sr.product_family or "unknown"),
                    payload=dict(p),
                )
            )

        # Filename overlap is already applied inside HybridSearch post-rerank boosts.
        return _finalize_retrieved_chunks(
            out, query, intent, top_k, use_expand, apply_filename_overlap=False
        )

    def _retrieve_dense_only(
        self,
        query: str,
        intent: Optional[str],
        baseproduct_id: Optional[str],
        product_name: Optional[str],
        top_k: int,
        persona: str,
        use_expand: bool,
        search_limit: int,
    ) -> List[RAGChunk]:
        from qdrant_client.http.models import Filter, FieldCondition, MatchAny

        client = _get_client()
        embeddings = _get_embeddings()
        from backend.src.retrieval.embedding_cache import cached_embed_query
        from backend.src.retrieval.embedding_factory import dense_embedding_model_key

        query_vector = cached_embed_query(
            embeddings,
            query,
            model_key=dense_embedding_model_key(),
            truncate_to=_EMBEDDING_DIM,
        )

        must = []

        # RBAC: dealer sees public / dealer_restricted (requires payload index on access_level)
        access_level_condition = None
        if persona == "dealer":
            access_level_condition = FieldCondition(
                key="access_level",
                match=MatchAny(any=["public", "dealer_restricted"]),
            )
            must.append(access_level_condition)

        # Do NOT filter by product_name/product_id: Qdrant collection may not have payload index
        # on those fields (causes 400). Rely on doc_type + vector similarity; product context
        # is still passed for optional post-filtering or display.
        # if baseproduct_id or product_name: ...

        # Doc type filter by intent. Use "document_type" (ingestion writes this; same as doc_type).
        doc_types = DOC_TYPE_BY_INTENT.get(intent or "GENERAL", [])
        if doc_types:
            must.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=doc_types),
                )
            )

        query_filter = Filter(must=must) if must else None

        # Collection may use named vectors (e.g. "dense"); "Not existing vector name" 400 if missing
        kwargs = {
            "collection_name": self.collection_name,
            "query": query_vector,
            "limit": search_limit,
            "query_filter": query_filter,
            "with_payload": True,
        }
        kwargs.update(_qdrant_search_params_kw())
        # Use named vector only when set; empty string = single default vector in collection
        vector_name = getattr(self, "_vector_name", None)
        if vector_name is None:
            vector_name = os.getenv("QDRANT_VECTOR_NAME", "")
        # Only pass using= when a vector name is set; empty = use collection's default (unnamed) vector
        if vector_name:
            kwargs["using"] = vector_name

        def _err_str(exc: Exception) -> str:
            s = str(exc).lower()
            if getattr(exc, "body", None):
                try:
                    s += " " + (exc.body.decode("utf-8") if isinstance(exc.body, bytes) else str(exc.body)).lower()
                except Exception:
                    pass
            resp = getattr(exc, "response", None)
            if resp is not None:
                try:
                    body = getattr(resp, "content", None) or getattr(resp, "text", None)
                    if body:
                        s += " " + (body.decode("utf-8") if isinstance(body, bytes) else str(body)).lower()
                except Exception:
                    pass
            return s

        try:
            results = _timed_qdrant_query_points(client, **kwargs)
        except Exception as e:
            err_str = _err_str(e)
            if "access_level" in err_str and "index" in err_str and access_level_condition is not None:
                must_no_rbac = [c for c in must if c is not access_level_condition]
                query_filter_fallback = Filter(must=must_no_rbac) if must_no_rbac else None
                kwargs["query_filter"] = query_filter_fallback
                logging.getLogger(__name__).warning(
                    "RAG: access_level filter skipped (create payload index for 'access_level' to enable RBAC): %s",
                    e,
                )
                try:
                    results = _timed_qdrant_query_points(client, **kwargs)
                except Exception as retry_e:
                    retry_err = _err_str(retry_e)
                    if "document_type" in retry_err and "index" in retry_err:
                        kwargs["query_filter"] = None
                        kwargs.pop("using", None)
                        logging.getLogger(__name__).warning(
                            "RAG: document_type filter also skipped (create payload index for 'document_type'). Using vector-only search. Run: python -m backend.scripts.ensure_rag_payload_indexes",
                        )
                        results = _timed_qdrant_query_points(client, **kwargs)
                    else:
                        raise
            elif "document_type" in err_str and "index" in err_str:
                kwargs["query_filter"] = None
                kwargs.pop("using", None)
                logging.getLogger(__name__).warning(
                    "RAG: document_type filter skipped (create payload index for 'document_type'). Using vector-only search. Run: python -m backend.scripts.ensure_rag_payload_indexes",
                )
                results = _timed_qdrant_query_points(client, **kwargs)
            elif "vector name" in err_str and ("dense" in err_str or "not existing" in err_str):
                kwargs.pop("using", None)
                logging.getLogger(__name__).warning(
                    "RAG: vector name 'dense' not found in collection; using default vector. Set QDRANT_VECTOR_NAME=\"\" to silence.",
                )
                try:
                    results = _timed_qdrant_query_points(client, **kwargs)
                except Exception as retry_e:
                    retry_err = _err_str(retry_e)
                    if "dimension" in retry_err or "expected dim" in retry_err:
                        logging.getLogger(__name__).warning(
                            "RAG: vector dimension mismatch. Collection expects different size than app (app sends %s-dim). Re-ingest with same embedding model. See backend/docs/QDRANT_RAG_SETUP.md. Error: %s",
                            _EMBEDDING_DIM,
                            retry_e,
                        )
                    raise
            elif "dimension" in err_str or "expected dim" in err_str:
                logging.getLogger(__name__).warning(
                    "RAG: vector dimension mismatch. Collection expects different size than app (app sends %s-dim). Re-ingest with same embedding model. See backend/docs/QDRANT_RAG_SETUP.md. Error: %s",
                    _EMBEDDING_DIM,
                    e,
                )
                raise
            else:
                raise

        num_points = len(results.points) if results else 0
        if num_points == 0 and query_filter is not None:
            # Filter matched no points (e.g. access_level or doc_type not in payload). Fall back to vector-only.
            try:
                kwargs_fallback = {**kwargs, "query_filter": None}
                results_fallback = _timed_qdrant_query_points(client, **kwargs_fallback)
                if results_fallback and len(results_fallback.points) > 0:
                    results = results_fallback
                    num_points = len(results.points)
                    logging.getLogger(__name__).info(
                        "RAG: 0 points with filter; retried vector-only and got %d points. Add payload fields (e.g. access_level, doc_type) or create indexes to use filters.",
                        num_points,
                    )
            except Exception:
                pass
        if num_points == 0 and not kwargs.get("using"):
            # Collection may use a named vector (e.g. "dense"); querying without using= can return 0 points
            try:
                kwargs["using"] = "dense"
                results_retry = _timed_qdrant_query_points(client, **kwargs)
                if results_retry and len(results_retry.points) > 0:
                    results = results_retry
                    num_points = len(results.points)
                    logging.getLogger(__name__).info(
                        "RAG: 0 points with default vector; retried with using='dense' and got %d points. Set QDRANT_VECTOR_NAME=dense to use it directly.",
                        num_points,
                    )
            except Exception:
                pass
        if num_points == 0:
            logging.getLogger(__name__).info(
                "RAG query returned 0 points (collection may be empty or vector dimension mismatch). Check Qdrant collection %s has data and matches app embedding dimension (%s).",
                self.collection_name,
                _EMBEDDING_DIM,
            )

        out = []
        for pt in results.points:
            p = pt.payload or {}
            score = getattr(pt, "score", 0.0) or 0.0
            page_num = p.get("page_number") or p.get("page_start") or 0
            file_name = p.get("file_name") or p.get("product_name") or p.get("document_id") or "Unknown"
            # Chunk body: ingestion may use "text", "content", or "body"
            text = (p.get("text") or p.get("content") or p.get("body") or "").strip()
            if not text and p:
                logging.getLogger(__name__).debug(
                    "RAG chunk has empty text; payload keys: %s. Ingestion should store chunk body under 'text' (or 'content'/'body').",
                    list(p.keys()),
                )
            out.append(
                RAGChunk(
                    chunk_id=p.get("chunk_id", ""),
                    text=text,
                    score=score,
                    file_name=file_name,
                    page_start=page_num,
                    page_end=p.get("page_end") or page_num,
                    document_type=p.get("document_type") or p.get("doc_type", "unknown"),
                    product_name=p.get("product_name", "Unknown"),
                    product_family=p.get("product_family", "unknown"),
                    payload=dict(p),
                )
            )

        return _finalize_retrieved_chunks(
            out, query, intent, top_k, use_expand, apply_filename_overlap=True
        )


_rag_instance: Optional[RAGRetriever] = None
_rag_lock = threading.Lock()


def get_rag_retriever() -> RAGRetriever:
    global _rag_instance
    if _rag_instance is None:
        with _rag_lock:
            if _rag_instance is None:
                _rag_instance = RAGRetriever()
    return _rag_instance
