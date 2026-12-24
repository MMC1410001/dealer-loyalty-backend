"""INTERNAL_COMPARISON: every named product should get RAG chunks into LLM context."""

import unittest
from types import SimpleNamespace

from backend.services import agent_service


def _sr(product_name: str, text: str, score: float = 0.5):
    return SimpleNamespace(
        chunk_id="x",
        text=text,
        score=score,
        product_name=product_name,
        document_type="pis",
        page_number=0,
        access_level="public",
        product_family="ext",
        version="1.0",
        file_name="",
    )


class TestInterleaveComparisonChunks(unittest.TestCase):
    def test_backfills_empty_bucket_from_rest(self):
        e30 = _sr("Prime E30", "E30 peel safe matt 3 year")
        e50 = _sr("Prime E50", "E50 dirt pick 7 year")
        e70 = _sr("Prime E70 Exteriors Luxury Emulsion", "E70 color protect 12 year sheen")
        # Weak global chunk scores low for all — would land in rest and starve a product without backfill
        weak = _sr("Unknown", "generic exterior intro", score=0.9)
        chunks = [e30, weak, e50, e70]
        names = ["Prime E30", "Prime E50", "Prime E70 Exteriors Luxury Emulsion"]
        out = agent_service._interleave_search_results_for_comparison(chunks, names)
        blobs = [agent_service._search_result_match_blob(c) for c in out]
        self.assertTrue(any("e70" in b for b in blobs))
        self.assertTrue(any("e30" in b for b in blobs))
        self.assertTrue(any("e50" in b for b in blobs))


class TestRagChunksToSearchResultsComparison(unittest.TestCase):
    def test_brochure_limit_higher_when_internal_comparison(self):
        c = SimpleNamespace(
            chunk_id="b",
            text="B" * 500,
            score=0.5,
            product_name="Prime E70",
            document_type="brochure",
            page_start=0,
            payload={},
            file_name="brochure.pdf",
        )
        short = agent_service._rag_chunks_to_search_results([c], internal_comparison=False)[0]
        long = agent_service._rag_chunks_to_search_results([c], internal_comparison=True)[0]
        self.assertLess(len(short.text), 450)
        self.assertGreater(len(long.text), 450)
