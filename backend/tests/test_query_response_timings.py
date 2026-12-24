"""Unit tests for query response timing fields and LangSmith env helper."""

import os
import unittest
from unittest.mock import patch

from backend.models.responses import QueryResponse


class TestQueryResponseTimings(unittest.TestCase):
    def test_optional_timing_fields(self):
        r = QueryResponse(
            response="ok",
            confidence=0.5,
            retrieval_time_ms=12,
            llm_time_ms=34,
            total_time_ms=50,
            qdrant_vector_query_time_ms=80,
            sqlite_index_query_time_ms=15,
            stream_time_to_first_chunk_ms=900,
        )
        self.assertEqual(r.retrieval_time_ms, 12)
        self.assertEqual(r.llm_time_ms, 34)
        self.assertEqual(r.total_time_ms, 50)
        self.assertEqual(r.qdrant_vector_query_time_ms, 80)
        self.assertEqual(r.sqlite_index_query_time_ms, 15)
        self.assertEqual(r.stream_time_to_first_chunk_ms, 900)

    def test_defaults_none(self):
        r = QueryResponse(response="x", confidence=1.0)
        self.assertIsNone(r.retrieval_time_ms)
        self.assertIsNone(r.llm_time_ms)
        self.assertIsNone(r.total_time_ms)
        self.assertEqual(r.qdrant_vector_query_time_ms, 0)
        self.assertEqual(r.sqlite_index_query_time_ms, 0)
        self.assertIsNone(r.stream_time_to_first_chunk_ms)


class TestLangSmithTracing(unittest.TestCase):
    def test_apply_sets_env_when_enabled(self):
        from backend.src.config.langsmith_tracing import apply_langsmith_env

        with patch.dict(os.environ, {}, clear=False):
            for k in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT"):
                os.environ.pop(k, None)
            with patch("backend.src.config.settings.settings") as mock_s:
                mock_s.LANGSMITH_TRACING = True
                mock_s.LANGSMITH_API_KEY = "test-key-123"
                mock_s.LANGSMITH_PROJECT = "test-proj"
                apply_langsmith_env()
            self.assertEqual(os.environ.get("LANGCHAIN_TRACING_V2"), "true")
            self.assertEqual(os.environ.get("LANGCHAIN_API_KEY"), "test-key-123")
            self.assertEqual(os.environ.get("LANGCHAIN_PROJECT"), "test-proj")

    def test_apply_skips_when_disabled(self):
        from backend.src.config.langsmith_tracing import apply_langsmith_env

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LANGCHAIN_TRACING_V2", None)
            with patch("backend.src.config.settings.settings") as mock_s:
                mock_s.LANGSMITH_TRACING = False
                mock_s.LANGSMITH_API_KEY = "x"
                apply_langsmith_env()
            self.assertNotIn("LANGCHAIN_TRACING_V2", os.environ)


if __name__ == "__main__":
    unittest.main()
