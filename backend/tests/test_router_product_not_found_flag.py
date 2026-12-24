import unittest
from types import SimpleNamespace
from unittest.mock import patch


class TestRouterProductNotFoundFlag(unittest.TestCase):
    def test_specific_unknown_product_sets_not_found_even_with_unrelated_rag(self):
        from backend.app.router import route
        from backend.app.memory import ConversationState

        state = ConversationState()

        class _Catalog:
            _by_id = {}
            _alias_map = {}

            def resolve_all_relevant_products(self, *_args, **_kwargs):
                return []

            def resolve_products(self, *_args, **_kwargs):
                return []

            def suggest_similar_product_names(self, *_args, **_kwargs):
                return []

        class _Json:
            pass

        class _Rag:
            def retrieve(self, *args, **kwargs):
                return [SimpleNamespace(text="generic brochure line", chunk_id="x", file_name="", page_start=1)]

        with patch("backend.app.router.get_product_catalog", return_value=_Catalog()), \
            patch("backend.app.router.get_json_store", return_value=_Json()), \
            patch("backend.app.router.get_rag_retriever", return_value=_Rag()):
            _state, resolved = route("tell me about callista ever shien", state)

        self.assertTrue(resolved.get("product_not_found"))

