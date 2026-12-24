import unittest


class TestSegmentOnlyQueries(unittest.TestCase):
    def test_catalog_marks_segment_only_without_scope(self):
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria("which products are luxury and which are economy")
        self.assertEqual(crit.get("criteria_type"), "segment_only")
        self.assertEqual(int(crit.get("count") or 0), 0)

    def test_composer_asks_for_scope_on_segment_only(self):
        from backend.app.answer.composer import compose
        from backend.app.memory import ConversationState

        resolved = {
            "intents": ["GENERAL"],
            "resolved_products": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": {"criteria_type": "segment_only"},
            "user_query": "which products are luxury and which are economy",
        }
        out = compose(resolved, ConversationState())
        resp = out.get("response") or ""
        self.assertIn("need the scope", resp.lower())
        self.assertIn("Which subbrand?", resp)

