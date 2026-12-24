import unittest


class TestComposerCatalogFilterCategorization(unittest.TestCase):
    def test_composer_categorizes_exterior_paints(self):
        from backend.app.answer.composer import compose
        from backend.app.memory import ConversationState
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria("what products do we offer under exterior paints")

        resolved = {
            "intents": ["GENERAL"],
            "resolved_products": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": {
                "criteria_type": crit.get("criteria_type"),
                "criteria_label": crit.get("criteria_label"),
                "criteria_products": crit.get("products"),
                "criteria_count": crit.get("count"),
                "by_subbrand": {},
                "display_subbrands": [],
            },
            "user_query": "what products do we offer under exterior paints",
        }
        out = compose(resolved, ConversationState())
        sections = "\n\n".join(out.get("sections") or [])
        self.assertIn("Product hierarchy (catalog)", sections)
        self.assertIn("Exterior", sections)
        self.assertIn("Products matching the user's criteria", sections)
        self.assertIn("\n- ", sections)
        self.assertEqual((out.get("response") or "").strip(), "")

    def test_composer_groups_by_segment_for_luxury_vs_economy(self):
        from backend.app.answer.composer import compose
        from backend.app.memory import ConversationState
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria("exterior paints")
        resolved = {
            "intents": ["GENERAL"],
            "resolved_products": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": {
                "criteria_type": crit.get("criteria_type"),
                "criteria_label": crit.get("criteria_label"),
                "criteria_products": crit.get("products"),
                "criteria_count": crit.get("count"),
                "by_subbrand": {},
                "display_subbrands": [],
            },
            "user_query": "which products are luxury and which are economy",
        }
        out = compose(resolved, ConversationState())
        sections = "\n\n".join(out.get("sections") or [])
        rl = sections.lower()
        self.assertIn("exterior", rl)
        self.assertIn("products matching the user's criteria", rl)
        self.assertTrue(
            any(x in rl for x in ("luxury", "economy", "eco.", "premium", "emulsion", "primer"))
        )
        self.assertEqual((out.get("response") or "").strip(), "")

