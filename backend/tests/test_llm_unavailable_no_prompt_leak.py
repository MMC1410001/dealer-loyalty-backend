"""Ensure internal LLM context is never returned to users when the LLM is unavailable."""
from __future__ import annotations

import unittest


class LlmUnavailableNoPromptLeakTest(unittest.TestCase):
    def test_composer_does_not_expose_hierarchy_sections_as_response(self):
        from backend.app.answer.composer import compose
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.memory import ConversationState

        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria("calista")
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
                "by_subbrand": crit.get("by_subbrand") or {},
                "display_subbrands": crit.get("display_subbrands") or ["Calista"],
            },
            "user_query": "Tell me about Calista Ever Clear",
        }
        out = compose(resolved, ConversationState())
        resp = (out.get("response") or "").strip()
        sections = "\n\n".join(out.get("sections") or [])
        self.assertIn("Product hierarchy (catalog)", sections)
        self.assertNotIn("Product hierarchy (catalog)", resp)
        self.assertEqual(resp, "")

    def test_internal_context_detector(self):
        from backend.services.agent_service import _looks_like_internal_composer_context

        leaked = (
            "Product hierarchy (catalog): Acme Paints product range includes the following subbrands\n"
            "Catalog hierarchy (mirror this structure in your answer\n"
            "List or summarize ONLY these products."
        )
        self.assertTrue(_looks_like_internal_composer_context(leaked))
        self.assertFalse(_looks_like_internal_composer_context("Ever Clear is a premium exterior enamel."))

    def test_llm_unavailable_fallback_message(self):
        from backend.services.agent_service import _llm_service_unavailable_message

        msg = _llm_service_unavailable_message()
        self.assertIn("temporarily unable", msg.lower())
        self.assertNotIn("product hierarchy", msg.lower())
        self.assertNotIn("catalog hierarchy", msg.lower())


if __name__ == "__main__":
    unittest.main()
