import unittest

from backend.app.answer.composer import compose
from backend.app.memory import ConversationState


class TestProductNotFoundSuggestions(unittest.TestCase):
    def test_product_not_found_returns_did_you_mean_list(self):
        resolved = {
            "intents": ["PRODUCT_INFO"],
            "resolved_products": [],
            "json_results": {},
            "rag_chunks": [],
            "hierarchy_data": None,
            "product_not_found": True,
            "product_not_found_suggestions": [
                "Calista Ever Stay",
                "Calista Ever Shine",
            ],
        }
        out = compose(resolved, ConversationState())
        self.assertIn("not available in our current knowledge base", out["response"])
        self.assertIn("- Calista Ever Stay", out["response"])
        self.assertIn("- Calista Ever Shine", out["response"])

