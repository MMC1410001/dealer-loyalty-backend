import unittest
from types import SimpleNamespace

from backend.app.answer.composer import compose


class TestSimilarProductsComposer(unittest.TestCase):
    def test_deterministic_similar_products_response_lists_multiple_candidates(self):
        resolved = {
            "intents": ["PITCH"],
            "user_query": "give similar products in other subbrands with same substrate and same product group",
            "resolved_products": [],
            "json_results": {
                "product_master_similar_products": [
                    {
                        "anchor": {
                            "product_name": "Calista Neo Star",
                            "subbrand": "Calista",
                            "category": "Exterior",
                            "subcategory": "Ext Paints Lux",
                            "substrate": "Exterior walls",
                            "product_group": "Topcoat",
                        },
                        "candidates": [
                            {
                                "product_name": "Prime E50",
                                "subbrand": "Prime",
                                "category": "Exterior",
                                "subcategory": "Ext Paints Lux",
                                "reasons": ["same product group (Topcoat)", "same substrate (Exterior walls)"],
                            },
                            {
                                "product_name": "Style Color Smart",
                                "subbrand": "Style",
                                "category": "Exterior",
                                "subcategory": "Ext Paints Eco",
                                "reasons": ["same product group (Topcoat)", "same substrate (Exterior walls)"],
                            },
                        ],
                    }
                ]
            },
            "rag_chunks": [],
            "hierarchy_data": None,
        }
        state = SimpleNamespace(session_memory={})
        out = compose(resolved, state)
        resp = out["response"]
        self.assertIn("## Rough Similar Products", resp)
        self.assertIn("### Calista Neo Star", resp)
        self.assertIn("- **Prime E50**", resp)
        self.assertIn("- **Style Color Smart**", resp)
        self.assertEqual(out["citations"], ["product_catalog"])

