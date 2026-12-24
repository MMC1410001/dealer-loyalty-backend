import unittest

from backend.app.answer.composer import compose
from backend.app.memory import ConversationState


class TestMarginMrpPlaceholderX(unittest.TestCase):
    def test_returns_not_possible_when_cost_is_x(self):
        resolved = {
            "user_query": "If the margin is 20% and User cost is X, what is the MRP of ever clear?",
            "intents": ["PRICING"],
            "resolved_products": [],
            "json_results": {
                # Even if pricing data exists, calculation question with X should short-circuit.
                "pricing_mrp_942004": [{"dataset": "pricing_mrp", "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp": 560}]}}],
            },
            "rag_chunks": [],
        }
        out = compose(resolved, state=ConversationState.from_session_memory({}))
        self.assertIn("can't calculate", out["response"].lower())
        self.assertNotIn("|", out["response"])  # no pricing table dump

    def test_numeric_followup_uses_pending_calc_in_memory(self):
        # First: store pending calc (as if previous turn asked with X)
        state = ConversationState.from_session_memory(
            {"pending_margin_calc": {"margin_percent": 20, "target": "MRP"}}
        )
        resolved = {
            "user_query": "500",
            "intents": ["PRICING"],
            "resolved_products": [],
            "json_results": {
                "pricing_mrp_942004": [{"dataset": "pricing_mrp", "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp": 560}]}}],
            },
            "rag_chunks": [],
        }
        out = compose(resolved, state=state)
        self.assertIn("mrp", out["response"].lower())
        self.assertIn("₹", out["response"])
        self.assertNotIn("|", out["response"])
        self.assertIsInstance(out.get("memory_patch"), dict)
        self.assertEqual(out["memory_patch"].get("pending_margin_calc"), None)


class TestPricingVariantFiltering(unittest.TestCase):
    def test_ever_clear_query_does_not_return_matte_bucket(self):
        # Provide both buckets; user asked for Ever Clear (not matte).
        state = ConversationState.from_session_memory({})
        resolved = {
            "user_query": "ever clear price",
            "intents": ["PRICING"],
            "resolved_products": [
                {"baseproduct_id": "942004", "product_name": "EVER CLEAR"},
                {"baseproduct_id": "942005", "product_name": "EVER CLEAR MATT"},
            ],
            "json_results": {
                "pricing_dpl_942005": [{"dataset": "pricing_dpl", "product_name": "Ever Clear Matt", "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp_inr": 287}]}}],
                "pricing_dpl_942004": [{"dataset": "pricing_dpl", "product_name": "Ever Clear", "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp_inr": 312}]}}],
            },
            "rag_chunks": [],
        }
        out = compose(resolved, state=state)
        txt = out["response"].lower()
        self.assertIn("pricing", txt)
        self.assertIn("ever clear", txt)
        self.assertNotIn("matt", txt)

    def test_pricing_does_not_leak_prompt_instructions(self):
        # Pure Elegance produces multiple finish-line product names; ensure no "use row labels" leaks.
        state = ConversationState.from_session_memory({})
        resolved = {
            "user_query": "give dpl of one pure elegance variants",
            "intents": ["PRICING"],
            "resolved_products": [{"baseproduct_id": "941001", "product_name": "PURE ELEGANCE"}],
            "json_results": {
                "pricing_dpl_941001": [
                    {
                        "dataset": "pricing_dpl",
                        "product_name": "One Pure Elegance",
                        "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp_inr": 490}]},
                    },
                    {
                        "dataset": "pricing_dpl",
                        "product_name": "One Pure Elegance Matt",
                        "row_json": {"price_cells": [{"pack_label_norm": "1L", "mrp_inr": 530}]},
                    },
                ]
            },
            "rag_chunks": [],
        }
        out = compose(resolved, state=state)
        low = out["response"].lower()
        self.assertNotIn("use row labels", low)
        self.assertNotIn("reply rule", low)

