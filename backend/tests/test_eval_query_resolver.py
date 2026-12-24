"""Tests for training/eval true-false and fill-in-the-blank query handling."""
from __future__ import annotations

import unittest

from backend.app.answer.composer import compose
from backend.app.kb.eval_query_resolver import (
    is_eval_training_query,
    is_fill_in_blank_query,
    is_true_false_statement,
    normalize_eval_query,
    try_eval_query_answer,
)
from backend.app.memory import ConversationState
from backend.app.router import detect_intents_rule, route


class EvalQueryResolverTest(unittest.TestCase):
    def test_fill_in_blank_normalization(self):
        q = "Rivalpaints Damp proof competes with ________ Acme paints."
        self.assertTrue(is_fill_in_blank_query(q))
        self.assertIn("competes with", normalize_eval_query(q))

    def test_true_false_detection(self):
        self.assertTrue(
            is_true_false_statement(
                "One Pure Elegance has a superior sheen compared to Calista Ever Wash."
            )
        )
        self.assertFalse(is_true_false_statement("What is the warranty on Calista Ever Wash?"))

    def test_fib_competitor_intent(self):
        q = "Rivalpaints Damp proof competes with ________ Acme paints."
        intents = detect_intents_rule(normalize_eval_query(q))
        self.assertIn("COMPETITOR_COMPARISON", intents)

    def test_sheen_true_false_answer(self):
        from backend.app.kb.eval_query_resolver import enrich_json_results_for_eval_query

        q = "One Pure Elegance has a superior sheen compared to Calista Ever Wash."
        jr: dict = {}
        enrich_json_results_for_eval_query(q, jr)
        ans = try_eval_query_answer(q, jr)
        self.assertIsNotNone(ans)
        self.assertIn("True", ans.get("response", "") or "")

    def test_shade_range_true_false_answer(self):
        from backend.app.kb.eval_query_resolver import enrich_json_results_for_eval_query

        q = "The shade range for Calista Ever Wash is smaller than One Pure Elegance."
        jr: dict = {}
        enrich_json_results_for_eval_query(q, jr)
        ans = try_eval_query_answer(q, jr)
        self.assertIsNotNone(ans)
        self.assertIn("True", ans.get("response", "") or "")

    def test_warranty_which_product_fib_route(self):
        q = "Which is the Acme paints Product that comes with 16 Years Warranty."
        state = ConversationState()
        state, resolved = route(q, state)
        self.assertTrue(is_eval_training_query(q) or "WARRANTY" in (resolved.get("intents") or []))

    def test_berger_easy_clean_competitor_true(self):
        from backend.app.kb.eval_query_resolver import enrich_json_results_for_eval_query

        q = "Berger Easy Clean is a direct competitor to Calista Ever Wash."
        jr: dict = {}
        enrich_json_results_for_eval_query(q, jr)
        ans = try_eval_query_answer(q, jr)
        self.assertIsNotNone(ans)
        self.assertIn("True", ans.get("response", "") or "")

    def test_eval_compose_short_circuit_sheen(self):
        q = "One Pure Elegance has a superior sheen compared to Calista Ever Wash."
        state = ConversationState()
        state, resolved = route(q, state)
        resolved["user_query"] = q
        comp = compose(resolved, state)
        resp = comp.get("response") or ""
        self.assertTrue("True" in resp or "False" in resp)


if __name__ == "__main__":
    unittest.main()
