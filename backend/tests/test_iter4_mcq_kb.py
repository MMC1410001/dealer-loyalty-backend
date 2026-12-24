"""Regression: iter4-style MCQ questions must resolve from structured JSON KB."""
from __future__ import annotations

import unittest

from backend.app.answer.composer import compose
from backend.app.kb.mcq_resolver import try_comparison_feature_mcq_answer, try_structured_fact_mcq_answer
from backend.app.memory import ConversationState
from backend.app.router import route


class Iter4McqKbTest(unittest.TestCase):
    def _answer(self, query: str) -> str:
        state = ConversationState()
        state, resolved = route(query, state)
        resolved["user_query"] = query
        return (compose(resolved, state).get("response") or "").lower()

    def test_brand_shade_count_717(self):
        q = (
            "How many shades are available in Acme Paints products?\n"
            "Options:\nA. 500+\nB. 600+\nC. 717+\nD. 800+"
        )
        self.assertIn("717", self._answer(q))

    def test_dust_pickup_both_options(self):
        q = (
            "Which product offers superior dust pick-up resistance?\n"
            "Options:\nA. Calista Neo Star\nB. Calista Neo Star Shine\n"
            "C. Power Bright\nD. Both A & B"
        )
        ans = try_comparison_feature_mcq_answer(q) or ""
        self.assertIn("both", ans.lower())

    def test_structured_mcq_refresh_when_router_rows_weak(self):
        q = (
            "How many shades are available in Acme Paints products?\n"
            "Options:\nA. 500+\nB. 600+\nC. 717+\nD. 800+"
        )
        weak_rows = [{"product_name": "X", "row_json": {"facts": {"shades": {"note": "1600+"}}}}]
        ans = try_structured_fact_mcq_answer(q, weak_rows) or ""
        self.assertIn("717", ans)


if __name__ == "__main__":
    unittest.main()
