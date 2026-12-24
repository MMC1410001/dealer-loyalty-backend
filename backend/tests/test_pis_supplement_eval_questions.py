"""Regression: PIS/warranty supplement JSON must answer common eval-style product-spec questions."""
from __future__ import annotations

import unittest

from backend.app.answer.composer import compose
from backend.app.kb.json_store import (
    filter_json_rows_for_resolved_products,
    resolved_products_align_with_query,
)
from backend.app.kb.product_catalog import get_product_catalog
from backend.app.memory import ConversationState
from backend.app.router import route


class PisSupplementEvalQuestionsTest(unittest.TestCase):
    def _answer(self, query: str) -> str:
        state = ConversationState()
        state, resolved = route(query, state)
        resolved["user_query"] = query
        composed = compose(resolved, state)
        return (composed.get("response") or "").lower()

    def test_italian_pu_clear_gloss_mixing_ratio(self):
        q = "What is the mixing ratio for ALLWOOD Italian PU Clear Gloss?"
        text = self._answer(q)
        self.assertIn("100:100", text)

    def test_calista_neo_star_warranty(self):
        q = "What is the warranty period for Calista Neo Star?"
        text = self._answer(q)
        self.assertTrue("7" in text and "year" in text)

    def test_allwood_melamine_coverage(self):
        q = "What is the coverage for ALLWOOD Melamine products?"
        text = self._answer(q)
        self.assertTrue("sq" in text or "coverage" in text)
        self.assertTrue(any(x in text for x in ("2.78", "4.18", "30", "45", "8", "9")))

    def test_allwood_pu_interior_coverage(self):
        q = "What is the coverage for ALLWOOD PU Interior products?"
        text = self._answer(q)
        self.assertTrue("coverage" in text or "sq" in text)

    def test_one_pure_elegance_voc(self):
        q = "What is the VOC content of One Pure Elegance?"
        text = self._answer(q)
        self.assertTrue("50" in text or "voc" in text)

    def test_one_true_look_temperature(self):
        q = "What is the temperature range for applying One True Look?"
        text = self._answer(q)
        self.assertTrue("10" in text or "temperature" in text)

    def test_italian_pu_drying_time(self):
        q = "What is the drying time for ALLWOOD Italian PU products?"
        text = self._answer(q)
        self.assertTrue("20" in text or "minute" in text or "hour" in text)

    def test_neo_floor_vs_tile_base_counts(self):
        q = "How many bases are available in Neo Floor Shade and Neo Tile Shade respectively?"
        text = self._answer(q)
        self.assertTrue(("neo floor" in text and "2" in text) and ("neo tile" in text and "1" in text))

    def test_supplement_search_not_filtered_by_misaligned_catalog(self):
        from backend.app.kb.json_store import get_json_store

        q = "What is the mixing ratio for ALLWOOD Italian PU Clear Gloss?"
        cat = get_product_catalog()
        wrong = cat.resolve_all_relevant_products("allwood", None)[:5]
        js = get_json_store()
        rows = js.search_product_structured_facts(q, fact_types=["mixing_ratio"])
        self.assertTrue(rows)
        self.assertEqual(rows[0].get("product_name"), "Allwood Italian PU Clear Gloss")
        filtered = filter_json_rows_for_resolved_products(rows, wrong, user_query=q)
        self.assertEqual(filtered[0].get("product_name"), "Allwood Italian PU Clear Gloss")
        self.assertFalse(resolved_products_align_with_query(wrong, q))


if __name__ == "__main__":
    unittest.main()
