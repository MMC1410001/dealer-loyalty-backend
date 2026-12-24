"""Tests for deterministic MCQ resolver (NOT-a-feature, Style waterproofing)."""
from __future__ import annotations

import unittest

from backend.app.kb.mcq_resolver import (
    pick_negative_feature_option,
    try_negative_feature_mcq_answer,
    try_primer_recommendation_answer,
    try_style_dilution_answer,
)
from backend.app.kb.json_store import get_json_store


class TestMcqResolver(unittest.TestCase):
    def test_style_shield_primer_recommendation(self):
        rows = get_json_store().search_style_waterproofing_products(
            "Which wall primer should be used for Style Shield?"
        )
        self.assertTrue(rows)
        ans = try_primer_recommendation_answer(
            "Which wall primer should be used for Style Shield?", rows
        )
        self.assertIsNotNone(ans)
        self.assertIn("Style Wall Primer", ans or "")

    def test_style_shield_dilution(self):
        rows = get_json_store().search_style_waterproofing_products(
            "WHAT IS THE DILUTION RATIO FOR STYLE SHIELD?"
        )
        ans = try_style_dilution_answer("WHAT IS THE DILUTION RATIO FOR STYLE SHIELD?", rows)
        self.assertIsNotNone(ans)
        self.assertIn("10-15% with water", ans or "")

    def test_not_benefit_style_smart_shine(self):
        features = [
            "Superior Shine",
            "Superior Smoothness",
            "Very good washability",
            "Anti-Fungal",
        ]
        chosen = pick_negative_feature_option(
            [
                "High washability",
                "Soft sheen finish",
                "Stain resistance",
                "Fire resistance",
            ],
            features,
        )
        self.assertEqual(chosen, "Fire resistance")

    def test_not_benefit_full_answer(self):
        rows = get_json_store().search_product_structured_facts(
            "Color Smart Shine",
            fact_types=["features"],
            max_results=5,
        )
        ans = try_negative_feature_mcq_answer(
            "Which of the following is NOT a benefit of Style Smart Shine?",
            rows,
        )
        self.assertIsNotNone(ans)
        self.assertIn("Fire resistance", ans or "")


if __name__ == "__main__":
    unittest.main()
