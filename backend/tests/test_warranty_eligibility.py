"""Warranty registration minimum quantity extraction and answer formatting."""
from __future__ import annotations

import unittest

from backend.app.kb.json_store import get_json_store
from backend.app.kb.mcq_resolver import try_structured_fact_mcq_answer
from backend.app.kb.warranty_eligibility import (
    extract_warranty_registration_minimum,
    format_warranty_eligibility_answer,
    query_asks_warranty_registration_minimum,
)


class WarrantyEligibilityParsingTest(unittest.TestCase):
    def test_query_detection(self):
        self.assertTrue(
            query_asks_warranty_registration_minimum(
                "Minimum quantity reqd for warranty registration for Prime I30?"
            )
        )
        self.assertFalse(query_asks_warranty_registration_minimum("What is the warranty period for Neo Star?"))

    def test_varied_note_phrasings(self):
        cases = {
            "Warranty is applicable only in case where the minimum volume of Product purchased is 300 Litres or more.": "300L",
            "The total volume of Product purchased is 12L and its usage exceeds 90% of the purchased volume; Product must be registered within 15 days from the date of purchase.": "12L",
            "Warranty valid for 1 year from date of purchase; requires registration within 15 days and minimum purchase of 12L.": "12L",
            "Warranty is applicable only in case where the minimum volume of Product purchased is 1 Litre or more and its usage exceeds 90% of purchased volume.": "1L",
            "Applicable only where minimum volume purchased is 10 kg or more and usage exceeds 90% of purchased volume.": "10 kg",
            "Covers Flaking, Peeling and Fungal Growth; applicable for minimum purchase of 10 kg.": "10 kg",
            "Warranty is applicable only in case where the minimum volume of Product purchased is 20 Litres or more and its usage exceeds 90% of purchased volume.": "20L",
            "Up to 7 years waterproofing and surface temperature reduction. Valid only if 40L+ purchased and registered within 15 days.": "40L",
            "2 years for Film Endurance; 1 year for Stain Resistance. Valid if total volume purchased is at least 12L.": "12L",
            "Covers Chalking, Flaking, Peeling & Shade Fading; applicable if minimum 20 Litres purchased.": "20L",
            "Valid only if total volume purchased is 4 litres or more.": "4L",
        }
        for note, expected in cases.items():
            with self.subTest(note=note[:60]):
                self.assertEqual(extract_warranty_registration_minimum(note), expected)

    def test_format_for_registration_question(self):
        warranty = {
            "duration_years": 1,
            "badge_text": "1 Years",
            "note": "The total volume of Product purchased is 12L and its usage exceeds 90% of the purchased volume; Product must be registered within 15 days from the date of purchase.",
        }
        text = format_warranty_eligibility_answer(
            warranty,
            user_query="Minimum quantity reqd for warranty registration for Allwood Melamine Matte?",
        )
        self.assertIn("12L", text)
        self.assertIn("15 days", text)
        self.assertIn("90%", text)

    def test_prime_i30_supplement_lookup(self):
        js = get_json_store()
        rows = js.search_product_structured_facts(
            "Prime I30 minimum quantity warranty registration",
            fact_types=["warranty"],
            max_results=6,
        )
        self.assertTrue(rows)
        hit = next(
            (
                r
                for r in rows
                if "prime i30" in str(r.get("product_name") or "").lower()
            ),
            None,
        )
        self.assertIsNotNone(hit)
        warranty = ((hit.get("row_json") or {}).get("facts") or {}).get("warranty") or {}
        min_qty = extract_warranty_registration_minimum(str(warranty.get("note") or ""))
        self.assertEqual(min_qty, "300L")

    def test_alldry_total_win_open_answer(self):
        from backend.app.kb.mcq_resolver import try_direct_structured_fact_answer
        from backend.app.memory import ConversationState
        from backend.app.router import route

        q = "Minimum quantity reqd for warranty registration for Alldry Total Win?"
        state = ConversationState()
        state, resolved = route(q, state)
        rows = (resolved.get("json_results") or {}).get("structured_facts_936011") or []
        answer = try_direct_structured_fact_answer(q, rows)
        self.assertIsNotNone(answer)
        self.assertIn("4", answer or "")
        self.assertIn("minimum quantity", (answer or "").lower())

    def test_wallnroof_12_moq_from_wnr12_shorthand(self):
        from backend.app.answer.composer import compose
        from backend.app.kb.json_store import get_json_store
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.kb.warranty_eligibility import extract_warranty_registration_minimum
        from backend.app.memory import ConversationState
        from backend.app.router import route

        resolved = get_product_catalog().resolve_products("wnr12", None) or []
        self.assertTrue(resolved)

        js = get_json_store()
        rows = js.search_product_structured_facts(
            "Wall n Roof 12 moq warranty registration",
            fact_types=["warranty"],
            max_results=8,
        )
        hit = next(
            (
                r
                for r in rows
                if "wall" in str(r.get("product_name") or "").lower()
                and "12" in str(r.get("product_name") or "")
                and str((r.get("row_json") or {}).get("source_row", {}).get("source_doc_type") or "") == "warranty"
            ),
            None,
        )
        self.assertIsNotNone(hit)
        warranty = ((hit.get("row_json") or {}).get("facts") or {}).get("warranty") or {}
        min_qty = extract_warranty_registration_minimum(str(warranty.get("note") or ""))
        self.assertEqual(min_qty, "40L")
        self.assertIn("90%", str(warranty.get("note") or ""))

        state = ConversationState()
        state, routed = route("the moq for wnr12", state)
        routed["user_query"] = "the moq for wnr12"
        out = compose(routed, state)
        text = (out.get("response") or "").lower()
        self.assertIn("40", text)
        self.assertIn("90%", text)
        self.assertNotIn("60 litre", text)
        self.assertIn("wallnroof 12", text)

    def test_pure_elegance_shine_moq_not_timeless_marmorino_kg(self):
        from backend.app.answer.composer import compose
        from backend.app.kb.json_store import get_json_store
        from backend.app.kb.mcq_resolver import try_direct_structured_fact_answer, _display_product_name_for_hint
        from backend.app.kb.warranty_eligibility import extract_warranty_registration_minimum
        from backend.app.memory import ConversationState
        from backend.app.router import route

        js = get_json_store()
        rows = js.search_product_structured_facts(
            "Acme Paints One Pure Elegance Shine warranty registration",
            fact_types=["warranty"],
            max_results=6,
        )
        hit = next(
            (
                r
                for r in rows
                if "shine" in str(r.get("product_name") or "").lower()
            ),
            None,
        )
        self.assertIsNotNone(hit)
        warranty = ((hit.get("row_json") or {}).get("facts") or {}).get("warranty") or {}
        self.assertEqual(extract_warranty_registration_minimum(str(warranty.get("note") or "")), "4L")
        self.assertIn("90%", str(warranty.get("note") or ""))

        q = "moq for pure elegance shine"
        self.assertEqual(_display_product_name_for_hint("pure elegance shine", query=q), "PURE ELEGANCE SHINE")
        state = ConversationState()
        state, _ = route("moq for one timeless armorino", state)
        state, routed = route(q, state)
        routed["user_query"] = q
        direct = try_direct_structured_fact_answer(q, None)
        self.assertIsNotNone(direct)
        self.assertIn("4", direct or "")
        self.assertNotIn("10 kg", (direct or "").lower())
        self.assertIn("PURE ELEGANCE SHINE", direct or "")
        out = compose(routed, state)
        self.assertIn("4", (out.get("response") or "").lower())
        self.assertNotIn("10 kg", (out.get("response") or "").lower())

    def test_dream_effect_metallic_moq_not_true_flex_or_one_subbrand(self):
        from backend.app.answer.composer import compose
        from backend.app.kb.json_store import get_json_store
        from backend.app.kb.mcq_resolver import try_direct_structured_fact_answer, _display_product_name_for_hint
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.kb.warranty_eligibility import extract_warranty_registration_minimum
        from backend.app.memory import ConversationState
        from backend.app.router import route

        js = get_json_store()
        rows = js.search_product_structured_facts(
            "Acme Paints One Dream Effects Metallic warranty registration",
            fact_types=["warranty"],
            max_results=6,
        )
        hit = next(
            (
                r
                for r in rows
                if "metallic" in str(r.get("product_name") or "").lower()
            ),
            None,
        )
        self.assertIsNotNone(hit)
        warranty = ((hit.get("row_json") or {}).get("facts") or {}).get("warranty") or {}
        self.assertEqual(extract_warranty_registration_minimum(str(warranty.get("note") or "")), "1L")

        cat = get_product_catalog()
        for q in ("dream effect metallic", "one dream effect metallic", "moq for dream effect metallic"):
            resolved = cat.resolve_all_relevant_products(q, None) or []
            self.assertTrue(resolved, msg=q)
            self.assertEqual(resolved[0].baseproduct_id, "940002", msg=q)
            self.assertIn("METALLIC", (resolved[0].product_name or "").upper(), msg=q)

        q = "moq for dream effect metallic"
        self.assertEqual(
            _display_product_name_for_hint("dream effect metallic", query=q),
            "DREAM EFFECTS METALLIC",
        )
        state = ConversationState()
        state, _ = route("moq for true flex", state)
        state, routed = route(q, state)
        routed["user_query"] = q
        direct = try_direct_structured_fact_answer(q, None)
        self.assertIsNotNone(direct)
        self.assertIn("1L", direct or "")
        self.assertIn("DREAM EFFECTS METALLIC", direct or "")
        self.assertNotIn("TRUE FLEX", direct or "")
        out = compose(routed, state)
        self.assertIn("dream effects metallic", (out.get("response") or "").lower())
        self.assertNotIn("true flex", (out.get("response") or "").lower())

        q2 = "moq for one dream effect metallic"
        state2 = ConversationState()
        state2, routed2 = route(q2, state2)
        routed2["user_query"] = q2
        direct2 = try_direct_structured_fact_answer(q2, None)
        self.assertIsNotNone(direct2)
        self.assertIn("DREAM EFFECTS METALLIC", direct2 or "")
        self.assertNotIn("EPOXY PRIMER", direct2 or "")

    def test_mcq_picks_correct_min_quantity_option(self):
        js = get_json_store()
        query = (
            "Minimum quantity reqd for warranty registration for Acme Paints Allwood Melamine Matte?\n"
            "Options:\n"
            "A. 1 L\n"
            "B. 12 L\n"
            "C. 20 L\n"
            "D. 300 L"
        )
        rows = js.search_product_structured_facts(
            "Allwood Melamine Matte warranty registration minimum quantity",
            fact_types=["warranty"],
            max_results=8,
        )
        answer = try_structured_fact_mcq_answer(query, rows)
        self.assertIsNotNone(answer)
        self.assertIn("12", answer or "")
        self.assertIn("B", answer or "")


if __name__ == "__main__":
    unittest.main()
