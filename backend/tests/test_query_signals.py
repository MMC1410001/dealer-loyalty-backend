"""Tests for generalized query signals (usage instructions, loyalty programs)."""

import unittest

from backend.app.query_signals import (
    chunk_looks_like_loyalty_collateral,
    enrich_rag_query,
    format_official_document_portal_response,
    query_asks_official_document_portal,
    query_has_paint_quantity_and_coats,
    query_needs_category_product_clarification,
    filter_loyalty_program_chunks,
    primary_resolved_product_name,
    query_asks_loyalty_program,
    query_asks_product_specific_rewards,
    query_asks_usage_or_application_instructions,
    query_has_product_reward_synonym,
    query_mentions_rewards_domain,
    query_requests_tabular_output,
)
from backend.app.memory import ConversationState
from backend.app.router import detect_intents_rule, route, _normalize_query_typos
from backend.app.answer.composer import compose


class TestQuerySignals(unittest.TestCase):
    def test_directions_typo_and_phrase(self):
        self.assertTrue(query_asks_usage_or_application_instructions("give directions fo use"))
        q = _normalize_query_typos("give directions fo use")
        self.assertIn("for use", q)

    def test_detect_intents_product_info_for_directions(self):
        intents = detect_intents_rule("give directions for use")
        self.assertIn("PRODUCT_INFO", intents)
        self.assertNotEqual(intents, ["GENERAL"])

    def test_colour_stars_loyalty_program(self):
        self.assertTrue(query_asks_loyalty_program("tell me about Colour Stars loyalty program FY27"))
        self.assertTrue(query_asks_loyalty_program("fast track qualification tiers acme gold"))

    def test_enrich_rag_query_adds_product_and_directions_hints(self):
        class P:
            product_name = "E30 EMULSION PAINT"

        out = enrich_rag_query("give directions for use", resolved_products=[P()], usage_context=True)
        self.assertIn("E30", out)
        self.assertIn("directions for use", out.lower())

    def test_loyalty_chunk_marker(self):
        class C:
            chunk_id = "rewards_colourstars_fy27_chunk_001"
            file_name = "ColourStars_FY27.pdf"
            product_name = "Colourstars"
            text = "Fast Track Colour Stars tier points"
            payload = {}

        self.assertTrue(chunk_looks_like_loyalty_collateral(C()))

    def test_empty_query_signals_false(self):
        self.assertFalse(query_asks_usage_or_application_instructions(""))
        self.assertFalse(query_asks_loyalty_program("   "))
        self.assertFalse(query_asks_product_specific_rewards(""))
        self.assertFalse(query_requests_tabular_output(None))

    def test_usage_substrings_and_patterns(self):
        self.assertTrue(query_asks_usage_or_application_instructions("how to apply on wall"))
        self.assertTrue(query_asks_usage_or_application_instructions("pre painting steps for e30"))
        self.assertTrue(query_asks_usage_or_application_instructions("surface preparation process"))

    def test_loyalty_color_and_color_spelling(self):
        self.assertTrue(query_asks_loyalty_program("tell me about color stars"))
        self.assertTrue(query_asks_loyalty_program("colour stars scheme"))

    def test_loyalty_stars_with_context(self):
        self.assertTrue(query_asks_loyalty_program("how do stars work in the reward program"))

    def test_product_specific_rewards_not_loyalty_program(self):
        self.assertTrue(query_asks_product_specific_rewards("how many points for E30"))
        self.assertFalse(query_asks_product_specific_rewards("Colour Stars loyalty program overview"))

    def test_reward_synonyms_route_to_product_specific_rewards(self):
        for q in (
            "reward points for E30",
            "contractor loyalty points for Salt Seal",
            "dealer loyalty points for E70",
            "reward tokens for E30",
            "what is the contractor benefit for E30",
            "base benefit for Salt Seal",
        ):
            with self.subTest(q=q):
                self.assertTrue(query_has_product_reward_synonym(q))
                self.assertTrue(query_asks_product_specific_rewards(q))
                self.assertFalse(query_asks_loyalty_program(q))
                self.assertIn("REWARDS", detect_intents_rule(q))

    def test_reward_token_permutations_any_word_order(self):
        permutations = (
            "dealer token loyalty benefit for E30",
            "contractor program points reward Salt Seal",
            "heroes dealer benefit token E70",
            "loyalty contractor reward points for I50",
            "color stars benefit points for E30",  # not program overview — SKU lookup
            "token dealer contractor reward for Salt Seal",
            "benefit loyalty points E30",
        )
        for q in permutations:
            with self.subTest(q=q):
                self.assertTrue(query_mentions_rewards_domain(q), q)
                self.assertTrue(query_asks_product_specific_rewards(q), q)
                self.assertIn("REWARDS", detect_intents_rule(q))

    def test_product_benefits_not_reward_lookup(self):
        q = "what are the product benefits of E30"
        self.assertFalse(query_asks_product_specific_rewards(q))
        intents = detect_intents_rule(q)
        self.assertNotIn("REWARDS", intents)

    def test_loyalty_program_still_detected_for_scheme_overview(self):
        self.assertTrue(query_asks_loyalty_program("tell me about Colour Stars loyalty program FY27"))
        self.assertFalse(query_asks_product_specific_rewards("tell me about Colour Stars loyalty program FY27"))

    def test_primary_resolved_product_name_dict_and_object(self):
        self.assertEqual(
            primary_resolved_product_name([{"product_name": "Salt Seal"}]),
            "Salt Seal",
        )

        class P:
            product_name = "E30 EMULSION PAINT"

        self.assertEqual(primary_resolved_product_name([P()]), "E30 EMULSION PAINT")
        self.assertIsNone(primary_resolved_product_name([]))

    def test_enrich_rag_loyalty_hints(self):
        out = enrich_rag_query("fast track tiers", loyalty_context=True)
        self.assertIn("loyalty", out.lower())

    def test_enrich_empty_returns_empty(self):
        self.assertEqual(enrich_rag_query(""), "")

    def test_tabular_output_detection(self):
        self.assertTrue(query_requests_tabular_output("show prices in a table"))
        self.assertFalse(query_requests_tabular_output("what is the price"))

    def test_filter_loyalty_program_chunks(self):
        class Loyal:
            chunk_id = "rewards_heroes_chunk_1"
            file_name = "loyalty.pdf"
            product_name = ""
            text = "contractor reward scheme"
            payload = {}

        class Other:
            chunk_id = "pis_e30_chunk_1"
            file_name = "e30.pdf"
            product_name = "E30"
            text = "dilution ratio"
            payload = {}

        chunks = [Other(), Loyal(), Loyal(), Loyal(), Loyal()]
        filtered = filter_loyalty_program_chunks(chunks, min_keep=3)
        self.assertGreaterEqual(len(filtered), 3)
        self.assertTrue(all(chunk_looks_like_loyalty_collateral(c) for c in filtered[:3]))

    def test_filter_loyalty_empty_passthrough(self):
        self.assertEqual(filter_loyalty_program_chunks([]), [])

    def test_chunk_payload_dict_file_name(self):
        class C:
            chunk_id = ""
            file_name = ""
            product_name = ""
            text = ""
            payload = {"file_name": "ColourStars_Reward.pdf", "chunk_id": "r1"}

        self.assertTrue(chunk_looks_like_loyalty_collateral(C()))


class TestCategoryClarificationAndPaintQuantity(unittest.TestCase):
    def test_paint_quantity_detects_dining_table_dimensions(self):
        from backend.app.kb.product_catalog import is_paint_quantity_or_area_query

        q = "10 x 6 Dining table will require how much ltrs of PU/ Melamine + no.of coats required"
        self.assertTrue(is_paint_quantity_or_area_query(q.lower()))
        self.assertTrue(query_has_paint_quantity_and_coats(q))

    def test_enamels_pack_sizes_needs_clarification(self):
        from backend.app.answer.composer import compose
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.memory import ConversationState
        from backend.app.router import route

        q = "how many pack sizes in enamels?"
        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria(q)
        self.assertEqual(crit.get("criteria_type"), "category")
        self.assertTrue(query_needs_category_product_clarification(q, [], crit))

        state = ConversationState()
        state, resolved = route(q, state)
        self.assertTrue(resolved.get("category_product_clarification"))
        out = compose(resolved, state)
        resp = out.get("response") or ""
        self.assertIn("which exact product", resp.lower())
        self.assertIn("enamel", resp.lower())

    def test_scoped_shade_followup_skips_clarification(self):
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        eq = "For CALISTA EVER WASH: which shades do we offer"
        prods = cat.resolve_all_relevant_products(eq, None) or []
        crit = cat.get_products_for_query_criteria("which shades do we offer")
        self.assertFalse(
            query_needs_category_product_clarification("which shades do we offer", prods, crit)
        )

    def test_official_document_portal_detection(self):
        self.assertEqual(
            query_asks_official_document_portal("Where can I find the product information sheet?"),
            "pis",
        )
        self.assertEqual(
            query_asks_official_document_portal("How do I access warranty documents?"),
            "warranty",
        )
        self.assertEqual(
            query_asks_official_document_portal("Where to find PIS and warranty docs?"),
            "both",
        )
        self.assertIsNone(query_asks_official_document_portal("What is the warranty on Calista Ever Wash?"))

    def test_official_document_portal_compose_response(self):
        q = "Where can I download the PIS?"
        state = ConversationState()
        state, resolved = route(q, state)
        resolved["user_query"] = q
        out = compose(resolved, state)
        text = out.get("response") or ""
        self.assertIn("product-information-sheet", text.lower())
        self.assertIn("acmepaints.com", text.lower())

    def test_official_document_portal_warranty_link(self):
        body = format_official_document_portal_response("warranty")
        self.assertIn("acmepaints.com/warranty", body)

    def test_general_topic_clarification_metallic(self):
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.query_signals import (
            build_general_topic_clarification,
            format_general_topic_clarification_response,
            query_asks_general_product_overview,
        )

        q = "Can you tell me about metallic coat?"
        self.assertTrue(query_asks_general_product_overview(q))
        cat = get_product_catalog()
        clar = build_general_topic_clarification(q, [], cat)
        self.assertIsNotNone(clar)
        self.assertIn("metallic", clar["topic"].lower())
        body = format_general_topic_clarification_response(clar)
        self.assertIn("Metallic enamels", body)
        self.assertIn("Metallic wood finishes", body)
        self.assertIn("rephrase", body.lower())

    def test_general_topic_clarification_route_compose(self):
        q = "Can you tell me about metallic coat?"
        state = ConversationState()
        state, resolved = route(q, state)
        self.assertEqual(resolved.get("intents"), ["GENERAL_CLARIFICATION"])
        resolved["user_query"] = q
        out = compose(resolved, state)
        text = out.get("response") or ""
        self.assertIn("Metallic enamels", text)
        self.assertIn("Metallic wood finishes", text)

    def test_general_topic_clarification_skips_named_product(self):
        from backend.app.kb.product_catalog import get_product_catalog

        q = "tell me about dream effects metallic"
        cat = get_product_catalog()
        prods = cat.resolve_all_relevant_products(q, None) or []
        from backend.app.query_signals import build_general_topic_clarification

        self.assertIsNone(build_general_topic_clarification(q, prods, cat))

    def test_general_topic_clarification_enamels_category(self):
        from backend.app.kb.product_catalog import get_product_catalog
        from backend.app.query_signals import build_general_topic_clarification

        q = "tell me about enamels"
        cat = get_product_catalog()
        clar = build_general_topic_clarification(q, cat.resolve_all_relevant_products(q, None) or [], cat)
        self.assertIsNotNone(clar)
        self.assertGreaterEqual(len(clar.get("options") or []), 2)


if __name__ == "__main__":
    unittest.main()
