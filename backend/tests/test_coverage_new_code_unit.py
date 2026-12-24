"""Targeted unit tests to improve coverage on recently changed backend modules (Sonar new-code metrics).

These exercises pure helpers and static methods without full FastAPI/agent graphs where possible."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.src.util.regex_safe import (
    DEFAULT_MAX_REGEX_CHARS,
    clip_text_for_regex,
    parse_ambient_application_temp_c,
)


class TestRegexSafe(unittest.TestCase):
    def test_clip_returns_same_when_under_limit(self):
        self.assertEqual(clip_text_for_regex(""), "")
        self.assertEqual(clip_text_for_regex("abc"), "abc")
        self.assertEqual(clip_text_for_regex("abc", max_chars=10), "abc")

    def test_clip_truncates_over_limit(self):
        huge = "x" * (DEFAULT_MAX_REGEX_CHARS + 42)
        out = clip_text_for_regex(huge)
        self.assertEqual(len(out), DEFAULT_MAX_REGEX_CHARS)

    def test_parse_ambient_application_temp_c_variants(self):
        self.assertEqual(parse_ambient_application_temp_c("below 10°C or exceeds 40°c"), (10, 40))
        self.assertEqual(parse_ambient_application_temp_c("below 10° c or exceeds 40 c"), (10, 40))
        self.assertEqual(parse_ambient_application_temp_c("below 10 C or exceeds 40 C"), (10, 40))
        self.assertEqual(parse_ambient_application_temp_c("below 5°c or exceed 35°c"), (5, 35))
        self.assertIsNone(parse_ambient_application_temp_c("temperature between 10 and 40"))
        self.assertIsNone(parse_ambient_application_temp_c("below 100°C or exceeds 40°c"))
        self.assertIsNone(parse_ambient_application_temp_c("below 10°C or exceeds 40"))
        self.assertIsNone(parse_ambient_application_temp_c(""))
        self.assertIsNone(parse_ambient_application_temp_c("below 10 or exceeds 40"))
        self.assertIsNone(parse_ambient_application_temp_c("below 10° or exceeds 40°c"))


class TestJsonStorePure(unittest.TestCase):
    def test_reward_row_matches_baseproduct(self):
        from backend.app.kb.json_store import (
            _align_offer_price_cells_to_header,
            _header_pack_norms_from_container,
            _reward_row_matches_baseproduct,
        )

        self.assertTrue(_reward_row_matches_baseproduct("1", "1", None, ""))
        self.assertTrue(_reward_row_matches_baseproduct("2", None, "My Product Name", "MY PRODUCT NAME"))
        self.assertTrue(_reward_row_matches_baseproduct("961001", None, "SGE line", ""))
        self.assertFalse(_reward_row_matches_baseproduct("9", "8", "other", "CAT"))

        container = {"header_packs": [{"pack_label_norm": "1L"}, {"pack_label_norm": "20L"}]}
        self.assertEqual(_header_pack_norms_from_container(container), ["1L", "20L"])
        offer = {"price_cells": [{"mrp_inr": 1}, {"mrp_inr": 2}]}
        aligned = _align_offer_price_cells_to_header(container, offer)
        self.assertEqual(aligned["price_cells"][0]["pack_label_norm"], "1L")
        self.assertEqual(aligned["price_cells"][1]["pack_label_norm"], "20L")


class TestComposerParsers(unittest.TestCase):
    def test_margin_currency_and_packs(self):
        from backend.app.answer.composer import (
            _margin_calc_target,
            _parse_currency_amount,
            _parse_margin_percent,
            _parse_requested_pack_norms_from_query,
            _pack_sort_key,
        )

        self.assertAlmostEqual(_parse_margin_percent("dealer margin is 22 %"), 22.0)
        self.assertIsNone(_parse_margin_percent(""))

        amt = _parse_currency_amount("user cost is ₹1,234.50 (approx)")
        self.assertAlmostEqual(amt or 0, 1234.50)

        self.assertEqual(_margin_calc_target("dpl pricing"), "DPL")

        norms = _parse_requested_pack_norms_from_query("I need 10L and 20 litre packs")
        self.assertIn("10L", norms)
        self.assertIn("20L", norms)
        self.assertLess(_pack_sort_key("500ML"), _pack_sort_key("1L"))


class TestRouterHelpers(unittest.TestCase):
    def test_extract_product_phrase_and_vague(self):
        from backend.app.router import (
            _extract_leading_competitor_for_acme_equivalent_question,
            _extract_requested_product_phrase,
            _is_vague_recommendation,
            detect_intents_rule,
        )

        self.assertIn("ever clear", _extract_requested_product_phrase("tell me about Ever Clear warranty"))
        # Fallback scaffolding strip (Hinglish + English fluff)
        tail = _extract_requested_product_phrase("please kya mujhe About    Calista Neo")
        self.assertTrue(tail.strip())

        equiv = _extract_leading_competitor_for_acme_equivalent_question(
            "DURAFRESH SOLO – which is the acme equivalent?",
        )
        self.assertTrue(equiv.strip())

        self.assertTrue(_is_vague_recommendation("which paint is better?", []))
        self.assertFalse(_is_vague_recommendation("which paint is better?", [object(), object()]))
        self.assertFalse(_is_vague_recommendation("which paint is better? interior primer", []))

        intents = detect_intents_rule("what is warranty for calista")
        self.assertIn("WARRANTY", intents)


class TestStructuredFactStatementRegressions(unittest.TestCase):
    def test_true_false_style_statements_route_to_product_info(self):
        from backend.app.router import _structured_fact_types_for_query, detect_intents_rule

        feature_statement = "Style Super Bright offers superior whiteness"
        feature_intents = detect_intents_rule(feature_statement)
        self.assertIn("PRODUCT_INFO", feature_intents)
        self.assertIn("features", _structured_fact_types_for_query(feature_statement))

        technical_statement = "ALLDRY Total 2K Flex has elongation >200%"
        technical_intents = detect_intents_rule(technical_statement)
        self.assertIn("PRODUCT_INFO", technical_intents)
        self.assertIn("technical_specs", _structured_fact_types_for_query(technical_statement))

    def test_reverse_feature_lookup_detects_which_product_questions(self):
        from backend.app.kb.json_store import is_reverse_product_lookup_query

        self.assertTrue(
            is_reverse_product_lookup_query(
                "Which waterproofing product bridges cracks up to 2mm?"
            )
        )
        self.assertFalse(
            is_reverse_product_lookup_query("What is the warranty on Calista Ever Wash?")
        )

    def test_reverse_feature_lookup_ranks_products_by_feature(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_products_by_feature_query(
            "Which product offers superior dust pick-up resistance?",
            max_results=5,
        )
        names = [r.get("product_name") for r in rows]
        self.assertTrue(any("Neo Star" in (n or "") for n in names))

        warranty_rows = get_json_store().search_products_by_feature_query(
            "Which Acme Paints product offers a 9-year warranty?",
            max_results=5,
        )
        self.assertTrue(
            any("Pure Elegance" in (r.get("product_name") or "") for r in warranty_rows)
        )

    def test_wall_coating_coverage_reverse_lookup_prefers_flipbook_match(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_products_by_feature_query(
            "Which wall coating has the highest coverage of 100-120 sq ft/ltr for 2 coats?",
            max_results=5,
        )
        self.assertTrue(rows)
        self.assertEqual(rows[0].get("product_name"), "Color Fresh")

    def test_wall_coating_base_shade_count_eight(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_products_by_feature_query(
            "Which wall coating comes in 8 base shades?",
            max_results=3,
        )
        self.assertTrue(any("True Look" in (r.get("product_name") or "") for r in rows))

    def test_reverse_feature_lookup_compose_answer_not_catalog_miss(self):
        from backend.app.answer.composer import compose
        from backend.app.memory import ConversationState
        from backend.app.router import route

        q = "Which product has a high coverage of 130-150 sq.ft/ltr?"
        state = ConversationState()
        state, resolved = route(q, state)
        self.assertFalse(resolved.get("product_not_found"))
        self.assertTrue(resolved.get("reverse_feature_lookup"))
        composed = compose(resolved, state)
        resp = (composed.get("response") or "").lower()
        self.assertNotIn("isn't in our acme paints catalog", resp)
        self.assertIn("best matches your question", resp)

    def test_feature_statement_searches_structured_product_facts(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_product_structured_facts(
            "Style Super Bright offers superior whiteness",
            fact_types=["features", "technical_specs"],
            max_results=5,
        )

        self.assertTrue(
            any(
                r.get("product_name") in ("Super Bright", "Style Super Bright", "Acme Paints Style Super Bright")
                and "brightness" in str((r.get("row_json") or {}).get("facts")).lower()
                for r in rows
            )
        )

    def test_technical_statement_searches_fact_text_not_just_product_name(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_product_structured_facts(
            "ALLDRY Total 2K Flex has elongation >200%",
            fact_types=["features", "technical_specs"],
            max_results=5,
        )

        self.assertTrue(any(r.get("product_name") == "Total 2K Flex" for r in rows))
        self.assertTrue(any("Elongation" in str((r.get("row_json") or {}).get("facts")) for r in rows))

    def test_warranty_statement_falls_back_to_structured_flipbook_when_table_lacks_exact_product(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_warranty_comparison(
            "What is the warranty period for ALLWOOD PU Interior products?",
            max_results=3,
        )

        self.assertTrue(rows)
        hit = next(
            (
                r
                for r in rows
                if "PU Interior" in (r.get("product_name") or "")
                and "2" in str((r.get("row_json") or {}).get("warranty_raw") or "").upper()
            ),
            None,
        )
        self.assertIsNotNone(hit)
        self.assertIn(hit.get("dataset"), ("flipbook", "pis_warranty_supplement", "product_warranty comparison"))

    def test_na_specs_do_not_outrank_real_melamine_coverage(self):
        from backend.app.kb.json_store import get_json_store

        rows = get_json_store().search_product_structured_facts(
            "What is the coverage for ALLWOOD Melamine products?",
            fact_types=["coverage"],
            max_results=8,
        )

        self.assertTrue(rows)
        melamine_cov = next(
            (
                r
                for r in rows
                if "melamine" in (r.get("product_name") or "").lower()
                and "80" in str((r.get("row_json") or {}).get("facts"))
            ),
            None,
        )
        self.assertIsNotNone(melamine_cov)
        self.assertNotIn("Thinner", melamine_cov.get("product_name") or "")

    def test_sheen_and_voc_statement_cues_use_structured_fact_fields(self):
        from backend.app.kb.json_store import get_json_store
        from backend.app.router import _structured_fact_types_for_query

        self.assertIn("features", _structured_fact_types_for_query("What is the VOC content of One Pure Elegance?"))

        rows = get_json_store().search_product_structured_facts(
            "What is the sheen level (on glass plate) for Acme Paints One Pure Legend?",
            fact_types=["technical_specs", "features"],
            max_results=3,
        )

        self.assertTrue(
            any(
                "PURE LEGEND" in (r.get("product_name") or "").upper()
                and "sheen" in str((r.get("row_json") or {}).get("facts")).lower()
                for r in rows
            )
        )


class TestPisWarrantySupplement(unittest.TestCase):
    def test_extractor_parses_coverage_dilution_warranty(self):
        from backend.app.kb.pis_supplement_extractor import (
            extract_specs_from_text,
            extract_warranty_from_text,
        )

        text = """
        Calista Ever Wash
        Coverage: 140-160 sq.ft./L for 2 coat application
        Dilution with water: 50-60%
        6 YEARS WARRANTY
        Superior washability and stain resistance
        """
        specs = extract_specs_from_text(text)
        names = {s.get("name") for s in specs}
        self.assertIn("Coverage", names)
        cov = next(s for s in specs if s.get("name") == "Coverage")
        self.assertEqual(cov.get("unit"), "sq.ft./L")
        self.assertIn("Dilution", names)
        warranty = extract_warranty_from_text(text)
        self.assertEqual(warranty.get("duration_years"), 6)

    def test_extractor_parses_coverage_sqft_per_kg(self):
        from backend.app.kb.pis_supplement_extractor import extract_specs_from_text

        text = "Achieve a forced coverage of 15 sq ft/kg/coat for 2 coats."
        specs = extract_specs_from_text(text)
        cov = next(s for s in specs if s.get("name") == "Coverage")
        self.assertEqual(cov.get("value_min"), 15.0)
        self.assertIn("kg", (cov.get("unit") or "").lower())

    def test_extractor_parses_application_temperature_range(self):
        from backend.app.kb.pis_supplement_extractor import extract_specs_from_text

        text = "Apply when temperature is below 10°C or exceeds 40°c."
        specs = extract_specs_from_text(text)
        temp = next(s for s in specs if s.get("name") == "Application Temperature")
        self.assertEqual(temp.get("value_min"), 10)
        self.assertEqual(temp.get("value_max"), 40)
        self.assertEqual(temp.get("unit"), "°C")

    def test_format_coverage_includes_imperial_uom_from_note(self):
        from backend.app.kb.coverage_uom import format_coverage_spec

        spec = {
            "name": "Coverage",
            "value_min": 5.11,
            "value_max": 5.57,
            "unit": "sq.m/L",
            "note": "55-60 sq.ft/L for two coats",
            "coats": 2,
        }
        out = format_coverage_spec(spec, prefer_imperial=True)
        self.assertIn("55-60", out)
        self.assertIn("sq.ft", out.lower())
        self.assertIn("2 coats", out)

    def test_mcq_coverage_answer_includes_unit(self):
        from backend.app.kb.mcq_resolver import _format_structured_fact_value

        text = _format_structured_fact_value(
            "coverage",
            [{"name": "Coverage", "value_min": 9, "value_max": 10, "unit": "sq.ft./kg", "coats": 2}],
        )
        self.assertIn("9-10", text)
        self.assertIn("sq.ft", text.lower())

    def test_supplement_dataset_registered_in_structured_search(self):
        from backend.app.kb.json_store import _DATASET_PIS_WARRANTY_SUPPLEMENT, _STRUCTURED_FACT_DATASETS

        self.assertEqual(_STRUCTURED_FACT_DATASETS[0], _DATASET_PIS_WARRANTY_SUPPLEMENT)

    def test_supplement_path_detection(self):
        from backend.app.kb.pis_supplement_sync import is_pis_or_warranty_pdf

        rag = Path(__file__).resolve().parents[1] / "data" / "improved" / "RAG"
        pis = rag / "Product Information Sheets" / "Prime" / "Exteriors" / "Prime E10 PIS.pdf"
        war = rag / "Warranty" / "One" / "one-true-life-warranty-document.pdf"
        other = rag / "CHS Prime Booklet.pdf"
        if pis.is_file():
            self.assertTrue(is_pis_or_warranty_pdf(pis, rag))
        if war.is_file():
            self.assertTrue(is_pis_or_warranty_pdf(war, rag))
        if other.is_file():
            self.assertFalse(is_pis_or_warranty_pdf(other, rag))

    def test_supplement_json_loads_without_error(self):
        from backend.app.kb.json_store import get_json_store

        store = get_json_store()
        conn = store._conn()
        try:
            doc = store._load_improved_json_doc(conn, "pis_warranty_supplement")
        finally:
            conn.close()
        self.assertIsNotNone(doc)
        self.assertEqual(doc.get("doc_id"), "pis_warranty_supplement")


class TestRouterLexicon(unittest.TestCase):
    def test_lexicon_strings_exist(self):
        from backend.app.router_lexicon import LX

        self.assertIsInstance(LX.RE_ACME_EQUIVALENT, str)
        self.assertGreater(len(LX.RE_ACME_EQUIVALENT), 5)


class TestResourceAuth(unittest.TestCase):
    def test_resolve_claimed_persona_strict_mismatch(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        from backend.security.resource_auth import (
            authenticated_user_id,
            resolve_claimed_persona,
            resolve_claimed_user_id,
            resolve_session_create_persona,
        )

        scope = {"type": "http", "headers": [], "state": {}}
        request = Request(scope)
        request.state.api_user_id = "jwt-u1"
        request.state.api_persona = "internal"

        self.assertEqual(authenticated_user_id(request), "jwt-u1")
        self.assertEqual(resolve_claimed_user_id(request, "anonymous"), "jwt-u1")

        with self.assertRaises(HTTPException) as exc:
            resolve_claimed_persona(request, "dealer", strict_mismatch=True)
        self.assertEqual(exc.exception.status_code, 403)

        self.assertEqual(resolve_session_create_persona(request, "dealer"), "dealer")

    def test_require_session_owner_skipped_when_ownership_off(self):
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_session_owner

        old = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_secret = ra.settings.API_JWT_SECRET
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = False
            ra.settings.API_JWT_SECRET = ""
            scope = {"type": "http", "headers": [], "state": {}}
            request = Request(scope)
            require_session_owner(request, "any-session")
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old
            ra.settings.API_JWT_SECRET = old_secret

    def test_resolve_claimed_user_id_without_jwt(self):
        from starlette.requests import Request

        from backend.security.resource_auth import resolve_claimed_user_id

        request = Request({"type": "http", "headers": [], "state": {}})
        self.assertEqual(resolve_claimed_user_id(request, "client-1"), "client-1")
        self.assertEqual(resolve_claimed_user_id(request, ""), "anonymous")

    def test_resolve_claimed_persona_defaults_to_dealer(self):
        from starlette.requests import Request

        from backend.security.resource_auth import resolve_claimed_persona

        request = Request({"type": "http", "headers": [], "state": {}})
        self.assertEqual(resolve_claimed_persona(request, "invalid"), "dealer")
        self.assertEqual(resolve_claimed_persona(request, "internal"), "internal")

    def test_resolve_session_create_persona_invalid(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        from backend.security.resource_auth import resolve_session_create_persona

        request = Request({"type": "http", "headers": [], "state": {}})
        with self.assertRaises(HTTPException) as exc:
            resolve_session_create_persona(request, "guest")
        self.assertEqual(exc.exception.status_code, 422)

    def test_require_session_owner_mismatch_forbidden(self):
        from unittest.mock import patch

        from fastapi import HTTPException
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_session_owner

        store = MagicMock()
        store.get_session.return_value = SimpleNamespace(user_id="other-user")
        old_enforce = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_jwt = ra.settings.API_REQUIRE_JWT
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = True
            ra.settings.API_REQUIRE_JWT = True
            request = Request({"type": "http", "headers": [], "state": {}})
            request.state.api_user_id = "jwt-user"
            with patch("backend.security.resource_auth.get_session_store", return_value=store):
                with self.assertRaises(HTTPException) as exc:
                    require_session_owner(request, "sess-99")
            self.assertEqual(exc.exception.status_code, 403)
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old_enforce
            ra.settings.API_REQUIRE_JWT = old_jwt

    def test_require_message_owner_not_found(self):
        from unittest.mock import patch

        from fastapi import HTTPException
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_message_owner

        store = MagicMock()
        store.get_message_owner_user_id.return_value = None
        old_enforce = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_jwt = ra.settings.API_REQUIRE_JWT
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = True
            ra.settings.API_REQUIRE_JWT = True
            request = Request({"type": "http", "headers": [], "state": {}})
            request.state.api_user_id = "jwt-user"
            with patch("backend.security.resource_auth.get_session_store", return_value=store):
                with self.assertRaises(HTTPException) as exc:
                    require_message_owner(request, "msg-missing")
            self.assertEqual(exc.exception.status_code, 404)
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old_enforce
            ra.settings.API_REQUIRE_JWT = old_jwt

    def test_require_authenticated_user_messages(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_authenticated_user

        request = Request({"type": "http", "headers": [], "state": {}})
        old_enforce = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_secret = ra.settings.API_JWT_SECRET
        old_jwt = ra.settings.API_REQUIRE_JWT
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = False
            ra.settings.API_JWT_SECRET = ""
            ra.settings.API_REQUIRE_JWT = False
            with self.assertRaises(HTTPException) as exc:
                require_authenticated_user(request)
            self.assertEqual(exc.exception.status_code, 401)
            self.assertIn("for this resource", exc.exception.detail)

            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = True
            ra.settings.API_REQUIRE_JWT = True
            with self.assertRaises(HTTPException) as exc2:
                require_authenticated_user(request)
            self.assertIn("Authentication required", exc2.exception.detail)
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old_enforce
            ra.settings.API_JWT_SECRET = old_secret
            ra.settings.API_REQUIRE_JWT = old_jwt

    def test_resolve_claimed_user_id_strict_mismatch(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        from backend.security.resource_auth import resolve_claimed_user_id

        request = Request({"type": "http", "headers": [], "state": {}})
        request.state.api_user_id = "jwt-u1"
        with self.assertRaises(HTTPException) as exc:
            resolve_claimed_user_id(request, "other-client", strict_mismatch=True)
        self.assertEqual(exc.exception.status_code, 403)

    def test_require_session_owner_not_found(self):
        from unittest.mock import patch

        from fastapi import HTTPException
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_session_owner

        store = MagicMock()
        store.get_session.return_value = None
        old_enforce = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_jwt = ra.settings.API_REQUIRE_JWT
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = True
            ra.settings.API_REQUIRE_JWT = True
            request = Request({"type": "http", "headers": [], "state": {}})
            request.state.api_user_id = "jwt-user"
            with patch("backend.security.resource_auth.get_session_store", return_value=store):
                with self.assertRaises(HTTPException) as exc:
                    require_session_owner(request, "missing-sess")
            self.assertEqual(exc.exception.status_code, 404)
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old_enforce
            ra.settings.API_REQUIRE_JWT = old_jwt

    def test_require_message_owner_mismatch(self):
        from unittest.mock import patch

        from fastapi import HTTPException
        from starlette.requests import Request

        import backend.security.resource_auth as ra
        from backend.security.resource_auth import require_message_owner

        store = MagicMock()
        store.get_message_owner_user_id.return_value = "other-user"
        old_enforce = ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP
        old_jwt = ra.settings.API_REQUIRE_JWT
        try:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = True
            ra.settings.API_REQUIRE_JWT = True
            request = Request({"type": "http", "headers": [], "state": {}})
            request.state.api_user_id = "jwt-user"
            with patch("backend.security.resource_auth.get_session_store", return_value=store):
                with self.assertRaises(HTTPException) as exc:
                    require_message_owner(request, "msg-1")
            self.assertEqual(exc.exception.status_code, 403)
        finally:
            ra.settings.API_ENFORCE_RESOURCE_OWNERSHIP = old_enforce
            ra.settings.API_REQUIRE_JWT = old_jwt


class TestChatRouterPure(unittest.TestCase):
    def test_effective_identity_and_sse(self):
        from backend.routers.chat import _effective_persona, _effective_user_id, _sse_event_line

        req = MagicMock()
        req.state = SimpleNamespace(api_user_id="jwt-sub")
        self.assertEqual(_effective_user_id(req, "anonymous"), "jwt-sub")
        req.state = SimpleNamespace(api_user_id=None)
        self.assertEqual(_effective_user_id(req, "anon"), "anon")

        req.state = SimpleNamespace(api_persona="dealer")
        self.assertEqual(_effective_persona(req, "guest"), "dealer")

        self.assertIsNotNone(_sse_event_line("delta", "hello"))
        self.assertIsNotNone(_sse_event_line("final", {"ok": True}))
        self.assertIsNotNone(_sse_event_line("error", "x"))
        self.assertIsNone(_sse_event_line("unknown", {}))


class TestLLMServiceStatic(unittest.TestCase):
    def test_normalize_empty_and_sources_strip(self):
        from backend.src.generation.llm_service import LLMService

        self.assertEqual(LLMService._normalize_markdown_format(""), "")
        t, used, explicit = LLMService._parse_and_strip_sources_used("Answer here.\n\nSOURCES_USED: 1 , 3\n")
        self.assertFalse("SOURCES_USED" in t.upper())
        self.assertEqual(used, {1, 3})
        self.assertTrue(explicit)
        t2, used2, ex2 = LLMService._parse_and_strip_sources_used("No trailer")
        self.assertEqual(t2, "No trailer")
        self.assertEqual(used2, set())
        self.assertFalse(ex2)

    def test_merge_ordered_list_handles_colon_marker(self):
        from backend.src.generation.llm_service import LLMService

        md = LLMService._merge_broken_ordered_list_markdown("Steps:\n1.\nContinue here\n")
        self.assertIn("1.", md)
        self.assertIn("Continue here", md)


class TestPdfExtractHelpers(unittest.TestCase):
    def test_spacing_and_stem_segments(self):
        from backend.src.generation.pdf_text_spacing import normalize_pdf_extract_spacing
        from backend.src.ingestion.pdf_processor import _filename_stem_to_document_id_segment

        out = normalize_pdf_extract_spacing("Dilute1litreof water")
        self.assertNotEqual(out, "")
        self.assertEqual(_filename_stem_to_document_id_segment("1.2 AllWood-PU-info"), "allwood_pu_info")


class TestRetryAndClassifyHelpers(unittest.TestCase):
    def test_retry_filter_and_reformulate(self):
        from backend.src.agent.nodes.retry import get_broadened_filter, reformulate_query

        self.assertEqual(get_broadened_filter("pricing", 99), None)
        r1 = reformulate_query("what is the price?", "pricing", retry_count=1)
        self.assertTrue(r1.strip())
        r2 = reformulate_query("what is the price exactly today?", "general", retry_count=1)
        self.assertTrue(len(r2) <= len("what is the price exactly today?") + 100)

    def test_classify_smalltalk_probe_signal(self):
        from backend.src.agent.nodes.classify import _has_product_or_intent_signal

        self.assertTrue(_has_product_or_intent_signal("tell me i50 specs"))
        self.assertFalse(_has_product_or_intent_signal("purely gibberish zzzzzz"))

    def test_detect_smalltalk_rule_based(self):
        from backend.app.guardrails import detect_smalltalk_intent

        self.assertEqual(detect_smalltalk_intent("hi")[0], "greeting")
        self.assertEqual(detect_smalltalk_intent("hiiii")[0], "greeting")
        self.assertEqual(detect_smalltalk_intent("thanks")[0], "thanks")
        self.assertEqual(detect_smalltalk_intent("ok")[0], "ack")
        self.assertEqual(detect_smalltalk_intent("tell me i50 specs")[0], None)


class TestProductCatalogSubbrandSignals(unittest.TestCase):
    def test_explicit_subbrand_and_keyword_boundary(self):
        from backend.app.kb.product_catalog import (
            _explicit_subbrand_family_query,
            _query_mentions_category_keyword,
        )

        self.assertTrue(_explicit_subbrand_family_query("one products range deals"))
        self.assertTrue(_query_mentions_category_keyword("primer", "which primer should I buy"))


class TestApiJwtCoverage(unittest.TestCase):
    def test_hs256_disabled_raises(self):
        import backend.src.config.settings as cfg
        from backend.security.api_jwt import create_access_token

        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = False
            with self.assertRaises(ValueError):
                create_access_token(user_id="u1")
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow

    def test_missing_secret_raises(self):
        import backend.src.config.settings as cfg
        from backend.security.api_jwt import _jwt_signing_key

        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        old_secret = cfg.settings.API_JWT_SECRET
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = True
            cfg.settings.API_JWT_SECRET = ""
            with self.assertRaises(ValueError):
                _jwt_signing_key()
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow
            cfg.settings.API_JWT_SECRET = old_secret

    def test_unsupported_algorithm_raises(self):
        import backend.src.config.settings as cfg
        from backend.security.api_jwt import _jwt_signing_key

        old_alg = cfg.settings.API_JWT_ALGORITHM
        try:
            cfg.settings.API_JWT_ALGORITHM = "RS512"
            with self.assertRaises(ValueError):
                _jwt_signing_key()
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg

    def test_decode_rejects_wrong_typ(self):
        import time

        import jwt
        from jwt.exceptions import InvalidTokenError

        import backend.src.config.settings as cfg
        from backend.security.api_jwt import JWT_TYP, api_jwt_audience, decode_access_token

        secret = "y" * 32
        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        old_secret = cfg.settings.API_JWT_SECRET
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = True
            cfg.settings.API_JWT_SECRET = secret
            now = int(time.time())
            bad = jwt.encode(
                {
                    "sub": "u1",
                    "iat": now,
                    "exp": now + 300,
                    "typ": "wrong",
                    "tv": 1,
                    "aud": api_jwt_audience(),
                },
                secret,
                algorithm="HS256",
            )
            with self.assertRaises(InvalidTokenError):
                decode_access_token(bad)
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow
            cfg.settings.API_JWT_SECRET = old_secret

    def test_ttl_capped_at_thirty_minutes(self):
        import jwt

        import backend.src.config.settings as cfg
        from backend.security.api_jwt import create_access_token

        secret = "z" * 32
        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        old_secret = cfg.settings.API_JWT_SECRET
        old_ttl = cfg.settings.API_JWT_EXPIRE_MINUTES
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = True
            cfg.settings.API_JWT_SECRET = secret
            cfg.settings.API_JWT_EXPIRE_MINUTES = 120
            tok = create_access_token(user_id="u1")
            payload = jwt.decode(tok, secret, algorithms=["HS256"], audience=cfg.settings.API_JWT_AUDIENCE or "acme-paints-api")
            self.assertLessEqual(payload["exp"] - payload["iat"], 30 * 60)
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow
            cfg.settings.API_JWT_SECRET = old_secret
            cfg.settings.API_JWT_EXPIRE_MINUTES = old_ttl

    def test_rs256_missing_private_key_raises(self):
        import backend.src.config.settings as cfg
        from backend.security.api_jwt import _jwt_signing_key

        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_key = cfg.settings.API_JWT_PRIVATE_KEY_PEM
        try:
            cfg.settings.API_JWT_ALGORITHM = "RS256"
            cfg.settings.API_JWT_PRIVATE_KEY_PEM = ""
            with self.assertRaises(ValueError):
                _jwt_signing_key()
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_PRIVATE_KEY_PEM = old_key

    def test_verification_key_missing_secret_raises(self):
        from jwt.exceptions import InvalidTokenError

        import backend.src.config.settings as cfg
        from backend.security.api_jwt import _jwt_verification_key

        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        old_secret = cfg.settings.API_JWT_SECRET
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = True
            cfg.settings.API_JWT_SECRET = ""
            with self.assertRaises(InvalidTokenError):
                _jwt_verification_key()
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow
            cfg.settings.API_JWT_SECRET = old_secret

    def test_hs256_short_secret_still_signs(self):
        import backend.src.config.settings as cfg
        from backend.security.api_jwt import _jwt_signing_key

        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_allow = cfg.settings.API_JWT_ALLOW_HS256
        old_secret = cfg.settings.API_JWT_SECRET
        try:
            cfg.settings.API_JWT_ALGORITHM = "HS256"
            cfg.settings.API_JWT_ALLOW_HS256 = True
            cfg.settings.API_JWT_SECRET = "short-secret-for-test"
            self.assertEqual(_jwt_signing_key(), "short-secret-for-test")
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_ALLOW_HS256 = old_allow
            cfg.settings.API_JWT_SECRET = old_secret

    def test_rs256_roundtrip(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa

        import backend.src.config.settings as cfg
        from backend.security.api_jwt import create_access_token, decode_access_token

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        private_pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()
        public_pem = (
            key.public_key()
            .public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            .decode()
        )
        old_alg = cfg.settings.API_JWT_ALGORITHM
        old_priv = cfg.settings.API_JWT_PRIVATE_KEY_PEM
        old_pub = cfg.settings.API_JWT_PUBLIC_KEY_PEM
        try:
            cfg.settings.API_JWT_ALGORITHM = "RS256"
            cfg.settings.API_JWT_PRIVATE_KEY_PEM = private_pem
            cfg.settings.API_JWT_PUBLIC_KEY_PEM = public_pem
            tok = create_access_token(user_id="rs-user")
            claims = decode_access_token(tok)
            self.assertEqual(claims["sub"], "rs-user")
        finally:
            cfg.settings.API_JWT_ALGORITHM = old_alg
            cfg.settings.API_JWT_PRIVATE_KEY_PEM = old_priv
            cfg.settings.API_JWT_PUBLIC_KEY_PEM = old_pub


class TestQuerySignalsCoverage(unittest.TestCase):
    def test_category_list_and_product_specific_fact(self):
        from backend.app.query_signals import (
            format_category_product_clarification_response,
            primary_resolved_product_name,
            query_asks_category_product_list,
            query_asks_product_specific_fact,
            query_has_paint_quantity_and_coats,
            query_needs_category_product_clarification,
        )

        self.assertTrue(query_asks_category_product_list("what products do we have in enamels"))
        self.assertTrue(query_asks_product_specific_fact("how many pack sizes for e30"))
        self.assertFalse(query_asks_product_specific_fact("what products under prime"))
        self.assertEqual(
            primary_resolved_product_name([{"baseProductName": "Salt Seal"}]),
            "Salt Seal",
        )
        self.assertFalse(query_has_paint_quantity_and_coats("how much paint for 10x6 wall"))

        crit = {
            "criteria_type": "category",
            "criteria_label": "Enamels",
            "count": 3,
            "products": [
                {"product_name": "Sparkle Gloss Enamel"},
                {"product_name": "Calista Ever Clear"},
                {"product_name": "Metal Primer"},
            ],
        }
        self.assertTrue(
            query_needs_category_product_clarification("pack sizes in enamels", [], crit)
        )
        resp = format_category_product_clarification_response(
            "pack sizes in enamels", crit, fact_hint="pack sizes"
        )
        self.assertIn("Sparkle Gloss Enamel", resp)
        self.assertIn("which exact product", resp.lower())

        coat_resp = format_category_product_clarification_response(
            "how many coats in enamels", crit
        )
        self.assertIn("coats", coat_resp.lower())

        paint_resp = format_category_product_clarification_response(
            "how much paint for enamels", crit
        )
        self.assertIn("litres", paint_resp.lower())

    def test_enrich_rag_paint_quantity_hints(self):
        from backend.app.query_signals import enrich_rag_query

        out = enrich_rag_query(
            "how much paint for 10 by 6 room",
            resolved_products=[{"product_name": "E30 EMULSION PAINT"}],
        )
        self.assertIn("coverage", out.lower())
        self.assertIn("E30", out)

    def test_reward_and_loyalty_edge_branches(self):
        from backend.app.query_signals import (
            filter_loyalty_program_chunks,
            primary_resolved_product_name,
            query_asks_loyalty_program,
            query_asks_product_specific_rewards,
            query_has_product_reward_synonym,
            query_mentions_rewards_domain,
        )

        self.assertIsNone(primary_resolved_product_name([None, {}]))
        self.assertTrue(query_mentions_rewards_domain("dealer points"))
        self.assertTrue(query_has_product_reward_synonym("how many points"))
        self.assertTrue(query_asks_loyalty_program("how do stars work in reward program"))
        self.assertTrue(query_asks_product_specific_rewards("heroes dealer benefit token E70"))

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

        chunks = [Other(), Other(), Other(), Loyal()]
        filtered = filter_loyalty_program_chunks(chunks, min_keep=4)
        self.assertEqual(len(filtered), 4)

        no_loyalty = filter_loyalty_program_chunks([Other(), Other()], min_keep=4)
        self.assertEqual(len(no_loyalty), 2)


class TestWarrantyQueryCoverage(unittest.TestCase):
    def test_summary_only_requires_explicit_warranty(self):
        from backend.app.warranty_query import (
            rag_warranty_chunk_is_schedule_table,
            warranty_query_summary_only,
            warranty_query_wants_schedule_detail,
        )

        self.assertFalse(warranty_query_summary_only("give bv70 warranty", explicit_warranty=False))
        self.assertTrue(warranty_query_summary_only("give bv70 warranty", explicit_warranty=True))
        self.assertFalse(warranty_query_summary_only("warranty exclusions for bv70", explicit_warranty=True))
        self.assertTrue(warranty_query_wants_schedule_detail("warranty exclusions for bv70"))
        self.assertFalse(rag_warranty_chunk_is_schedule_table(""))
        self.assertFalse(rag_warranty_chunk_is_schedule_table("single replacement cost mention only"))
        self.assertTrue(
            rag_warranty_chunk_is_schedule_table(
                "replacement cost schedule chalking flaking peeling shade fading fungal growth"
            )
        )
        self.assertTrue(
            rag_warranty_chunk_is_schedule_table(
                "replacement cost for e50 topcoat with year bands 0-1 and 11-12"
            )
        )


class TestMigrateEmb(unittest.TestCase):
    def test_main_exits_with_message(self):
        from backend.src.migrate_emb import main

        with self.assertRaises(SystemExit) as ctx:
            main()
        self.assertEqual(ctx.exception.code, "migrate_emb.py was intentionally removed (historical commented-out script).")

    def test_module_entrypoint(self):
        import runpy

        with self.assertRaises(SystemExit) as ctx:
            runpy.run_module("backend.src.migrate_emb", run_name="__main__")
        self.assertIn("intentionally removed", str(ctx.exception))


class TestQdrantConnection(unittest.TestCase):
    def test_connect_local_uses_path(self):
        from unittest.mock import MagicMock, patch

        import backend.src.config.settings as cfg
        from backend.src.config.qdrant_connection import connect_qdrant

        old_url = cfg.settings.QDRANT_URL
        try:
            cfg.settings.QDRANT_URL = ""
            with patch("backend.src.config.qdrant_connection.QdrantClient") as mock_client:
                mock_client.return_value = MagicMock()
                info = connect_qdrant(qdrant_path="data/qdrant_test")
            self.assertEqual(info.mode, "local")
            self.assertIn("qdrant_test", info.info)
        finally:
            cfg.settings.QDRANT_URL = old_url

    def test_connect_remote_uses_url(self):
        from unittest.mock import MagicMock, patch

        from backend.src.config.qdrant_connection import connect_qdrant

        with patch("backend.src.config.qdrant_connection.QdrantClient") as mock_client:
            mock_client.return_value = MagicMock()
            info = connect_qdrant(qdrant_url="http://qdrant:6333")
        self.assertEqual(info.mode, "remote")
        self.assertEqual(info.info, "http://qdrant:6333")

    def test_connect_failure_raises(self):
        from unittest.mock import patch

        from backend.src.config.exceptions import QdrantConnectionError
        from backend.src.config.qdrant_connection import connect_qdrant

        with patch(
            "backend.src.config.qdrant_connection.QdrantClient",
            side_effect=RuntimeError("down"),
        ):
            with self.assertRaises(QdrantConnectionError):
                connect_qdrant(qdrant_url="http://qdrant:6333")

