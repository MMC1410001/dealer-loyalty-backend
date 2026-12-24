import unittest

from unittest.mock import patch

from backend.src.search.web_search import (
    competitor_domains_for_text,
    query_requests_competitor_brand_web_search,
)


class TestCompetitorWebSearchTrigger(unittest.TestCase):
    def test_competes_with_triggers(self):
        self.assertTrue(query_requests_competitor_brand_web_search("Who competes with Everwash in the market?"))

    def test_hinglish_muqaabla_triggers(self):
        self.assertTrue(query_requests_competitor_brand_web_search("Everwash ka muqabla kis se hai?"))

    def test_internal_compare_does_not_trigger(self):
        self.assertFalse(query_requests_competitor_brand_web_search("Compare Prime E30 vs Prime E50"))

    def test_competitor_domains_for_text_picks_specific_site(self):
        doms = competitor_domains_for_text("Rival Paints Tractor Spark")
        self.assertIn("rivalpaints.com", doms)

    def test_competitor_domains_for_weathercoat(self):
        doms = competitor_domains_for_text("Weather Coat range")
        self.assertIn("rivalpaints.com", doms)


class TestCompetitorWebSupplementTargeting(unittest.TestCase):
    def test_force_supplement_uses_competitor_terms_and_domains(self):
        # Patch network call; verify query + domains are competitor-focused.
        from backend.services import agent_service as ag

        calls = {}

        def _fake_search(q, domains=None, max_results=None, freshness=None):
            calls["q"] = q
            calls["domains"] = domains
            return []

        with patch.object(ag.app_settings, "WEB_SEARCH_SUPPLEMENT_COMPETITOR_COMPARISON", True), patch.object(
            ag.app_settings, "BRAVE_SEARCH_API_KEY", "x"
        ), patch("backend.src.search.web_search.search_whitelisted_web", side_effect=_fake_search):
            ag._competitor_web_supplement_search_results(
                "difference between Tractor Spark and Color Fresh",
                competitor_terms=["Tractor Spark", "Color Fresh", "Rival Paints"],
                force=True,
            )
        self.assertIn("Tractor Spark", calls.get("q", ""))
        self.assertTrue(any("rivalpaints.com" in (d or "") for d in (calls.get("domains") or [])))

    def test_force_supplement_targets_competitor_equivalents_not_generic(self):
        from backend.services import agent_service as ag

        calls = {}

        def _fake_search(q, domains=None, max_results=None, freshness=None):
            calls["q"] = q
            calls["domains"] = domains
            return []

        with patch.object(ag.app_settings, "WEB_SEARCH_SUPPLEMENT_COMPETITOR_COMPARISON", True), patch.object(
            ag.app_settings, "BRAVE_SEARCH_API_KEY", "x"
        ), patch("backend.src.search.web_search.search_whitelisted_web", side_effect=_fake_search):
            ag._competitor_web_supplement_search_results(
                "who is competition",
                competitor_terms=["Calista Ever Wash", "Apcolite", "Rangoli", "Beauty Gold"],
                force=True,
            )
        q = calls.get("q", "")
        self.assertIn("Apcolite", q)
        self.assertTrue(any("rivalpaints.com" in (d or "") for d in (calls.get("domains") or [])))

