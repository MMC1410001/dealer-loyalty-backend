import unittest


class TestWeathercoatNoInventedOpusSkus(unittest.TestCase):
    def test_strips_invented_e_skus_when_no_mapping(self):
        from types import SimpleNamespace
        from backend.services.agent_service import _strip_invented_acme_skus_for_competitor_range

        query = "tell me about the weather coat range of competitors and how our products compete with it"
        response = "\n".join(
            [
                "Acme Paints E70 Luxury Emulsion",
                "Competitor Equivalents: Apex Ultima, WeatherCoat Long Life",
                "Use E50 and E30 too.",
            ]
        )
        state = SimpleNamespace(resolved_products=[])
        resolved = {"json_results": {}}
        out = _strip_invented_acme_skus_for_competitor_range(query, response, state, resolved)
        self.assertNotIn("E70", out)
        self.assertNotIn("E50", out)
        self.assertNotIn("E30", out)

