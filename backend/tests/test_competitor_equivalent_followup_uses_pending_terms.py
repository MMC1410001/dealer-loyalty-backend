import unittest
from unittest.mock import patch


class TestCompetitorEquivalentFollowupUsesPendingTerms(unittest.TestCase):
    def test_router_uses_pending_competitor_terms_for_equivalent_followup(self):
        from backend.app.router import route
        from backend.app.memory import ConversationState

        fake_rows = [{"row_json": {"row_id": "r1"}, "competitor_product_name": "Weathercoat", "acme_product_name": "Acme Exterior"}]

        class FakeJsonStore:
            def get_competitor_mapping_by_competitor(self, brand, product, max_results=10):
                if product and "weathercoat" in str(product).lower():
                    return list(fake_rows)
                return []

            def get_flipbook_by_competitor_product_names(self, names):
                return []

            def get_pricing(self, *args, **kwargs):
                return []

        state = ConversationState.from_session_memory({"pending_competitor_terms": ["weathercoat"]})

        with patch("backend.app.router.get_json_store", return_value=FakeJsonStore()):
            # Query asks for equivalents but doesn't name competitor products explicitly.
            st2, resolved = route("acme equivalent products for the said products", state)
        jr = resolved.get("json_results") or {}
        self.assertTrue(resolved.get("used_pending_competitor_terms"))
        self.assertIn("competitor_mapping_by_competitor", jr)
        self.assertTrue(jr["competitor_mapping_by_competitor"])

