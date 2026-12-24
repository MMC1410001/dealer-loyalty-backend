import unittest

from backend.app.router import _query_for_intent_detection


class TestRouterIntentCarryover(unittest.TestCase):
    def test_product_details_query_does_not_inherit_competitor_suffix(self):
        q = "give details on bv70"
        out = _query_for_intent_detection(q, "COMPETITOR_COMPARISON")
        self.assertEqual(out, q)

