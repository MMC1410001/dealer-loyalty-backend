import unittest

from backend.app.router import _query_asks_equivalent, _query_requests_internal_similar_products


class TestRouterInternalSimilarIntent(unittest.TestCase):
    def test_similar_products_query_is_not_forced_to_competitor_equivalent(self):
        q = "give products similar to wallnroof 10"
        self.assertFalse(_query_asks_equivalent(q))
        self.assertTrue(_query_requests_internal_similar_products(q))

    def test_competitor_equivalent_query_still_routes_as_equivalent(self):
        q = "what is acme equivalent of rival paints apex ultima"
        self.assertTrue(_query_asks_equivalent(q))

    def test_out_of_stock_pitch_query_triggers_internal_similar(self):
        q = "if wallnroof 12 is out of stock what products should i pitch"
        self.assertTrue(_query_requests_internal_similar_products(q))

