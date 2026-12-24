"""JSON row product-name matching must not bleed Color Smart into Shine."""
import unittest

from backend.app.kb.json_store import _product_name_matches, filter_json_rows_for_resolved_products


class TestJsonStoreProductNameMatching(unittest.TestCase):
    def test_color_smart_does_not_match_shine_row(self):
        row = {"product_name": "Style Color Smart Shine"}
        self.assertTrue(_product_name_matches("COLOR SMART SHINE", row))
        self.assertFalse(_product_name_matches("COLOR SMART", row))

    def test_color_smart_matches_plain_row(self):
        row = {"product_name": "Style Color Smart"}
        self.assertTrue(_product_name_matches("COLOR SMART", row))

    def test_filter_drops_shine_when_resolved_color_smart(self):
        rows = [
            {"product_name": "Style Color Smart", "row_json": {"product_name": "Style Color Smart"}},
            {"product_name": "Style Color Smart Shine", "row_json": {"product_name": "Style Color Smart Shine"}},
        ]

        class P:
            def __init__(self, name, bid):
                self.product_name = name
                self.baseproduct_id = bid

        filtered = filter_json_rows_for_resolved_products(
            rows, [P("COLOR SMART", "943200")], user_query="tell me about color smart"
        )
        names = [r["product_name"] for r in filtered]
        self.assertEqual(names, ["Style Color Smart"])


if __name__ == "__main__":
    unittest.main()
