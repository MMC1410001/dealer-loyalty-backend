import unittest

from backend.app.kb.product_catalog import ProductCatalog


class TestProductCatalogCodeAliasSpacing(unittest.TestCase):
    def test_compact_code_alias_matches_spaced_query(self):
        cat = ProductCatalog.__new__(ProductCatalog)
        cat._alias_map = {"bv70": ["1001"]}
        cat._by_id = {
            "1001": {
                "baseProductName": "BV70",
                "subBrandName": "Prime",
                "categoryName": "Waterproofing",
                "p_subcategoryname": "Waterproofing Common",
            }
        }
        out = cat.resolve_products("BV 70 ke bare mein bataiye")
        self.assertTrue(out)
        self.assertEqual(out[0].baseproduct_id, "1001")

