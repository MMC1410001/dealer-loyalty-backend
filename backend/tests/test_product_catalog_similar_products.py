import unittest

from backend.app.kb.product_catalog import ProductCatalog


class TestProductCatalogSimilarProducts(unittest.TestCase):
    def _catalog_stub(self) -> ProductCatalog:
        cat = ProductCatalog.__new__(ProductCatalog)
        cat._by_id = {
            "1001": {
                "baseproduct_id": "1001",
                "baseProductName": "Prime E50",
                "subBrandName": "Prime",
                "categoryName": "Exterior",
                "p_subcategoryname": "Ext Paints Lux",
                "productGrp": "Topcoat",
                "substrate": "Exterior walls",
            },
            "1002": {
                "baseproduct_id": "1002",
                "baseProductName": "Calista Neo Star",
                "subBrandName": "Calista",
                "categoryName": "Exterior",
                "p_subcategoryname": "Ext Paints Lux",
                "productGrp": "Topcoat",
                "substrate": "Exterior walls",
            },
            "1003": {
                "baseproduct_id": "1003",
                "baseProductName": "Style Eco Prime",
                "subBrandName": "Style",
                "categoryName": "Exterior",
                "p_subcategoryname": "Ext Paints Eco",
                "productGrp": "Topcoat",
                "substrate": "Exterior walls",
            },
            "1004": {
                "baseproduct_id": "1004",
                "baseProductName": "One Metal Enamel",
                "subBrandName": "One",
                "categoryName": "Enamels",
                "p_subcategoryname": "Metals Luxury",
                "productGrp": "Enamel",
                "substrate": "Metal surfaces",
            },
        }
        return cat

    def test_returns_scored_candidates_from_product_master_profile(self):
        cat = self._catalog_stub()
        rows = cat.get_similar_products_from_master(["1001"], max_results_per_anchor=5)
        self.assertEqual(len(rows), 1)
        cands = rows[0]["candidates"]
        ids = [c["baseproduct_id"] for c in cands]
        self.assertIn("1002", ids)
        self.assertIn("1003", ids)
        self.assertNotIn("1004", ids)

    def test_respects_other_subbrand_filter(self):
        cat = self._catalog_stub()
        rows = cat.get_similar_products_from_master(
            ["1001"],
            prefer_other_subbrand=True,
            max_results_per_anchor=5,
        )
        self.assertEqual(len(rows), 1)
        cands = rows[0]["candidates"]
        self.assertTrue(all(c.get("subbrand", "").lower() != "prime" for c in cands))

