import unittest

from backend.app.kb.product_catalog import ProductCatalog, _resolve_alldry_total_2k_segment


class TestAlldryTotal2KSegmentResolution(unittest.TestCase):
    def test_segment_helper(self):
        self.assertEqual(_resolve_alldry_total_2k_segment("2k"), "971001")
        self.assertEqual(_resolve_alldry_total_2k_segment("2k flex"), "971002")
        self.assertEqual(_resolve_alldry_total_2k_segment("total 2k flex"), "971002")
        self.assertIsNone(_resolve_alldry_total_2k_segment("total 2k flex powder"))


class TestAlldryTotal2KComparisonResolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ProductCatalog()

    def test_compare_2k_and_2k_flex(self):
        resolved = self.catalog.resolve_products("compare 2k and 2k flex")
        ids = sorted({r.baseproduct_id for r in resolved})
        self.assertEqual(ids, ["971001", "971002"])

    def test_compare_acme_paints_total_2k_and_flex(self):
        resolved = self.catalog.resolve_products(
            "compare acme paints total 2k and total 2k flex"
        )
        ids = sorted({r.baseproduct_id for r in resolved})
        self.assertEqual(ids, ["971001", "971002"])


if __name__ == "__main__":
    unittest.main()
