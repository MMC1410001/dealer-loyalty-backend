import unittest

from backend.app.kb.product_catalog import get_product_catalog


class TestPrimeECodesResolution(unittest.TestCase):
    def test_resolves_multiple_e_codes(self):
        cat = get_product_catalog()
        res = cat.resolve_products("competitors of e10 e30 and e15")
        # Should return >=2 resolved products when those aliases exist in alias_map.
        self.assertGreaterEqual(len(res), 2)
        # Ensure we did not incorrectly fall back to a subbrand-only product like Color Fresh.
        names = " ".join((r.product_name or "").lower() for r in res)
        self.assertNotIn("color fresh", names)

