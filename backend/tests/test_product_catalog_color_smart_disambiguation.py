"""Color Smart vs Color Smart Shine vs Alpha Color Smart must not cross-resolve."""
import unittest

from backend.app.kb.product_catalog import ProductCatalog, _alias_matches_text, _norm


class TestColorSmartDisambiguation(unittest.TestCase):
    def test_style_color_smart_does_not_match_shine_alias(self):
        self.assertFalse(_alias_matches_text(_norm("style color smart shine"), _norm("style color smart")))
        self.assertTrue(_alias_matches_text(_norm("style color smart"), _norm("style color smart")))

    def test_resolve_style_color_smart_is_color_smart_not_shine(self):
        cat = ProductCatalog()
        out = cat.resolve_products("Tell me about style color smart")
        names = {r.product_name.upper() for r in out}
        self.assertIn("COLOR SMART", names)
        self.assertNotIn("COLOR SMART SHINE", names)
        self.assertFalse(any("ALPHA" in n for n in names))

    def test_resolve_style_color_smart_shine_is_shine(self):
        cat = ProductCatalog()
        out = cat.resolve_products("Tell me about style color smart shine")
        names = {r.product_name.upper() for r in out}
        self.assertTrue(any("SHINE" in n for n in names))

    def test_resolve_style_alpha_color_smart_is_alpha(self):
        cat = ProductCatalog()
        out = cat.resolve_products("Tell me about style alpha color smart")
        names = {r.product_name.upper() for r in out}
        self.assertTrue(any("ALPHA" in n for n in names))
        self.assertFalse(any(n == "COLOR SMART" for n in names))


if __name__ == "__main__":
    unittest.main()
