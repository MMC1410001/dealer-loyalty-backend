import unittest

from backend.app.kb.product_catalog import ProductCatalog


class TestProductCatalogNameSuggestions(unittest.TestCase):
    def test_suggests_close_names(self):
        cat = ProductCatalog.__new__(ProductCatalog)
        cat._by_id = {
            "1": {"baseProductName": "Calista Ever Stay"},
            "2": {"baseProductName": "Calista Ever Shine"},
            "3": {"baseProductName": "Calista Ever Wash"},
        }
        cat._alias_map = {
            "calista ever stay": ["1"],
            "calista ever shine": ["2"],
            "calista ever wash": ["3"],
        }
        out = cat.suggest_similar_product_names("callista ever shien", max_results=3)
        joined = " | ".join(out).lower()
        self.assertIn("calista ever shine", joined)

