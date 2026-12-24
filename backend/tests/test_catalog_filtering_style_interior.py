import unittest


class TestCatalogFilteringStyleInterior(unittest.TestCase):
    def test_product_catalog_returns_all_style_interior_products(self):
        from backend.app.kb.product_catalog import get_product_catalog

        cat = get_product_catalog()
        crit = cat.get_products_for_query_criteria("style interior paints")
        self.assertIn(crit.get("criteria_type"), ("category", "subcategory", "subbrand"))
        prods = crit.get("products") or []
        names = [getattr(p, "product_name", "") for p in prods if getattr(p, "product_name", "")]
        # Expect at least the known Style interior base products from product master.
        expected = {"COLOR FRESH", "COLOR SMART", "SUPER BRIGHT", "SUPER SMOOTH"}
        self.assertTrue(any(n.upper() in expected for n in names))
        # Ensure we don't return only 1-2 items for this broad filter.
        self.assertGreaterEqual(len({n.upper() for n in names}), 6)


class TestRouterTreatsImplicitFilterAsHierarchy(unittest.TestCase):
    def test_router_sets_hierarchy_data_for_style_interior_paints(self):
        from backend.app.router import route
        from backend.app.memory import ConversationState

        state = ConversationState()
        _state, resolved = route("style interior paints", state)
        h = resolved.get("hierarchy_data") or {}
        self.assertTrue(bool(h))
        self.assertIn("criteria_products", h)
        prods = h.get("criteria_products") or []
        self.assertGreaterEqual(len(prods), 6)

