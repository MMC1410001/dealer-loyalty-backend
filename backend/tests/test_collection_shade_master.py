"""Collection Shade Master — shade/base list detection and summaries."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from backend.app.kb.collection_shade_master import (
    build_shade_summary,
    extract_shade_name_from_query,
    is_colorant_formulation_query,
    normalize_shade_row,
    product_names_match_for_shades,
    user_asks_for_shade_list,
)
from backend.app.kb.json_store import JSONStore

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "collection_shade_master_sample.json"


class TestCollectionShadeMasterHelpers(unittest.TestCase):
    def test_colorant_query_detected(self):
        self.assertTrue(is_colorant_formulation_query("What colorants are used for Calista Ever Wash?"))
        self.assertFalse(is_colorant_formulation_query("How many shades does Calista Ever Wash have?"))
        self.assertFalse(
            is_colorant_formulation_query("how to create AFTER THE RAIN shade for ever wash")
        )
        self.assertFalse(
            is_colorant_formulation_query("what base will i need to create wind tick color for it")
        )

    def test_shade_name_extracted(self):
        self.assertEqual(
            extract_shade_name_from_query("how to create AFTER THE RAIN shade for ever wash"),
            "AFTER THE RAIN",
        )
        self.assertEqual(
            extract_shade_name_from_query("what base will i need to create wind tick color for it"),
            "wind tick",
        )
        self.assertEqual(
            extract_shade_name_from_query("how will i get khoya khoya chand shade for it"),
            "khoya khoya chand",
        )
        self.assertIsNone(extract_shade_name_from_query("what shades are available for this product"))

    def test_shade_spelling_variants_match(self):
        from backend.app.kb.collection_shade_master import shade_names_match_query

        self.assertTrue(shade_names_match_query("khoya khoya chand", "Khoya khoya chaand"))
        self.assertTrue(shade_names_match_query("KHOYA KHOYA CHAND", "Khoya khoya chaand"))

    def test_product_name_matching(self):
        self.assertTrue(product_names_match_for_shades("Calista Ever Wash", "Calista Ever Wash"))
        self.assertTrue(product_names_match_for_shades("Ever Wash", "Calista Ever Wash"))
        self.assertFalse(product_names_match_for_shades("Ever Wash", "Calista Ever Wash Shine"))
        self.assertTrue(product_names_match_for_shades("Neo Star", "Calista Neo Star"))
        self.assertFalse(product_names_match_for_shades("Neo Star", "Calista Neo Star Shine"))

    def test_shade_list_request_detected(self):
        self.assertTrue(user_asks_for_shade_list("List all shades for Calista Ever Wash"))
        self.assertFalse(user_asks_for_shade_list("How many shades does Calista Ever Wash offer?"))
        self.assertFalse(user_asks_for_shade_list("what bases are available for Calista Ever Wash"))
        self.assertFalse(user_asks_for_shade_list("what shades are available for Calista Ever Wash"))

    def test_summary_groups_direct_and_color_craft(self):
        rows = [normalize_shade_row(r) for r in json.loads(_FIXTURE.read_text(encoding="utf-8"))["rows"]]
        summary = build_shade_summary(rows)
        self.assertTrue(summary.get("found"))
        self.assertEqual(summary.get("direct_shade_count"), 1)
        self.assertEqual(summary.get("color_craft_shade_count"), 2)


class TestCollectionShadeMasterJsonStore(unittest.TestCase):
    def test_json_store_loads_product_shard(self):
        doc = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        rows = doc["rows"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "collection_shade_master"
            products = root / "products"
            products.mkdir(parents=True)
            code = rows[0]["product_code"]
            shard = {
                "product_code": code,
                "product_name": rows[0]["product_name"],
                "row_count": len(rows),
                "rows": rows,
            }
            (products / f"{code}.json").write_text(json.dumps(shard), encoding="utf-8")
            manifest = {
                "doc_id": "collection_shade_master",
                "doc_meta": {"layout": "products", "row_count": len(rows), "product_count": 1},
                "products": [
                    {
                        "product_code": code,
                        "product_name": rows[0]["product_name"],
                        "row_count": len(rows),
                        "shard": f"products/{code}.json",
                    }
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            prev = os.environ.get("COLLECTION_SHADE_MASTER_DIR")
            os.environ["COLLECTION_SHADE_MASTER_DIR"] = str(root)
            try:
                store = JSONStore()
                loaded = store.get_collection_shade_master_rows(baseproduct_id=code)
                self.assertEqual(len(loaded), 3)
                stats = store.collection_shade_master_stats()
                self.assertEqual(stats["product_count"], 1)
                self.assertEqual(stats["row_count"], 3)
            finally:
                if prev is None:
                    os.environ.pop("COLLECTION_SHADE_MASTER_DIR", None)
                else:
                    os.environ["COLLECTION_SHADE_MASTER_DIR"] = prev

    def test_search_shade_by_name(self):
        doc = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        rows = doc["rows"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "collection_shade_master"
            products = root / "products"
            products.mkdir(parents=True)
            code = rows[0]["product_code"]
            shard = {
                "product_code": code,
                "product_name": rows[0]["product_name"],
                "row_count": len(rows),
                "rows": rows,
            }
            (products / f"{code}.json").write_text(json.dumps(shard), encoding="utf-8")
            manifest = {
                "doc_id": "collection_shade_master",
                "doc_meta": {"layout": "products", "row_count": len(rows), "product_count": 1},
                "products": [
                    {
                        "product_code": code,
                        "product_name": rows[0]["product_name"],
                        "row_count": len(rows),
                        "shard": f"products/{code}.json",
                    }
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            prev = os.environ.get("COLLECTION_SHADE_MASTER_DIR")
            os.environ["COLLECTION_SHADE_MASTER_DIR"] = str(root)
            try:
                store = JSONStore()
                matches = store.search_collection_shade_master_rows(
                    "Ivory",
                    baseproduct_ids=[code],
                )
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["shade_name"], "Ivory")
            finally:
                if prev is None:
                    os.environ.pop("COLLECTION_SHADE_MASTER_DIR", None)
                else:
                    os.environ["COLLECTION_SHADE_MASTER_DIR"] = prev


if __name__ == "__main__":
    unittest.main()
