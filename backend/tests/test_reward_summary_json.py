"""reward_summary_comparison.json: nested acme_product schema and file-first load."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.kb.json_store import (
    JSONStore,
    _extract_rewards_from_doc,
    _normalize_reward_offering,
)


REWARD_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "improved" / "json_files" / "reward_summary_comparison.json"
)


@pytest.fixture
def reward_doc() -> dict:
    return json.loads(REWARD_JSON.read_text(encoding="utf-8"))


def test_reward_json_has_top_level_sections(reward_doc: dict) -> None:
    assert "sections" in reward_doc
    assert reward_doc["sections"]
    assert reward_doc["sections"][0].get("offerings")


def test_normalize_nested_offering() -> None:
    off = {
        "sub_brand": "Alldry",
        "acme_product": {
            "product_id": "936005",
            "product_name": "Salt Seal",
            "pack_size": 20,
            "pack_uom": "LTR",
            "base_benefit": 120,
            "token": 60,
            "total_reward": 180,
        },
        "competitors": {
            "berger": {"product_name": "Seal-O-Prime", "base_benefit": 50, "token": 150, "total_reward": 200},
        },
    }
    norm = _normalize_reward_offering(off)
    assert norm["product_code"] == "936005"
    assert norm["product_name_raw"] == "Salt Seal"
    assert norm["token"] == 60
    assert norm["contractor"] == 120
    assert norm["total"] == 180
    assert len(norm["competitors_list"]) == 1


def test_extract_by_product_id(reward_doc: dict) -> None:
    rows = _extract_rewards_from_doc(
        reward_doc, "reward_summary_comparison", baseproduct_id="936005", catalog_name=""
    )
    assert len(rows) == 1
    assert rows[0]["product_name"] == "Salt Seal"
    assert rows[0]["row_json"]["total_reward"] == 180


def test_extract_interior_economy_maps_to_style_sub_brand(reward_doc: dict) -> None:
    rows = _extract_rewards_from_doc(
        reward_doc,
        "reward_summary_comparison",
        category="interior economy",
        catalog_name="",
    )
    assert rows
    assert all((r["row_json"].get("subbrand") or "").lower() == "style" for r in rows)


def test_json_store_get_rewards_salt_seal() -> None:
    store = JSONStore()
    rows = store.get_rewards(baseproduct_id="936005")
    rs = [r for r in rows if r.get("dataset") == "reward_summary_comparison"]
    assert rs, "expected reward_summary row for Salt Seal"
    assert rs[0]["row_json"]["token"] == 60
    assert rs[0]["row_json"]["base_benefit"] == 120
    assert not [r for r in rows if r.get("dataset") == "heroes_reward"], "heroes rows should be dropped when summary exists"


def test_reward_bullets_not_none() -> None:
    from backend.app.answer.composer import _reward_rows_to_bullets

    store = JSONStore()
    rows = store.get_rewards(baseproduct_id="936005")
    bullets = _reward_rows_to_bullets(rows)
    assert len(bullets) == 1
    assert "None" not in bullets[0]
    assert "Base benefit 120" in bullets[0]
    assert "Token 60" in bullets[0]
    assert "Total 180" in bullets[0]


def test_reward_markdown_table_salt_seal() -> None:
    from backend.app.answer.composer import _reward_rows_to_markdown_table

    store = JSONStore()
    rows = store.get_rewards(baseproduct_id="936005")
    table = _reward_rows_to_markdown_table(rows)
    assert table
    assert "| Brand | Product | Pack |" in table
    assert "Salt Seal" in table
    assert "| Acme Paints |" in table
    assert "120" in table
    assert "60" in table
    assert "180" in table
    assert "Berger" in table
