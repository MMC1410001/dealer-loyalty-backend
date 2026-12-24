"""Regression tests for reverse 'which product …' eval questions."""
from __future__ import annotations

import re

import pytest

from backend.app.answer.composer import compose
from backend.app.kb.json_store import (
    get_json_store,
    is_reverse_product_lookup_query,
    normalize_reverse_query,
    try_reverse_taxonomy_answer,
)
from backend.app.memory import ConversationState
from backend.app.router import route

REVERSE_EVAL_CASES = [
    ("Which product offers superior dust pick-up resistance?", ["neo star"]),
    ("Which economy enamel offers superior brightness and whiteness?", ["super bright", "cover max"]),
    ("Which economy product provides 2 years warranty?", ["color fresh", "color smart", "super bright"]),
    (
        "Which product offers superior brightness, whiteness and 6 month warranty?",
        ["super bright"],
    ),
    ("Which waterproofing product bridges cracks up to 2mm?", ["wall n roof 10", "wall n roof"]),
    ("Which premium enamel offers long lasting shine with higher coverage?", ["sparkle", "cover max"]),
    ("Which product has 40% higher scrub cycles?", ["wallfix", "wall n roof"]),
    ("Which product resists up to 5 bars of positive hydrostatic pressure?", ["total 2k flex", "total 2k"]),
    ("Which product is a 2-in-1 putty and primer?", ["putty+primer", "putty + primer"]),
    ("Which Acme Paints product offers a 9-year warranty?", ["pure elegance"]),
    ("Name the waterproofing product providing decade-long warranty", ["wall n roof 10", "wall & roof 10"]),
    ("Which product offers the highest crack bridging capability?", ["total 2k flex", "total 2k"]),
    ("Which product provides the highest UV resistance in exterior range?", ["true look"]),
    ("Which product offers the best adhesion on chalky surfaces?", ["true flex"]),
    ("Which product provides the highest gloss retention in wood finishes?", ["italian pu", "italian pu clear gloss"]),
    ("Which waterproofing product has the fastest curing time?", ["wallfix", "wall fix 4"]),
    ("Which product offers the best resistance to algae and fungus?", ["true life"]),
    ("Which product has the highest resistance to chemical fumes?", ["pure legend"]),
    ("Which product has the highest solid content in wood finishes?", ["italian pu", "italian pu clear gloss"]),
    ("Which Acme Paints paint is best suited for luxury interior walls?", ["pure elegance"]),
    ("Which product from the ALLDRY range is best for wall dampness protection?", ["wallfix"]),
    ("Which Acme Paints product provides decorative finishes with a pearl effect?", ["dream effect", "dream glow"]),
    (
        "Which interior paint from Acme Paints is known for high washability and rich sheen?",
        ["pure legend"],
    ),
    (
        "Scuff Resistance aur Burnish Resistance wale dono gun kis ek akele product mein milte hain.",
        ["pure elegance"],
    ),
    (
        "Burnish Resistance property can be seen in which of these Interior Emulsion.",
        ["ever clear", "calista"],
    ),
]


@pytest.mark.parametrize("query,expected_substrings", REVERSE_EVAL_CASES)
def test_reverse_eval_product_questions(query: str, expected_substrings: list[str]) -> None:
    assert is_reverse_product_lookup_query(query)
    norm = normalize_reverse_query(query)
    assert "which" in norm.lower() or "product" in norm.lower()
    state = ConversationState()
    state, resolved = route(query, state)
    assert resolved.get("reverse_feature_lookup"), f"reverse lookup not set for: {query}"
    composed = compose(resolved, state)
    resp = (composed.get("response") or "").lower()
    assert not any(
        miss in resp for miss in ("isn't in our acme paints catalog", "not in our catalog")
    )
    assert any(exp in resp for exp in expected_substrings), (
        f"expected one of {expected_substrings} in response for {query!r}; got: {resp[:300]}"
    )


def test_hindi_roman_triggers_reverse_lookup() -> None:
    q = "Scuff Resistance aur Burnish Resistance wale dono gun kis ek akele product mein milte hain."
    assert is_reverse_product_lookup_query(q)
    norm = normalize_reverse_query(q).lower()
    assert "which" in norm
    assert "scuff" in norm and "burnish" in norm


def test_reverse_taxonomy_answers() -> None:
    cat = try_reverse_taxonomy_answer(
        "Which category primarily focuses on highly durable, high-sheen applications?"
    )
    assert cat and "enamel" in cat["answer"].lower()

    tex = try_reverse_taxonomy_answer("Which texture is inspired by the natural look of stone?")
    assert tex and "inspire" in tex["answer"].lower()

    roller = try_reverse_taxonomy_answer(
        "Which roller type is ideal for achieving deep texture impressions?"
    )
    assert roller and "nap" in roller["answer"].lower()


def test_reverse_lookup_store_ranking_samples() -> None:
    store = get_json_store()
    rows = store.search_products_by_feature_query(
        "Which product is a 2-in-1 putty and primer?", max_results=3
    )
    assert rows
    top = (rows[0].get("product_name") or "").lower()
    assert "putty" in top and "primer" in top

    rows9 = store.search_products_by_feature_query(
        "Which Acme Paints product offers a 9-year warranty?", max_results=3
    )
    names = " ".join((r.get("product_name") or "") for r in rows9).lower()
    assert "pure elegance" in names
