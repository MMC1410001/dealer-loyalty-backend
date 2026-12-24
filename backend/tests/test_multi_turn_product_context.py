"""Multi-turn product focus: A → B → 'its warranty', and implicit compare."""
from __future__ import annotations

from backend.app.memory import (
    ConversationState,
    pair_product_tokens,
    recent_product_tokens,
    tokens_from_product_history,
)
from backend.app.router import route
from backend.src.storage.models import ConversationMemory


def test_recent_product_tokens_most_recent_last():
    seq = ["111|Product A", "222|Product B"]
    assert recent_product_tokens(seq, 1) == ["222|Product B"]
    assert pair_product_tokens(seq) == ["111|Product A", "222|Product B"]


def test_from_session_memory_does_not_prepend_stale_current_product():
    mem = {
        "current_product": "Stale Product A",
        "last_products": ["222|Product B"],
        "product_history": ["Product A", "Product B"],
        "last_intent": "WARRANTY",
    }
    state = ConversationState.from_session_memory(mem)
    assert recent_product_tokens(state.last_products, 1) == ["222|Product B"]


def test_singular_warranty_follows_most_recent_product():
    """Turn 1: product A, turn 2: product B, turn 3: 'its warranty' → B not A."""
    state = ConversationState()
    state, res_a = route("What is the warranty for Calista Ever Clear?", state)
    id_a = res_a["resolved_products"][0].baseproduct_id

    state, res_b = route("What about Calista Neo Star?", state)
    id_b = res_b["resolved_products"][0].baseproduct_id
    assert id_a != id_b

    state, res_w = route("What is its warranty?", state)
    assert res_w["resolved_products"]
    assert res_w["resolved_products"][0].baseproduct_id == id_b


def test_implicit_which_is_better_uses_product_history():
    mem = ConversationMemory(session_id="t1")
    mem.update_product_context(product="Calista Ever Clear", intent="GENERAL")
    mem.update_product_context(product="Calista Neo Star", intent="GENERAL")
    assert len(mem.product_history) >= 2
    pair = tokens_from_product_history(mem.product_history, 2)
    assert len(pair) == 2
    assert "Ever Clear" in pair[0] or "Neo Star" in pair[1]
