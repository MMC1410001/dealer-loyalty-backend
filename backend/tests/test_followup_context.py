"""Follow-up context: product asks after compare, internal Acme compare, pitch 'it'."""
from __future__ import annotations

from backend.app.memory import ConversationState
from backend.app.router import (
    _extract_compare_pair,
    _query_asks_about_specific_product,
    _query_for_intent_detection,
    detect_intents_rule,
    route,
)


def test_tell_em_about_counts_as_product_ask():
    assert _query_asks_about_specific_product("tell em about super smooth distemper")


def test_compare_pair_one_x_and_one_y():
    q = "Tell me about one explore roller and one explore 15 and what is the difference between them?"
    assert _extract_compare_pair(q) == ["explore roller", "explore 15"]


def test_product_ask_after_compare_does_not_inherit_competitor_intent():
    state = ConversationState()
    state.last_intent = "COMPETITOR_COMPARISON"
    q = "tell em about super smooth distemper"
    expanded = _query_for_intent_detection(q, state.last_intent)
    assert "competitors" not in expanded
    assert detect_intents_rule(expanded) == ["GENERAL"]


def test_internal_acme_compare_intent_order():
    q = "Tell me about one explore roller and one explore 15 and what is the difference between them?"
    state = ConversationState()
    state, res = route(q, state)
    assert res["json_results"].get("compare_two_internal_acme_only")
    assert res["intents"][0] == "INTERNAL_COMPARISON"


def test_pitch_it_uses_last_product_not_compare_pair():
    state = ConversationState()
    state, _ = route(
        "Tell me about one explore roller and one explore 15 and what is the difference between them?",
        state,
    )
    state, res = route("tell em about super smooth distemper", state)
    assert res["resolved_products"][0].baseproduct_id == "943011"
    state, res = route("help me pitch it to a dealer in 3 senteces", state)
    assert len(res["resolved_products"]) == 1
    assert res["resolved_products"][0].baseproduct_id == "943011"
    assert "PITCH" in res["intents"]
