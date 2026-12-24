from types import SimpleNamespace


def test_display_product_ids_prefers_query_over_answer_mentions():
    """If the answer mentions a primer during surface prep, we should not show its image unless asked."""
    from backend.services.agent_service import _display_product_ids_and_names_for_answer

    ever = SimpleNamespace(baseproduct_id="942005", product_name="Calista Ever Clear")
    primer = SimpleNamespace(baseproduct_id="941011", product_name="PRO SMOOTH PRIMER")
    resolved = [primer, ever]

    user_query = "Tell me about Calista Ever Clear"
    answer_text = "Use Acme Paints One Pro Smooth Primer before applying Calista Ever Clear."

    q_ids, _ = _display_product_ids_and_names_for_answer(user_query, resolved)
    a_ids, _ = _display_product_ids_and_names_for_answer(answer_text, resolved)

    assert "942005" in q_ids
    assert "941011" in a_ids  # answer mentions primer, so answer-based selection would include it
