"""Post-LLM response safety: neutral competitor tone."""

from backend.app.guardrails import strip_subjective_competitor_opinions


def test_strip_recommendation_block():
    raw = (
        "| Feature | A | B |\n"
        "| --- | --- | --- |\n"
        "| Warranty | 10 yr | 8 yr |\n\n"
        "**Recommendation:** Choose B for better service.\n"
        "Extra line."
    )
    out = strip_subjective_competitor_opinions(raw)
    assert "Recommendation" not in out
    assert "better service" not in out.lower()
    assert "Warranty" in out


def test_strip_subjective_competitor_sentence():
    raw = (
        "## BV70\n"
        "- Warranty: 12 years\n\n"
        "Rival Paints offers superior service and is the better option for dealers.\n"
    )
    out = strip_subjective_competitor_opinions(raw)
    assert "superior service" not in out.lower()
    assert "12 years" in out
