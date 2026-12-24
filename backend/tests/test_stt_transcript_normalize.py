"""Voice transcript post-processing for catalog sub-brands."""

from backend.app.kb.stt_transcript import normalize_voice_transcript


def test_calista_mishearings() -> None:
    assert "Calista" in normalize_voice_transcript("tell me about callista ever wash")
    assert "Calista" in normalize_voice_transcript("kallista warranty")
    assert "Calista" in normalize_voice_transcript("products under kalista")


def test_alldry_mishearings() -> None:
    assert "Alldry" in normalize_voice_transcript("rewards for all dry wall fix")
    assert "Alldry" in normalize_voice_transcript("compare alldry and style")
    assert "Alldry" in normalize_voice_transcript("all try waterproofing")


def test_acme_paints_preserved() -> None:
    out = normalize_voice_transcript("acme paints prime bv70 warranty")
    assert "Acme Paints" in out
    assert "Prime" in out or "prime" in out.lower()


def test_empty_unchanged() -> None:
    assert normalize_voice_transcript("") == ""
    assert normalize_voice_transcript("   ") == ""
