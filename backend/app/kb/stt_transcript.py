"""Post-process STT transcripts so sub-brands, products, and categories match catalog spelling."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Dict, List, Tuple

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

# Longest-first phrase fixes (regex pattern, replacement). Case-insensitive matching.
_STT_PHRASE_FIXES: Tuple[Tuple[str, str], ...] = (
    (r"\bacme\s+acme\s+prime\b", "Acme Paints Prime"),
    (r"\bacme\s+acme\b", "Acme Paints"),
    (r"\bkallista\b", "Calista"),
    (r"\bcallista\b", "Calista"),
    (r"\bkalista\b", "Calista"),
    (r"\bcollista\b", "Calista"),
    (r"\bcastella\b", "Calista"),
    (r"\bcalsta\b", "Calista"),
    (r"\bcalstia\b", "Calista"),
    (r"\ball\s+dry\b", "Alldry"),
    (r"\ball\s+try\b", "Alldry"),
    (r"\bold\s+dry\b", "Alldry"),
    (r"\bal\s+dry\b", "Alldry"),
    (r"\baldry\b", "Alldry"),
    (r"\ball\s+wood\b", "Allwood"),
    (r"\bneo\s+star\s+shine\b", "Neo Star Shine"),
    (r"\bneo\s+star\b", "Neo Star"),
    (r"\bneostar\b", "Neo Star"),
    (r"\bever\s+clear\b", "Ever Clear"),
    (r"\beverclear\b", "Ever Clear"),
    (r"\bever\s+wash\b", "Ever Wash"),
    (r"\beverwash\b", "Ever Wash"),
    (r"\bcolor\s+smart\b", "Color Smart"),
    (r"\bcolour\s+smart\b", "Color Smart"),
    (r"\bwall\s+n\s+roof\b", "Wall N Roof"),
    (r"\bwall\s+and\s+roof\b", "Wall N Roof"),
    (r"\bwall\s+an\s+roof\b", "Wall N Roof"),
    (r"\bwater\s+proofing\b", "Waterproofing"),
    (r"\bwaterproofng\b", "Waterproofing"),
    (r"\binterior\s+emulsion\b", "Interior Emulsion"),
    (r"\bexterior\s+emulsion\b", "Exterior Emulsion"),
)


@lru_cache(maxsize=1)
def _canonical_subbrand_display() -> Dict[str, str]:
    """Map casefolded sub-brand token -> catalog display spelling (e.g. calista -> Calista)."""
    out: Dict[str, str] = {}
    try:
        from backend.app.kb.product_catalog import get_product_catalog

        for entry in get_product_catalog()._by_id.values():
            sub = (entry.get("subBrandName") or "").strip()
            if not sub:
                continue
            parts = sub.split()
            if len(parts) == 1:
                out[sub.casefold()] = sub[:1].upper() + sub[1:].lower() if len(sub) > 1 else sub.upper()
            else:
                out[sub.casefold()] = sub
    except Exception as e:
        logger.debug("STT transcript: catalog sub-brands unavailable: %s", e)
    # Ensure core lines exist even if catalog path missing in tests
    for name in ("Calista", "Alldry", "Allwood", "Style", "Prime", "One"):
        out.setdefault(name.casefold(), name)
    return out


@lru_cache(maxsize=1)
def _canonical_category_display() -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        from backend.app.kb.product_catalog import get_product_catalog

        for entry in get_product_catalog()._by_id.values():
            cat = (entry.get("categoryName") or "").strip()
            if not cat or len(cat) < 3:
                continue
            key = cat.casefold()
            if key in out:
                continue
            if " " in cat:
                out[key] = cat
            else:
                out[key] = cat[:1].upper() + cat[1:].lower()
    except Exception:
        pass
    for name in ("Interior", "Exterior", "Waterproofing", "Enamels", "Textures"):
        out.setdefault(name.casefold(), name)
    return out


def _apply_phrase_fixes(text: str) -> str:
    t = text
    for pattern, repl in _STT_PHRASE_FIXES:
        t = re.sub(pattern, repl, t, flags=re.IGNORECASE)
    return t


def _apply_canonical_vocabulary(text: str, vocab: Dict[str, str]) -> str:
    """Replace known vocabulary tokens with catalog spelling (whole-word / phrase)."""
    if not vocab:
        return text
    t = text
    # Longer phrases first to avoid partial overlaps
    for key in sorted(vocab.keys(), key=len, reverse=True):
        display = vocab[key]
        if " " in key:
            pat = re.escape(key).replace(r"\ ", r"\s+")
            t = re.sub(rf"(?i){pat}", display, t)
        else:
            t = re.sub(rf"(?i)\b{re.escape(key)}\b", display, t)
    return t


def _apply_fuzzy_compound_fixes(text: str) -> str:
    """Multi-word catalog fuzzy fixes without lowercasing the full sentence."""
    try:
        from backend.app.kb.product_catalog import FUZZY_CORRECTIONS
    except Exception:
        return text
    t = text
    multi = [(w, r) for w, r in FUZZY_CORRECTIONS.items() if " " in w]
    multi.sort(key=lambda x: -len(x[0]))
    for wrong, right in multi:
        pat = re.escape(wrong).replace(r"\ ", r"\s+")
        # Title-case right side when it is a short brand-like token
        repl = right
        if right in ("alldry", "calista", "allwood") or right.split()[0] in ("alldry", "calista"):
            repl = right.replace("alldry", "Alldry").replace("calista", "Calista").replace("allwood", "Allwood")
        t = re.sub(rf"(?i){pat}", repl, t)
    return t


def normalize_voice_transcript(text: str) -> str:
    """Fix common STT mis-hearings for Acme Paints sub-brands, products, and categories."""
    if not getattr(settings, "STT_TRANSCRIPT_NORMALIZE", True):
        return (text or "").strip()
    t = (text or "").strip()
    if not t:
        return t
    before = t
    t = _apply_phrase_fixes(t)
    t = _apply_canonical_vocabulary(t, _canonical_subbrand_display())
    t = _apply_canonical_vocabulary(t, _canonical_category_display())
    t = _apply_fuzzy_compound_fixes(t)
    try:
        from backend.app.kb.product_catalog import _apply_hinglish_product_phrase_fixes

        t = _apply_hinglish_product_phrase_fixes(t)
    except Exception:
        pass
    if t != before and getattr(settings, "VOICE_LOG_TRANSCRIPT_PREVIEW", False):
        logger.info("STT transcript normalized: %r -> %r", before[:120], t[:120])
    return t.strip()
