"""Repair common PDF-to-text extraction artifacts (missing spaces) for LLM readability."""

from __future__ import annotations

import re

from backend.src.util.regex_safe import clip_text_for_regex

# Replacement strings used repeatedly (Sonar: avoid duplicated literals)
_RPL_G1_G2 = r"\1 \2"
_RPL_G1_G2_SPACE = r"\1 \2 "
_RPL_G1_G2_G3 = r"\1 \2 \3"

# "600-650mlofwater" -> "600-650 ml ofwater" (no \\b after unit; "mlof" is all word-chars).
# Bounded digit runs + word chunks avoid pathological backtracking on huge PDF dumps.
_UNIT_GLUE = re.compile(
    r"(?i)(\d{1,12}(?:\.\d{1,6})?(?:-\d{1,12}(?:\.\d{1,6})?)?)(ml|ltr|kg)(?=[A-Za-z])"
)

# Exclude bare "to" — it splits inside "topcoat", "onto", etc.
_FUNCTION_SANDWICH = re.compile(
    r"(?i)([a-z]{3,64})(of|with|and|for|per)([a-z]{3,64})"
)

# "paintwith600" / "primerwith1"
_WITH_AND_TO_DIGIT = re.compile(r"(?i)([a-z]{3,64})(with|and|to)(\d)")


def normalize_pdf_extract_spacing(text: str) -> str:
    """
    Insert spaces typical of broken PDF line extraction so models can read
    dilution lines like: Dilute1litreof ... 600-650mlofwater ...
    """
    if not text or len(text) < 5:
        return text
    t = clip_text_for_regex(text.replace("\r\n", "\n").replace("\r", "\n"))

    t = _UNIT_GLUE.sub(_RPL_G1_G2_SPACE, t)
    t = _WITH_AND_TO_DIGIT.sub(_RPL_G1_G2_G3, t)
    t = re.sub(r"([a-z])([A-Z])", _RPL_G1_G2, t)
    t = re.sub(r"([A-Z])([A-Z][a-z])", _RPL_G1_G2, t)

    t = re.sub(r"([A-Za-z])(\d)", _RPL_G1_G2, t)
    t = re.sub(r"(?<![\w/-])(\d{1,24})([A-Za-z]{4,64})", _RPL_G1_G2, t)

    for _ in range(12):
        nt = _FUNCTION_SANDWICH.sub(
            lambda m: f"{m.group(1)} {m.group(2).lower()} {m.group(3)}",
            t,
        )
        if nt == t:
            break
        t = nt

    # Short glue fixes the sandwich misses (e.g. "litreof", "ofwater", "andapply")
    t = re.sub(r"(?i)(litre)(of)(?=\s|[A-Za-z])", _RPL_G1_G2_SPACE, t)
    t = re.sub(r"(?i)\b(of)(water|clean|each|coat)\b", _RPL_G1_G2, t)
    t = re.sub(r"(?i)\b(and)(apply|ensure|dry)\b", _RPL_G1_G2, t)
    t = re.sub(r"(?i)\b(coats)(of)\b", _RPL_G1_G2, t)
    t = re.sub(r"(?i)\b(to)(ensure|give|be)\b", _RPL_G1_G2, t)
    # "topcoattoensuregoodhiding" -> stepwise: ... to ensure ... (do not require word end after ensure)
    for _ in range(4):
        nt = re.sub(r"(?i)([a-z]{4,64})(to)(ensure)", r"\1 \2 \3 ", t)
        if nt == t:
            break
        t = nt
    t = re.sub(r"(?i)\b(agapof)\s{0,24}(\d{1,12})", r"A gap of \2", t)

    t = re.sub(r"([a-z]{3,64})(\d{1,12}(?:-\d{1,12})?)", _RPL_G1_G2, t)
    t = re.sub(
        r"(?i)(\d{1,12}(?:-\d{1,12})?)(hours?|hrs?|mins?|minutes?)(?=[A-Za-z]|\b)",
        _RPL_G1_G2_SPACE,
        t,
    )
    t = re.sub(r"(?i)(good)(hiding|coverage)\b", _RPL_G1_G2, t)
    t = re.sub(r"(?i)(to)(be)(given)", _RPL_G1_G2_G3, t)
    t = re.sub(r"(?i)(given)(after)", _RPL_G1_G2, t)
    t = re.sub(r"(?i)(after)(each)(coat)", _RPL_G1_G2_G3, t)

    t = re.sub(r" {2,128}", " ", t)
    return t.strip()
