"""Guardrails for ``re`` on large or attacker-controlled strings (ReDoS / resource limits).

Sonar and similar analyzers flag unbounded backtracking. We cannot use possessive quantifiers
in the stdlib ``re`` module; clipping inputs and bounding ``+``/``*`` spans keeps work linear
in practice for chat/PDF-sized payloads.
"""

from __future__ import annotations

from typing import Optional, Tuple

# Markdown answers and PDF extracts should stay well below this; cap avoids pathological multi‑MB strings.
DEFAULT_MAX_REGEX_CHARS = 500_000


def clip_text_for_regex(text: str, max_chars: int = DEFAULT_MAX_REGEX_CHARS) -> str:
    """Return ``text`` unchanged if short; otherwise truncate to ``max_chars`` (UTF-8 safe slice)."""
    if not text or len(text) <= max_chars:
        return text
    return text[:max_chars]


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    return i


def _read_1_2_digit_int(text: str, i: int) -> Optional[Tuple[int, int]]:
    j = i
    n = len(text)
    while j < n and text[j].isdigit():
        j += 1
    if j == i or j - i > 2:
        return None
    return int(text[i:j]), j


def _skip_celsius_unit_suffix(text: str, i: int) -> Optional[int]:
    n = len(text)
    i = _skip_ws(text, i)
    if i >= n:
        return None
    if text[i] == "°":
        i += 1
        i = _skip_ws(text, i)
        if i < n and text[i] == "c":
            return i + 1
        return None
    if text[i] == "c":
        return i + 1
    return None


def parse_ambient_application_temp_c(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_REGEX_CHARS,
) -> Optional[Tuple[int, int]]:
    """Parse 'below N°C or exceeds M°C' from PIS/warranty snippet text (ReDoS-safe)."""
    t = clip_text_for_regex(text or "", max_chars=max_chars).lower()
    pos = t.find("below")
    if pos < 0:
        return None
    i = _skip_ws(t, pos + 5)
    lo_hit = _read_1_2_digit_int(t, i)
    if not lo_hit:
        return None
    lo, i = lo_hit
    after_lo = _skip_celsius_unit_suffix(t, i)
    if after_lo is None:
        return None
    i = _skip_ws(t, after_lo)
    if t.startswith("or exceeds ", i):
        i += len("or exceeds ")
    elif t.startswith("or exceed ", i):
        i += len("or exceed ")
    else:
        return None
    hi_hit = _read_1_2_digit_int(t, i)
    if not hi_hit:
        return None
    hi, i = hi_hit
    if _skip_celsius_unit_suffix(t, i) is None:
        return None
    return lo, hi
