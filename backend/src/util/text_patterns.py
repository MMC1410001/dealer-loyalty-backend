"""Shared regex and text-normalization patterns (Sonar S1192)."""

from __future__ import annotations

RE_NON_ALNUM = r"[^a-z0-9]+"
RE_ALNUM_TOKEN = r"[a-z0-9]+"  # nosec B105
RE_BASE_SHADES_COUNT = r"\b(\d+)\s+base\s+shades?\b"
DIGIT_SUFFIX_STRIP_CHARS = " \t-–—"
