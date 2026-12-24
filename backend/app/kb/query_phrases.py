"""Shared query phrase literals for MCQ, competitor, and Hindi Roman cues (Sonar S1192)."""

from __future__ import annotations

from typing import Tuple

PHRASE_COMPETITION_AGAINST = "competition against"
PHRASE_COMPETES_WITH = "competes with"
PHRASE_OPTIONS_COLON = "options:"

PHRASE_INME_SE = "inme se"
PHRASE_INMEIN_SE = "inmein se"
PHRASE_KAUN_SA = "kaun sa"
PHRASE_KONSA = "konsa"
PHRASE_KISI_DO = "kisi do"
PHRASE_CHUNE = "chune"

MCQ_HINDI_OPTION_PICK_PHRASES: Tuple[str, ...] = (
    PHRASE_INME_SE,
    PHRASE_INMEIN_SE,
    PHRASE_KAUN_SA,
    PHRASE_KONSA,
    PHRASE_KISI_DO,
    PHRASE_CHUNE,
)

COMPETITOR_STYLE_QUERY_PHRASES: Tuple[str, ...] = (
    "competes",
    PHRASE_COMPETITION_AGAINST,
    "competitor",
    "tulna",
    "compared to",
    PHRASE_KAUN_SA,
    PHRASE_KONSA,
    PHRASE_INME_SE,
    PHRASE_INMEIN_SE,
)

SKIP_PM_SIMILARITY_PHRASES: Tuple[str, ...] = (
    PHRASE_COMPETITION_AGAINST,
    PHRASE_COMPETES_WITH,
    "tulna",
    PHRASE_KAUN_SA,
    PHRASE_INME_SE,
    PHRASE_INMEIN_SE,
)

PHRASE_EASY_CLEAN = "easy clean"
PHRASE_DAMP_PROOF = "damp proof"
PHRASE_EVER_WASH = "ever wash"
PHRASE_COLOR_SMART = "color smart"
PHRASE_COLOUR_SMART = "colour smart"
PHRASE_COLOR_FRESH = "color fresh"
