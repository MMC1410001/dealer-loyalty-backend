# backend/app/guardrails.py
"""Shared guardrails (gibberish detection, small-talk, etc.) used by agent and router."""

import re
from typing import Optional, Tuple

# Minimum ratio of word characters that should be vowels for "normal" text (rough heuristic for gibberish)
_GIBBERISH_VOWEL_RATIO_THRESHOLD = 0.25
# Minimum number of known English/product words in a short query to be considered meaningful
_GIBBERISH_MIN_KNOWN_WORDS = 1
# Single long token (no spaces) with length >= this and no known word match -> gibberish
_GIBBERISH_SINGLE_TOKEN_LEN = 12
# Known product/brand substrings that prevent gibberish when present
_KNOWN_PRODUCT_SUBSTRINGS = frozenset(
    "acme paints calista style prime alldry allwood one pure elegance neo star wall roof paint "
    "everclear everwash everstay ever wash ever clear ever stay neostar".split()
)
# Common English + product + intent words (so mixed Hindi-English queries like "competition kaun hai" pass)
_KNOWN_WORDS = frozenset(
    "a an the is are was were be been being have has had do does did will would could should may might must can what which who when where why how much many some any all for to of in on at by with about warranty price compare product paint interior exterior acme paints calista style prime one pure elegance neo star hello hi world market competition competitor compare "
    # Follow-ups / anaphora (often missing from the original small lexicon → false gibberish)
    "tell give show need want please also again more its their them those these that this "
    # PIS / application follow-ups (e.g. "tell me its dilution ratio" — "dilution" is 8+ chars)
    "dilution dilute diluted thinning thin mix mixing mixture ratio spread coverage application apply applied preparation prepare brush roller spray coat coats surface primer viscosity drying dry time step steps instruction instructions technical specification specifications data sheet pis tds msds rephrase repeat "
    # Comparison / list phrasing (missing these caused false gibberish on "X and Y and Z" with typos)
    "and or between vs versus difference differences same unlike like than among".split()
)
# Intent-like phrases: if query contains any of these, never treat as gibberish (Hindi/Hinglish support)
_GIBBERISH_INTENT_SIGNALS = frozenset(
    "warranty competition competitor compare comap contrast difference between versus vs and or market muqable muqabala dono kaun hai".split()
)
_GIBBERISH_PUNCT_CLASS = ";<>{}[]|`~"


def _gibberish_keyboard_cluster_mash(q: str, q_lower: str) -> bool:
    if len(q) < 20 or not any(ch in q for ch in _GIBBERISH_PUNCT_CLASS):
        return False
    if any(sig in q_lower for sig in _GIBBERISH_INTENT_SIGNALS) or any(
        prod in q_lower for prod in _KNOWN_PRODUCT_SUBSTRINGS
    ):
        return False
    letters = [c for c in q if c.isalpha()]
    if len(letters) < 12:
        return False
    vowels = sum(1 for c in letters if c in "aeiou")
    if vowels / len(letters) < 0.32:
        return True
    words_kw = [w.rstrip(".,?!;:") for w in q_lower.split() if w]
    known_ct = sum(1 for w in words_kw if w in _KNOWN_WORDS)
    return known_ct == 0 and len(words_kw) <= 2


def _gibberish_long_single_token(q: str, q_lower: str, words: list[str]) -> bool:
    if len(words) > 1 or len(q) < _GIBBERISH_SINGLE_TOKEN_LEN:
        return False
    letters_only = "".join(c for c in q_lower if c.isalpha())
    if not letters_only or letters_only in _KNOWN_WORDS:
        return False
    if any(prod in q_lower for prod in _KNOWN_PRODUCT_SUBSTRINGS):
        return False
    if len(letters_only) >= 6:
        vowels = sum(1 for c in letters_only if c in "aeiou")
        if vowels / len(letters_only) < _GIBBERISH_VOWEL_RATIO_THRESHOLD:
            return True
    return bool(
        letters_only == q_lower.replace(" ", "") and not any(c.isdigit() for c in q)
    )


def _gibberish_tight_spacing(q: str) -> bool:
    if len(q) < 8 or " " in q:
        return False
    letters = [c for c in q if c.isalpha()]
    if len(letters) < 6:
        return False
    vowels = sum(1 for c in letters if c in "aeiou")
    return vowels / len(letters) < _GIBBERISH_VOWEL_RATIO_THRESHOLD


def _gibberish_sparse_known_words(q: str, q_lower: str, words: list[str]) -> bool:
    if len(words) > 6 or len(words) < 2:
        return False
    known = sum(1 for w in words if w in _KNOWN_WORDS)
    if known >= _GIBBERISH_MIN_KNOWN_WORDS:
        return False
    if any(c.isdigit() for c in q) or (q != q_lower and q != q.upper()):
        return False
    return len(q) > 10 and any(len(w) >= 8 for w in words)


def looks_like_gibberish(query: str) -> bool:
    """True if the query looks like random characters rather than a real question."""
    if not query or not isinstance(query, str):
        return True
    q = query.strip()
    if len(q) < 3:
        return False
    q_lower = q.lower()
    if _gibberish_keyboard_cluster_mash(q, q_lower):
        return True
    if any(sig in q_lower for sig in _GIBBERISH_INTENT_SIGNALS):
        return False
    words = [w.rstrip(".,?!;") for w in q_lower.split() if w]
    if _gibberish_long_single_token(q, q_lower, words):
        return True
    if _gibberish_tight_spacing(q):
        return True
    if _gibberish_sparse_known_words(q, q_lower, words):
        return True
    return False


# ----- Rule-based small-talk (no LLM; ~0ms) -----
SMALLTALK_MAX_WORDS = 6
SMALLTALK_MAX_CHARS = 60

_SMALLTALK_ACK = frozenset({
    "ok", "okay", "okey", "k", "kk", "sure", "cool", "yep", "yeah", "yup",
    "got it", "alright", "right", "fine", "noted",
})
_SMALLTALK_THANKS = frozenset({
    "thanks", "thank you", "thankyou", "thx", "ty", "tysm",
})
_SMALLTALK_GOODBYE = frozenset({
    "bye", "goodbye", "good bye", "see you", "see ya", "cya", "later",
    "good night", "goodnight",
})
_SMALLTALK_GREETING_EXACT = frozenset({
    "hello", "hi", "hey", "greetings", "howdy", "hiya",
    "hello there", "hi there", "hey there",
    "good morning", "good afternoon", "good evening", "good day",
})
_GREETING_ELONGATED_RE = re.compile(
    r"^(h+i+|he+y+|hello+|howdy|greetings)(?:\s+there|\s+team)?[!.?]*$",
    re.IGNORECASE,
)


def _should_run_smalltalk_check(query_lower: str) -> bool:
    if len(query_lower) > SMALLTALK_MAX_CHARS:
        return False
    return len(query_lower.split()) <= SMALLTALK_MAX_WORDS


def detect_smalltalk_intent(query: str) -> Tuple[Optional[str], str]:
    """Detect greeting/thanks/goodbye/ack/gibberish using rules only (no LLM).

    Returns:
        (label, source) where label is greeting|thanks|goodbye|ack|gibberish or None.
    """
    if not query or not query.strip():
        return None, ""
    q_lower = query.lower().strip()
    if not _should_run_smalltalk_check(q_lower):
        return None, ""

    q_clean = q_lower.rstrip("!?.,")
    words = q_clean.split()

    if q_clean in _SMALLTALK_ACK:
        return "ack", "rule"
    if q_clean in _SMALLTALK_THANKS or q_clean.startswith("thank"):
        return "thanks", "rule"
    if q_clean in _SMALLTALK_GOODBYE:
        return "goodbye", "rule"
    if q_clean in _SMALLTALK_GREETING_EXACT:
        return "greeting", "rule"
    if _GREETING_ELONGATED_RE.match(q_clean):
        return "greeting", "rule"

    if len(words) == 2 and words[0] in ("good", "hello", "hi", "hey") and words[1] in (
        "morning", "afternoon", "evening", "day", "there", "team", "all",
    ):
        return "greeting", "rule"
    if len(words) == 2 and words[0] == "thank" and words[1] == "you":
        return "thanks", "rule"

    # Short nonsense not caught by the stricter early classify heuristic
    if len(q_clean) <= 35 and looks_like_gibberish(query):
        return "gibberish", "rule"

    return None, ""


# Editorial competitor / brand verdicts the assistant must not output (post-LLM safety net).
_SUBJECTIVE_COMPETITOR_LINE = re.compile(
    r"(?i)(?:"
    r"\*\*Recommendation:\*\*|^Recommendation:\s|"
    r"\b(?:better|superior)\s+(?:than|service|support|quality|option)\b|"
    r"\b(?:asian\s*paints?|berger|nerolac|dulux|nippon|jsw)\b[^\n]{0,120}\b(?:better|superior|recommended)\b|"
    r"\bcompetitor(?:s)?\b[^\n]{0,80}\b(?:better|superior|recommended)\b|"
    r"\byou\s+should\s+(?:choose|prefer|buy)\b|"
    r"\b(?:we\s+)?recommend\s+(?:choosing|you\s+to)\b|"
    r"\b(?:worse|inferior)\s+than\b"
    r")"
)


def _is_recommendation_header(stripped: str) -> bool:
    return bool(
        re.match(r"(?i)\*\*Recommendation:\*\*\s*", stripped)
        or re.match(r"(?i)^Recommendation:\s", stripped)
    )


def _should_drop_subjective_line(line: str, *, skip_rec: bool) -> tuple[bool, bool]:
    """Return (skip_recommendation_block, drop_line)."""
    stripped = line.strip()
    if _is_recommendation_header(stripped):
        return True, True
    if skip_rec:
        if not stripped:
            return False, True
        return True, True
    if _SUBJECTIVE_COMPETITOR_LINE.search(line):
        return skip_rec, True
    return skip_rec, False


def strip_subjective_competitor_opinions(text: str) -> str:
    """Remove editorial competitor verdicts and Recommendation blocks from assistant text."""
    if not text or not str(text).strip():
        return text or ""
    lines = str(text).splitlines()
    out: list[str] = []
    skip_rec = False
    for line in lines:
        skip_rec, drop = _should_drop_subjective_line(line, skip_rec=skip_rec)
        if drop:
            continue
        out.append(line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out))
    return cleaned.strip() if cleaned else (text or "")
