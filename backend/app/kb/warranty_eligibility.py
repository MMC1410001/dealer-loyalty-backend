"""Parse warranty registration minimum purchase/eligibility from varied note text."""

from __future__ import annotations

from typing import Any, Dict, Optional

from backend.src.util.regex_safe import clip_text_for_regex

_WARRANTY_NOTE_MAX_CHARS = 50_000
_WARRANTY_QUERY_MAX_CHARS = 8192

# Longest-first phrase hints; quantity+unit is parsed linearly after each match (no unit regex alts).
_MOQ_PREFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "applicable only in case where the minimum volume of product purchased is",
            "in case where the minimum volume of product purchased is",
            "minimum volume of product purchased is",
            "total volume of product purchased is",
            "volume of product purchased is",
            "total volume purchased is at least",
            "applicable only for minimum volume purchased is",
            "applicable only where minimum volume purchased is",
            "applicable for minimum volume purchased is",
            "applicable for minimum purchase of",
            "where minimum volume purchased is",
            "for minimum volume purchased is",
            "minimum volume purchased is",
            "total volume purchased is",
            "minimum purchase of",
            "minimum purchased is",
            "at least",
        },
        key=len,
        reverse=True,
    )
)

_REGISTRATION_DAY_ANCHORS = (
    "registration within ",
    "registration before ",
    "registered within ",
    "registered before ",
)
_MIN_PURCHASE_SIGNALS = (
    "min qty",
    "minimum qty",
    "min quant",
    "minimum quant",
    "min vol",
    "minimum vol",
    "min volume",
    "minimum volume",
    "min purchase",
    "minimum purchase",
)
_ELIGIBILITY_NOTE_MARKERS = (
    "minimum",
    "registration",
    "volume",
    "purchase",
    "usage exceeds",
    "register",
)


def query_asks_warranty_registration_minimum(query: str) -> bool:
    """True when the user asks for min purchase/volume required to register warranty."""
    q = clip_text_for_regex((query or "").lower(), max_chars=_WARRANTY_QUERY_MAX_CHARS)
    cues = (
        "minimum quantity",
        "min quantity",
        "minimum purchase",
        "min purchase",
        "minimum volume",
        "min volume",
        "warranty registration",
        "register warranty",
        "warranty eligible",
        "eligibility for warranty",
        "reqd for warranty",
        "required for warranty",
        "required to register",
        "minimum qty",
        "min qty",
        "moq",
        "minimum order quantity",
        "min order quantity",
    )
    if any(c in q for c in cues):
        return True
    if "registration" in q and ("warranty" in q or "guarantee" in q or "register" in q):
        return True
    if any(sig in q for sig in _MIN_PURCHASE_SIGNALS) and (
        "warranty" in q or "guarantee" in q or "register" in q
    ):
        return True
    return False


def _is_volume_unit(unit: str) -> bool:
    u = (unit or "").lower().strip().rstrip(".")
    if u in ("l",) or u.startswith(("litre", "liter", "ltr")):
        return True
    return u in ("kg", "kgs") or u.startswith("kg")


def _normalize_unit(unit: str) -> str:
    u = (unit or "").lower().strip().rstrip(".")
    if u in ("l", "litre", "litres", "liter", "liters"):
        return "L"
    if u in ("kg", "kgs", "kilogram", "kilograms"):
        return "kg"
    return unit


def _format_quantity(qty: str, unit: str) -> str:
    cleaned = (qty or "").replace(",", "").strip()
    norm_unit = _normalize_unit(unit)
    if norm_unit == "L":
        if cleaned.isdigit():
            return f"{cleaned}L"
        return f"{cleaned} L"
    return f"{cleaned} {norm_unit}".strip()


def _read_quantity_and_unit(text: str, start: int) -> Optional[tuple[str, str]]:
    """Linear scan for ``<digits> <unit-word>`` (or ``12L``) after a MOQ phrase."""
    i = start
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    j = i
    while j < n and (text[j].isdigit() or text[j] in ".,"):
        j += 1
    if j == i:
        return None
    qty = text[i:j].replace(",", "").strip()
    k = j
    while k < n and text[k].isspace():
        k += 1
    unit_start = k
    while k < n and text[k].isalpha():
        k += 1
    if k == unit_start:
        return None
    unit = text[unit_start:k]
    if not _is_volume_unit(unit):
        return None
    return qty, unit


def _parse_l_plus_quantity(text: str) -> Optional[str]:
    t = clip_text_for_regex(text or "", max_chars=_WARRANTY_NOTE_MAX_CHARS)
    tl = t.lower()
    pos = tl.find("l+")
    if pos < 0:
        return None
    j = pos - 1
    while j >= 0 and t[j].isspace():
        j -= 1
    end = j + 1
    while j >= 0 and (t[j].isdigit() or t[j] in ".,"):
        j -= 1
    if end <= j + 1:
        return None
    if j >= 0 and (t[j].isalnum() or t[j] == "_"):
        return None
    return t[j + 1 : end].replace(",", "").strip()


def _extract_usage_percent(note: str) -> Optional[int]:
    nl = clip_text_for_regex((note or "").lower(), max_chars=_WARRANTY_NOTE_MAX_CHARS)
    anchor = "usage exceeds "
    idx = nl.find(anchor)
    if idx < 0:
        return None
    pct = _read_small_int(note, idx + len(anchor))
    if pct is None:
        return None
    tail = nl[idx + len(anchor) : idx + len(anchor) + 48]
    if "%" not in tail or "of" not in tail or "volume" not in tail:
        return None
    return pct


def _read_small_int(text: str, start: int, *, max_digits: int = 3) -> Optional[int]:
    i = start
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    j = i
    while j < n and text[j].isdigit():
        j += 1
    if j == i or j - i > max_digits:
        return None
    return int(text[i:j])


def _try_minimum_qty_purchased(blob: str, blob_l: str) -> Optional[tuple[str, str]]:
    needle = "minimum "
    idx = 0
    while idx < len(blob_l):
        found = blob_l.find(needle, idx)
        if found < 0:
            break
        start = found + len(needle)
        hit = _read_quantity_and_unit(blob, start)
        if hit:
            unit_end = start
            while unit_end < len(blob) and blob[unit_end].isspace():
                unit_end += 1
            qty_end = unit_end
            while qty_end < len(blob) and (blob[qty_end].isdigit() or blob[qty_end] in ".,"):
                qty_end += 1
            while qty_end < len(blob) and blob[qty_end].isspace():
                qty_end += 1
            unit_end = qty_end
            while unit_end < len(blob) and blob[unit_end].isalpha():
                unit_end += 1
            tail = blob_l[unit_end : unit_end + 12].lstrip()
            if tail.startswith("purchased"):
                return hit
        idx = found + 1
    return None


def _extract_registration_days(note: str) -> Optional[int]:
    note_l = clip_text_for_regex((note or "").lower(), max_chars=_WARRANTY_NOTE_MAX_CHARS)
    for anchor in _REGISTRATION_DAY_ANCHORS:
        idx = note_l.find(anchor)
        if idx < 0:
            continue
        days = _read_small_int(note, idx + len(anchor))
        if days is not None and note_l.find("days", idx) > idx:
            return days
    return None


def extract_warranty_registration_minimum(text: str) -> Optional[str]:
    """Return concise min quantity like '12L', '300 L', or '10 kg'."""
    blob = text or ""
    blob_l = blob.lower()

    plus_qty = _parse_l_plus_quantity(blob)
    if plus_qty:
        return _format_quantity(plus_qty, "L")

    purchased = _try_minimum_qty_purchased(blob, blob_l)
    if purchased:
        return _format_quantity(purchased[0], purchased[1])

    for prefix in _MOQ_PREFIXES:  # longest phrases first (see tuple builder above)
        idx = 0
        while idx < len(blob_l):
            found = blob_l.find(prefix, idx)
            if found < 0:
                break
            hit = _read_quantity_and_unit(blob, found + len(prefix))
            if hit:
                return _format_quantity(hit[0], hit[1])
            idx = found + 1
    return None


def _warranty_note(warranty: Any) -> str:
    if isinstance(warranty, dict):
        return str(warranty.get("note") or "").strip()
    if isinstance(warranty, str):
        return warranty.strip()
    return ""


def extract_warranty_eligibility_details(warranty: Any) -> Dict[str, Any]:
    """Structured eligibility parsed from warranty dict or note string."""
    note = _warranty_note(warranty)
    out: Dict[str, Any] = {}
    min_qty = extract_warranty_registration_minimum(note)
    if min_qty:
        out["min_purchase_quantity"] = min_qty
    registration_days = _extract_registration_days(note)
    if registration_days is not None:
        out["registration_days"] = registration_days
    usage_pct = _extract_usage_percent(note)
    if usage_pct is not None:
        out["usage_percent"] = usage_pct
    return out


def _eligibility_answer_parts(details: Dict[str, Any], *, include_label: bool) -> list[str]:
    min_qty = details.get("min_purchase_quantity")
    if not min_qty:
        return []
    parts: list[str] = []
    if include_label:
        parts.append(f"Minimum quantity for warranty registration: {min_qty}")
    else:
        parts.append(str(min_qty))
    if details.get("registration_days"):
        parts.append(f"registration within {details['registration_days']} days of purchase")
    if details.get("usage_percent"):
        parts.append(f"usage must exceed {details['usage_percent']}% of purchased volume")
    return parts


def format_warranty_eligibility_answer(warranty: Any, *, user_query: str = "") -> str:
    """Format warranty facts; prioritize min registration quantity when asked."""
    if not isinstance(warranty, dict):
        note = str(warranty or "").strip()
        if query_asks_warranty_registration_minimum(user_query):
            min_qty = extract_warranty_registration_minimum(note)
            if min_qty:
                return min_qty
            if note and any(marker in note.lower() for marker in _ELIGIBILITY_NOTE_MARKERS):
                return note
        return note

    note = _warranty_note(warranty)
    asks_min = query_asks_warranty_registration_minimum(user_query)
    details = extract_warranty_eligibility_details(warranty)

    if asks_min:
        parts = _eligibility_answer_parts(details, include_label=True)
        if parts:
            return "; ".join(parts)
        if note and any(marker in note.lower() for marker in _ELIGIBILITY_NOTE_MARKERS):
            return note

    parts: list[str] = []
    badge = warranty.get("badge_text")
    years = warranty.get("duration_years")
    if badge:
        parts.append(str(badge))
    elif years is not None:
        yr = int(years) if str(years).isdigit() else years
        parts.append(f"{yr} Year{'s' if str(yr) != '1' else ''}")
    wtype = warranty.get("warranty_type")
    if wtype:
        parts.append(str(wtype))
    if details.get("min_purchase_quantity"):
        parts.append(f"Minimum purchase for warranty registration: {details['min_purchase_quantity']}")
        if details.get("registration_days"):
            parts.append(f"register within {details['registration_days']} days")
        if details.get("usage_percent"):
            parts.append(f"usage >{details['usage_percent']}% required")
    elif note:
        parts.append(note)
    return "; ".join(p for p in parts if p)
