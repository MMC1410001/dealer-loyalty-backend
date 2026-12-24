"""Format coverage specs with complete units of measurement (UoM) for answers."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_COVERAGE_SPAN_RE = re.compile(
    r"(\d{1,5}(?:\.\d+)?)\s*[-–]\s*(\d{1,5}(?:\.\d+)?)\s*"
    r"(sq\.?\s*ft\.?/?\s*(?:kg|ltr?|l)(?:\s*/\s*coat)?|"
    r"sqft/?\s*(?:kg|ltr?|l)(?:\s*/\s*coat)?|"
    r"sq\.?\s*m\.?/?\s*(?:kg|ltr?|l)(?:\s*/\s*coat)?)",
    re.IGNORECASE,
)

_SQ_FT_LABEL = "sq.ft"
_SQ_FT_TOKEN = "sqft"  # nosec B105


def _uses_imperial_sq_ft(low: str, original: str) -> bool:
    return _SQ_FT_TOKEN in low or _SQ_FT_LABEL in original.lower()


def _kg_coverage_unit(low: str, original: str, *, per_coat: bool) -> str:
    imperial = _uses_imperial_sq_ft(low, original)
    if per_coat:
        return f"{_SQ_FT_LABEL}./kg/coat" if imperial else "sq.m/kg/coat"
    return f"{_SQ_FT_LABEL}./kg" if imperial else "sq.m/kg"


def normalize_coverage_unit(unit: str) -> str:
    """Canonical display label for coverage UoM."""
    u = (unit or "").strip()
    if not u:
        return ""
    low = u.lower().replace(" ", "")
    if "kg" in low:
        return _kg_coverage_unit(low, u, per_coat="/coat" in low)
    if "sqm" in low or "sq.m" in u.lower():
        return "sq.m/L"
    if _uses_imperial_sq_ft(low, u):
        return f"{_SQ_FT_LABEL}./L"
    return u


def _fmt_num(value: Any) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return f"{f:g}"


def _uom_from_span_text(span: str) -> str:
    return normalize_coverage_unit(span)


def parse_coverage_spans_from_text(text: str) -> List[Tuple[str, str, str]]:
    """Return list of (lo, hi, uom) parsed from free text (notes, snippets)."""
    out: List[Tuple[str, str, str]] = []
    seen: set[str] = set()
    for m in _COVERAGE_SPAN_RE.finditer(text or ""):
        lo, hi, raw_uom = m.group(1), m.group(2), m.group(3)
        uom = _uom_from_span_text(raw_uom)
        key = f"{lo}-{hi}-{uom}"
        if key in seen:
            continue
        seen.add(key)
        out.append((lo, hi, uom))
    return out


def _pick_note_span(
    note_spans: List[Tuple[str, str, str]],
    *,
    imperial: bool,
) -> Optional[Tuple[str, str, str]]:
    if imperial:
        return next((s for s in note_spans if _SQ_FT_LABEL in s[2] or s[2].startswith(_SQ_FT_LABEL)), None)
    return next((s for s in note_spans if s[2].startswith("sq.m")), None)


def _range_label(lo: Any, hi: Any, unit: str) -> str:
    unit = normalize_coverage_unit(unit)
    lo_s, hi_s = _fmt_num(lo), _fmt_num(hi)
    if lo_s == hi_s:
        core = lo_s
    else:
        core = f"{lo_s}-{hi_s}"
    return f"{core} {unit}".strip() if unit else core


def format_coverage_spec(spec: Dict[str, Any], *, prefer_imperial: bool = True) -> str:
    """Render one coverage spec dict with numeric range + UoM (and note alternates when useful)."""
    if not isinstance(spec, dict):
        return str(spec or "")

    raw = spec.get("value_raw")
    if raw:
        return str(raw).strip()

    note = str(spec.get("note") or "").strip()
    vm = spec.get("value_min")
    vx = spec.get("value_max") if spec.get("value_max") is not None else vm
    unit = normalize_coverage_unit(str(spec.get("unit") or ""))
    coats = spec.get("coats")
    note_spans = parse_coverage_spans_from_text(note)

    parts: List[str] = []

    if vm is not None and vx is not None:
        primary = _range_label(vm, vx, unit)
        imperial_alt = _pick_note_span(note_spans, imperial=True)
        metric_alt = _pick_note_span(note_spans, imperial=False)

        if prefer_imperial and imperial_alt and unit.startswith("sq.m"):
            imp_label = _range_label(imperial_alt[0], imperial_alt[1], imperial_alt[2])
            if imp_label.lower() not in primary.lower():
                primary = f"{imp_label} ({_range_label(vm, vx, unit)})"
        elif metric_alt and unit.startswith(_SQ_FT_LABEL) and prefer_imperial is False:
            primary = f"{_range_label(vm, vx, unit)} ({_range_label(metric_alt[0], metric_alt[1], metric_alt[2])})"
        elif not unit and note_spans:
            primary = _range_label(note_spans[0][0], note_spans[0][1], note_spans[0][2])
        parts.append(primary)
    elif note_spans:
        parts.append(_range_label(note_spans[0][0], note_spans[0][1], note_spans[0][2]))
        for lo, hi, uom in note_spans[1:2]:
            label = _range_label(lo, hi, uom)
            if label not in parts[0]:
                parts[0] = f"{parts[0]}; {label}"
    elif note:
        return note

    if not parts:
        return note or ""

    out = parts[0]
    if coats:
        out += f" ({int(coats)} coats)" if str(coats).isdigit() else f" ({coats} coats)"
    if note and note not in out and len(note) < 120 and not note_spans:
        out += f" — {note}"
    return out


def format_coverage_fact_value(value: Any, *, prefer_imperial: bool = True) -> str:
    """Format coverage fact payloads (list of specs or single dict)."""
    if isinstance(value, list):
        bits = [
            format_coverage_spec(item, prefer_imperial=prefer_imperial)
            for item in value
            if isinstance(item, dict)
        ]
        return "; ".join(b for b in bits if b)[:700]
    if isinstance(value, dict):
        return format_coverage_spec(value, prefer_imperial=prefer_imperial)
    return str(value or "")[:700]
