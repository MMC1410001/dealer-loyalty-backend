"""Extract structured product facts from PIS/warranty PDF text (native + OCR).

Output shape matches flipbook offerings so JSONStore can reuse structured fact retrieval.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from backend.src.generation.pdf_text_spacing import normalize_pdf_extract_spacing
from backend.src.ingestion.pdf_processor import DocumentContent
from backend.src.util.regex_safe import parse_ambient_application_temp_c

_COVERAGE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)(?:coverage[^.\n|]{0,32}[|:\s-]+)?"
        r"(\d{1,4}(?:\.\d+)?)\s*[-–]\s*(\d{1,4}(?:\.\d+)?)\s*"
        r"(?:sq\.?\s*ft\.?|sqft)\.?\s*/?\s*(?:kg|ltr?|l)"
        r"(?:\s*/\s*coat)?(?:\s*for\s*(\d)\s*coats?)?"
    ),
    re.compile(
        r"(?i)(?:coverage[^.\n|]{0,32}[|:\s-]+)?"
        r"(\d{1,4}(?:\.\d+)?)\s*[-–]\s*(\d{1,4}(?:\.\d+)?)\s*"
        r"sq\.?\s*m\.?\s*/?\s*(?:kg|ltr?|l)"
        r"(?:\s*for\s*(\d)\s*coats?)?"
    ),
    re.compile(
        r"(?i)forced\s+coverage\s+of\s+"
        r"(\d{1,4}(?:\.\d+)?)\s*[-–]\s*(\d{1,4}(?:\.\d+)?)\s*"
        r"(?:sq\.?\s*ft\.?|sqft)\.?\s*/?\s*(?:kg|ltr?|l)"
    ),
    re.compile(
        r"(?i)(?:forced\s+)?coverage\s+of\s+(\d{1,4}(?:\.\d+)?)\s*"
        r"(?:sq\.?\s*ft\.?|sqft)\s*/?\s*kg(?:\s*/\s*coat)?"
    ),
)

_SPEC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "dilution",
        re.compile(
            r"(?i)(?:dilution|dilute|thinning)[^.\n]{0,80}?(\d{1,3}(?:\.\d+)?)\s*[-–]\s*(\d{1,3}(?:\.\d+)?)\s*%"
        ),
    ),
    (
        "dilution_ml",
        re.compile(
            r"(?i)use\s*1\s*l\s*paint\s*mixed\s*with\s*(\d{2,4})\s*[-–]\s*(\d{2,4})\s*ml\s*of\s*water"
        ),
    ),
    (
        "mixing_ratio",
        re.compile(
            r"(?i)(?:mixing\s+ratio|mix\s+ratio)[^.\n]{0,120}?"
            r"(\d{1,2})\s*:\s*(\d{1,2})|(\d{1,2})\s*[-–]\s*(\d{1,2})\s*(?:base\s*:\s*hardener|base\s*hardener)"
        ),
    ),
    (
        "drying_time",
        re.compile(
            r"(?i)(?:drying\s+time|dry\s+time|surface\s+dry|hard\s+dry|recoat\s+time|touch\s+dry)"
            r"[^.\n]{0,80}?(\d{1,3}(?:\.\d+)?)\s*[-–]?\s*(\d{1,3}(?:\.\d+)?)?\s*(hours?|hrs?|minutes?|mins?)"
        ),
    ),
    (
        "sheen",
        re.compile(r"(?i)sheen\s+level[^.\n]{0,80}?([^\n.]{3,80})"),
    ),
    (
        "voc",
        re.compile(r"(?i)\bvoc\b[^.\n]{0,60}?([^\n.]{3,60})"),
    ),
    (
        "shelf_life",
        re.compile(r"(?i)shelf\s+life[^.\n]{0,60}?(\d{1,3})\s*(months?|years?|days?)"),
    ),
    (
        "shades",
        re.compile(r"(?i)(?:colou?rs?\s+available|shades?)[^.\n]{0,40}?(\d{3,4})\s*\+?"),
    ),
)

_WARRANTY_YEAR = re.compile(r"(?i)(\d{1,2})\s*(?:year|years|yr|yrs)\s*(?:warranty|guarantee)?")
_WARRANTY_BADGE = re.compile(
    r"(?i)(\d{1,2})\s*years?\s+warranty|\bup\s*to\s+(\d{1,2})\s*years?\b"
)
def _unit_from_coverage_match(m: re.Match[str]) -> str:
    from backend.app.kb.coverage_uom import normalize_coverage_unit

    return normalize_coverage_unit(m.group(0) or "")


def _spec_dict(
    name: str,
    value_min: Any = None,
    value_max: Any = None,
    unit: str = "",
    note: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": name}
    if value_min is not None:
        out["value_min"] = value_min
    if value_max is not None:
        out["value_max"] = value_max
    if unit:
        out["unit"] = unit
    if note:
        out["note"] = note
    out.update(extra)
    return out


def extract_specs_from_text(text: str) -> List[Dict[str, Any]]:
    """Parse common PIS/warranty spec lines from normalized document text."""
    t = normalize_pdf_extract_spacing(text or "")
    specs: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for cov_pat in _COVERAGE_PATTERNS:
        for m in cov_pat.finditer(t):
            key = f"coverage:{m.group(0)[:120]}"
            if key in seen:
                continue
            seen.add(key)
            coats = None
            if m.lastindex and m.lastindex >= 3 and m.group(3):
                coats = int(m.group(3))
            if coats is None:
                coat_m = re.search(r"(\d)\s*coats?", m.group(0), re.I)
                if coat_m:
                    coats = int(coat_m.group(1))
            g2 = m.group(2) if m.lastindex and m.lastindex >= 2 else None
            lo = float(m.group(1))
            hi = float(g2) if g2 is not None else lo
            spec = _spec_dict(
                "Coverage",
                lo,
                hi,
                _unit_from_coverage_match(m),
            )
            if coats:
                spec["coats"] = coats
            specs.append(spec)

    for kind, pattern in _SPEC_PATTERNS:
        for m in pattern.finditer(t):
            key = f"{kind}:{m.group(0)[:120]}"
            if key in seen:
                continue
            seen.add(key)
            if kind == "dilution":
                note = "with water" if "water" in m.group(0).lower() else ""
                specs.append(_spec_dict("Dilution", float(m.group(1)), float(m.group(2)), "%", note))
            elif kind == "dilution_ml":
                lo = int(m.group(1))
                hi = int(m.group(2))
                if lo > 0 and hi > 0:
                    # Convert "per 1L paint mixed with 500-600ml water" into dilution %.
                    # Approx dilution % = water_ml / paint_ml * 100.
                    specs.append(
                        _spec_dict(
                            "Dilution",
                            round(lo / 10.0, 2),
                            round(hi / 10.0, 2),
                            "%",
                            "derived from 1L paint + water (ml)",
                        )
                    )
            elif kind == "mixing_ratio":
                if m.group(1) and m.group(2):
                    note = f"{m.group(1)}:{m.group(2)} (Base: Hardener)"
                    specs.append(_spec_dict("Mixing Ratio", note=note))
                elif m.group(3) and m.group(4):
                    specs.append(
                        _spec_dict(
                            "Mixing Ratio",
                            int(m.group(3)),
                            int(m.group(4)),
                            note="Base: Hardener",
                        )
                    )
            elif kind == "drying_time":
                lo = float(m.group(1)) if m.group(1) else None
                hi = float(m.group(2)) if m.group(2) else lo
                unit = (m.group(3) or "hours").lower()
                specs.append(_spec_dict("Drying Time", lo, hi, unit))
            elif kind == "sheen":
                specs.append(_spec_dict("Sheen Level", note=m.group(1).strip()[:120]))
            elif kind == "voc":
                specs.append(_spec_dict("VOC", note=m.group(1).strip()[:80]))
            elif kind == "shelf_life":
                specs.append(_spec_dict("Shelf Life", note=f"{m.group(1)} {m.group(2)}"))
            elif kind == "shades":
                specs.append(
                    {
                        "name": "Shades",
                        "value_raw": f"{m.group(1)}+",
                        "value_min": int(m.group(1)),
                    }
                )

    if not any(s.get("name") == "Mixing Ratio" for s in specs):
        mix_m = re.search(
            r"(?i)mixing\s+ratio[^.\n]{0,120}?(\d{2,3})\s*:\s*(\d{2,3})",
            t,
        )
        if mix_m:
            specs.append(
                _spec_dict(
                    "Mixing Ratio",
                    note=f"{mix_m.group(1)}:{mix_m.group(2)} (Base: Hardener)",
                )
            )

    if not any(
        s.get("name") == "Drying Time"
        and "recoat" in str(s.get("note") or s.get("unit") or "").lower()
        for s in specs
    ):
        recoat_m = re.search(
            r"(?is)(?:recoat(?:ing)?(?:\s+time)?|between\s+(?:each\s+)?coat).{0,48}?"
            r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s*(?:hrs?|hours?)",
            t,
        )
        if recoat_m:
            specs.append(
                _spec_dict(
                    "Drying Time",
                    float(recoat_m.group(1)),
                    float(recoat_m.group(2)),
                    "hours",
                    note="between recoats",
                )
            )

    temp_range = parse_ambient_application_temp_c(t)
    if temp_range:
        lo, hi = temp_range
        specs.append(
            _spec_dict(
                "Application Temperature",
                lo,
                hi,
                "°C",
                note="ambient application range",
            )
        )

    return specs


def extract_warranty_from_text(text: str) -> Optional[Dict[str, Any]]:
    t = normalize_pdf_extract_spacing(text or "")
    warranty: Optional[Dict[str, Any]] = None
    badge = _WARRANTY_BADGE.search(t)
    if badge:
        years = badge.group(1) or badge.group(2)
        if years:
            y = int(years)
            warranty = {
                "duration_years": y,
                "badge_text": f"{y} YEARS WARRANTY",
                "warranty_type": None,
            }
    if warranty is None:
        years = [int(m.group(1)) for m in _WARRANTY_YEAR.finditer(t)]
        if years:
            y = max(years)
            warranty = {
                "duration_years": y,
                "badge_text": f"{y} Years",
                "warranty_type": None,
            }
    try:
        from backend.app.kb.warranty_eligibility import (
            extract_warranty_eligibility_details,
            extract_warranty_registration_minimum,
        )

        min_qty = extract_warranty_registration_minimum(t)
        if min_qty:
            if warranty is None:
                table_years = [
                    int(m.group(1))
                    for m in re.finditer(
                        r"(?i)(?:warranty\s+period|parameter|years?\s+warranty)[^\n]{0,200}?(\d{1,2})\s*(?:year|years)\b",
                        t,
                    )
                ]
                if not table_years:
                    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
                    for i, ln in enumerate(lines):
                        if re.fullmatch(r"(?i)years?", ln) and i + 1 < len(lines):
                            nums = [
                                int(x)
                                for x in re.findall(r"\b(\d{1,2})\b", "\n".join(lines[i + 1 : i + 6]))
                                if 1 <= int(x) <= 20
                            ]
                            if nums:
                                table_years.append(max(nums))
                                break
                y = max(table_years) if table_years else None
                warranty = {
                    "duration_years": y,
                    "badge_text": f"{y} Years" if y else None,
                    "warranty_type": None,
                }
            details = extract_warranty_eligibility_details({"note": t})
            note_bits = [
                f"Warranty is applicable only in case where the minimum volume of Product purchased is "
                f"{min_qty.replace('L', ' Litres').replace('kg', ' kg')} or more."
            ]
            if details.get("usage_percent"):
                note_bits.append(
                    f"its usage exceeds {details['usage_percent']}% of purchased volume"
                )
            if details.get("registration_days"):
                note_bits.append(
                    f"Product must be registered within {details['registration_days']} days from the date of purchase"
                )
            warranty["note"] = "; ".join(note_bits) + "."
    except Exception:
        pass
    if warranty is None:
        return None
    return warranty


def extract_features_from_text(text: str, limit: int = 8) -> List[str]:
    t = normalize_pdf_extract_spacing(text or "")
    features: List[str] = []
    for line in re.split(r"[\n•·]", t):
        line = line.strip()
        if len(line) < 8 or len(line) > 120:
            continue
        if re.search(
            r"(?i)\b(resistance|whiteness|brightness|washability|anti[- ]?bacterial|stain|gloss|smooth|coverage|dilution|micro[- ]?particle|particle)\b",
            line,
        ):
            if line not in features:
                features.append(line)
        if len(features) >= limit:
            break
    return features


def extract_bases_from_text(text: str) -> Optional[List[str]]:
    t = normalize_pdf_extract_spacing(text or "")
    tl = t.lower()
    if re.search(r"(?i)\bsingle\s+tintable\s+base\b", tl):
        return ["Tintable Base"]
    m = re.search(r"(?i)(\d{1,2})\s+tintable\s+bases?\b", tl)
    if m:
        count = int(m.group(1))
        return [f"Tintable Base {i + 1}" for i in range(count)]
    m = re.search(r"(?i)white\s*\+\s*(\d{1,2})\s+bases?\s+available", tl)
    if m:
        count = int(m.group(1))
        return ["White"] + [f"Base {i + 1}" for i in range(count)]
    return None


def extract_application_steps(text: str, limit: int = 6) -> List[str]:
    steps: List[str] = []
    t = normalize_pdf_extract_spacing(text or "")
    for m in re.finditer(
        r"(?i)(?:surface\s+preparation|application|how\s+to\s+apply)[:\s-]+([^\n]{20,400})",
        t,
    ):
        chunk = m.group(1)
        for part in re.split(r"(?<=[.!?])\s+", chunk):
            part = part.strip()
            if len(part) > 15 and part not in steps:
                steps.append(part[:240])
            if len(steps) >= limit:
                return steps
    return steps


def offering_from_document(doc: DocumentContent, *, use_ocr: bool) -> Dict[str, Any]:
    """Build one flipbook-compatible offering from a PIS or warranty PDF."""
    full_text = doc.full_text
    specs = extract_specs_from_text(full_text)
    warranty = extract_warranty_from_text(full_text) if doc.document_type == "warranty" else None
    if not warranty and doc.document_type == "pis":
        warranty = extract_warranty_from_text(full_text)

    features = extract_features_from_text(full_text)
    application = extract_application_steps(full_text)

    shades_note = None
    for sp in specs:
        if sp.get("name") == "Shades":
            shades_note = sp.get("value_raw")
            break

    entity_id = f"supplement_{doc.document_id}"
    offering: Dict[str, Any] = {
        "entity_id": entity_id,
        "is_acme_paints": True,
        "product_name": doc.product_name or doc.document_id.replace("_", " ").title(),
        "subbrand": doc.product_family if doc.product_family != "unknown" else None,
        "variant": None,
        "source_file": doc.file_path.name,
        "source_doc_type": doc.document_type,
        "source_document_id": doc.document_id,
        "extract_method": "ocr" if any(p.is_ocr for p in doc.pages) else "native",
        "ocr_confidence_avg": round(doc.avg_ocr_confidence, 3),
    }
    if specs:
        offering["specs"] = specs
    if warranty:
        offering["warranty"] = warranty
    if features:
        offering["features"] = features
    if application:
        offering["painting_system_steps"] = application
    if shades_note:
        offering["shades"] = {"count_min": None, "note": shades_note}
    bases = extract_bases_from_text(full_text)
    if bases:
        offering["bases"] = bases

    snippet = full_text[:600].replace("\n", " ")
    if snippet.strip():
        offering["extraction_snippet"] = snippet.strip()

    return offering


def build_supplement_doc(offerings: List[Dict[str, Any]], *, built_from: str) -> Dict[str, Any]:
    """Wrap offerings in improved-json pages/sections shape."""
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for off in offerings:
        key = off.get("source_file") or "unknown"
        by_source.setdefault(key, []).append(off)

    pages: List[Dict[str, Any]] = []
    page_num = 1
    for source_file, offs in sorted(by_source.items()):
        pages.append(
            {
                "page_num": page_num,
                "sections": [
                    {
                        "section_id": f"supplement_{re.sub(r'[^a-z0-9]+', '_', source_file.lower()).strip('_')}",
                        "title": f"Supplement: {source_file}",
                        "offerings": offs,
                    }
                ],
            }
        )
        page_num += 1

    return {
        "doc_id": "pis_warranty_supplement",
        "source_file": built_from,
        "doc_meta": {
            "purpose": (
                "Structured facts extracted from layout-heavy PIS and warranty PDFs "
                "(native text + OCR). Used when RAG chunks miss tables and small specs."
            ),
            "doc_type": "pis_warranty_supplement",
            "schema": "flipbook-compatible offerings with specs, warranty, features, application",
        },
        "pages": pages,
    }


def merge_supplement_docs(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merge offerings by entity_id; incoming wins on conflict."""
    merged: Dict[str, Any] = dict(existing)
    merged.setdefault("pages", [])
    index: Dict[str, Dict[str, Any]] = {}
    for page in merged.get("pages") or []:
        for sec in page.get("sections") or []:
            for off in sec.get("offerings") or []:
                eid = off.get("entity_id")
                if eid:
                    index[eid] = off

    for page in incoming.get("pages") or []:
        for sec in page.get("sections") or []:
            for off in sec.get("offerings") or []:
                eid = off.get("entity_id")
                if eid:
                    index[eid] = off

    merged_doc = build_supplement_doc(list(index.values()), built_from=incoming.get("source_file", "merged"))
    merged_meta = dict(merged_doc.get("doc_meta") or {})
    if isinstance(existing.get("doc_meta"), dict):
        merged_meta = {**existing["doc_meta"], **merged_meta}
    if isinstance(incoming.get("doc_meta"), dict):
        incoming_stats = incoming["doc_meta"].get("build_stats")
        if incoming_stats:
            merged_meta["build_stats"] = incoming_stats
    merged_doc["doc_meta"] = merged_meta
    return merged_doc
