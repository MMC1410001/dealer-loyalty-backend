"""LLM-powered extraction of structured product facts from PIS / Warranty PDFs.

Goal: recover small but vital facts that are often missed due to PDF layout, tables,
and OCR spacing issues.

Output is flipbook-compatible "offering" dicts so existing JSONStore structured fact
retrieval works without changes.
"""

from __future__ import annotations

import json
import logging
import re
import ast
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from backend.src.generation.pdf_text_spacing import normalize_pdf_extract_spacing
from backend.src.generation.llm_service import LLMService
from backend.src.ingestion.chunker import DocumentChunker
from backend.src.ingestion.pdf_processor import DocumentContent

logger = logging.getLogger(__name__)


@dataclass
class LlmExtractStats:
    document_id: str
    model_name: str
    provider: str
    prompt_chars: int
    response_chars: int
    parse_ok: bool
    error: Optional[str] = None


_JSON_OBJ_RE = re.compile(r"\{[\s\S]{1,200000}\}")


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Best-effort parse: find a JSON object anywhere in the response."""
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty LLM response")

    # LangChain/Gemini sometimes returns a Python-ish dict string like:
    # "{'type': 'text', 'text': '...json...'}". Safely unwrap it.
    if s.startswith("{'") and "'text':" in s:
        try:
            unwrapped = ast.literal_eval(s)
            if isinstance(unwrapped, dict) and isinstance(unwrapped.get("text"), str) and unwrapped["text"].strip():
                s = unwrapped["text"].strip()
        except Exception:
            pass

    # Strip ```json fences if present.
    if s.startswith("```"):
        nl = s.find("\n")
        s = (s[nl + 1 :] if nl != -1 else s[3:]).strip()
        if s.endswith("```"):
            s = s[:-3].strip()

    try:
        return json.loads(s)
    except Exception:
        pass
    # If the response contains wrappers (e.g. Python-ish dict with single quotes, or ```json fences),
    # try parsing any inner JSON objects until one works.
    candidates: List[str] = []
    for m in _JSON_OBJ_RE.finditer(s):
        blob = m.group(0).strip()
        if blob.startswith('{"') or '\n  "product_name"' in blob or '"coverage"' in blob:
            candidates.append(blob)
    # Fall back to first match if nothing looks "JSON-ish".
    if not candidates:
        m = _JSON_OBJ_RE.search(s)
        if not m:
            raise ValueError("No JSON object found in LLM response")
        candidates = [m.group(0).strip()]
    last_err: Optional[Exception] = None
    for blob in candidates[:10]:
        try:
            return json.loads(blob)
        except Exception as e:
            last_err = e
            continue
    raise ValueError(f"Failed to parse any JSON object candidates: {last_err}")


def _invoke_llm_raw(llm: LLMService, prompt: str) -> str:
    """Invoke configured LLM and return raw response text (no parsing)."""
    invoke_kw: Dict[str, Any] = {}
    provider = getattr(llm, "_provider", "") or ""
    if provider == "google":
        # Match the mitigation used in LLMService for full text output.
        try:
            invoke_kw["automatic_function_calling"] = {"disable": True}
        except Exception:
            pass
    msg = llm.llm.invoke(prompt, **invoke_kw)
    raw = getattr(msg, "content", None)
    if isinstance(raw, list):
        return "\n".join(str(x) for x in raw if x is not None)
    return str(raw or "")


def _repair_to_strict_json(llm: LLMService, raw_text: str) -> str:
    """Second-pass: coerce a near-JSON response into strict JSON."""
    raw = (raw_text or "").strip()
    if not raw:
        raise ValueError("Empty raw text for repair")
    repair_prompt = (
        "Convert the following content into STRICT valid JSON.\n"
        "Rules:\n"
        "- Output ONLY JSON (no markdown, no commentary).\n"
        "- Use double quotes for all keys and string values.\n"
        "- Use null/true/false (JSON literals), not None/True/False.\n\n"
        "CONTENT:\n"
        f"{raw}\n"
    )
    return _invoke_llm_raw(llm, repair_prompt)


def _coalesce_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _as_str_list(val: Any, *, limit: int = 12) -> List[str]:
    if not val:
        return []
    out: List[str] = []
    if isinstance(val, list):
        for x in val:
            s = str(x).strip()
            if s:
                out.append(s)
            if len(out) >= limit:
                break
        return out
    s = str(val).strip()
    return [s] if s else []


def _spec_row(name: str, *, value_min: Any = None, value_max: Any = None, unit: str = "", note: str = "") -> Dict[str, Any]:
    row: Dict[str, Any] = {"name": name}
    vmin = _coalesce_num(value_min)
    vmax = _coalesce_num(value_max)
    if vmin is not None:
        row["value_min"] = vmin
    if vmax is not None:
        row["value_max"] = vmax
    if unit:
        row["unit"] = unit
    if note:
        row["note"] = note
    return row


def _normalize_llm_offering_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Convert LLM output payload into our offering fields (lenient)."""
    out: Dict[str, Any] = {}
    out["product_name"] = (payload.get("product_name") or "").strip() or None

    specs: List[Dict[str, Any]] = []

    cov = payload.get("coverage") or {}
    if isinstance(cov, dict):
        unit = str(cov.get("unit") or "").strip()
        if not unit:
            unit = "sq.ft./L"
        r = _spec_row(
            "Coverage",
            value_min=cov.get("min"),
            value_max=cov.get("max"),
            unit=unit,
            note=str(cov.get("note") or "").strip(),
        )
        if "value_min" in r or "value_max" in r or r.get("note"):
            if cov.get("coats") is not None:
                try:
                    r["coats"] = int(cov.get("coats"))
                except Exception:
                    pass
            specs.append(r)

    dil = payload.get("dilution") or {}
    if isinstance(dil, dict):
        r = _spec_row(
            "Dilution",
            value_min=dil.get("min_percent"),
            value_max=dil.get("max_percent"),
            unit="%",
            note=str(dil.get("note") or "").strip(),
        )
        if "value_min" in r or "value_max" in r or r.get("note"):
            specs.append(r)

    mix = payload.get("mixing_ratio") or {}
    if isinstance(mix, dict):
        note = str(mix.get("ratio") or "").strip()
        if note:
            specs.append({"name": "Mixing Ratio", "note": note})

    dry = payload.get("drying_time") or {}
    if isinstance(dry, dict):
        unit = str(dry.get("unit") or "hours").strip() or "hours"
        r = _spec_row(
            "Drying Time",
            value_min=dry.get("min"),
            value_max=dry.get("max"),
            unit=unit,
            note=str(dry.get("note") or "").strip(),
        )
        if "value_min" in r or "value_max" in r or r.get("note"):
            specs.append(r)

    sheen = str(payload.get("sheen_level") or "").strip()
    if sheen:
        specs.append({"name": "Sheen Level", "note": sheen[:160]})

    voc = str(payload.get("voc") or "").strip()
    if voc:
        specs.append({"name": "VOC", "note": voc[:160]})

    shelf = payload.get("shelf_life") or {}
    if isinstance(shelf, dict):
        qty = shelf.get("value")
        unit = str(shelf.get("unit") or "").strip()
        if qty is not None and unit:
            specs.append({"name": "Shelf Life", "note": f"{qty} {unit}".strip()})

    if specs:
        out["specs"] = specs

    w = payload.get("warranty") or {}
    if isinstance(w, dict):
        years = w.get("duration_years")
        try:
            years_i = int(years) if years is not None else None
        except Exception:
            years_i = None
        if years_i:
            out["warranty"] = {
                "duration_years": years_i,
                "badge_text": str(w.get("badge_text") or f"{years_i} Years").strip(),
                "warranty_type": (str(w.get("warranty_type") or "").strip() or None),
                "note": (str(w.get("note") or "").strip() or None),
            }

    features = _as_str_list(payload.get("features"))
    if features:
        out["features"] = features

    steps = _as_str_list(payload.get("application_steps"), limit=10)
    if steps:
        out["painting_system_steps"] = steps

    bases = _as_str_list(payload.get("bases"))
    if bases:
        out["bases"] = bases

    shades = payload.get("shades") or {}
    if isinstance(shades, dict):
        note = str(shades.get("note") or "").strip()
        if note:
            out["shades"] = {"count_min": None, "note": note}

    evidence = payload.get("evidence") or []
    if isinstance(evidence, list):
        # Keep small: used mainly for debugging and for scoring term overlap.
        ev_lines: List[str] = []
        for e in evidence[:10]:
            if isinstance(e, dict):
                pg = e.get("page")
                snip = str(e.get("snippet") or "").strip()
                if snip:
                    if pg:
                        ev_lines.append(f"p{pg}: {snip}")
                    else:
                        ev_lines.append(snip)
            elif isinstance(e, str) and e.strip():
                ev_lines.append(e.strip())
        if ev_lines:
            out["extraction_snippet"] = " | ".join(ev_lines)[:900]

    return out


def llm_offering_from_document(
    doc: DocumentContent,
    *,
    llm: Optional[LLMService] = None,
    model_override: Optional[str] = None,
    chunk_size_tokens: int = 900,
    chunk_overlap_tokens: int = 120,
    max_chunks_in_prompt: int = 14,
) -> Tuple[Dict[str, Any], LlmExtractStats]:
    """Extract an offering from one DocumentContent using an LLM."""
    llm = llm or LLMService(model=model_override)
    provider = getattr(llm, "_provider", "") or ""
    model_name = getattr(llm, "model_name", "") or (model_override or "")

    chunker = DocumentChunker(chunk_size=chunk_size_tokens, chunk_overlap=chunk_overlap_tokens)
    chunks = chunker.chunk_document(doc)

    # Page-aware, table-friendly: include page number + chunk text.
    chunk_lines: List[str] = []
    for c in chunks[:max_chunks_in_prompt]:
        txt = normalize_pdf_extract_spacing(c.text)
        chunk_lines.append(f"[page {c.page_number}] {txt}")
    context = "\n\n".join(chunk_lines).strip()

    sys_hint = (
        "You extract structured product facts from Acme Paints PIS and warranty PDFs. "
        "Be conservative: only output facts explicitly present in the context text."
    )

    schema = {
        "product_name": "string (best guess from context; keep original wording)",
        "coverage": {"min": "number|null", "max": "number|null", "unit": "string", "coats": "int|null", "note": "string|null"},
        "dilution": {"min_percent": "number|null", "max_percent": "number|null", "note": "string|null"},
        "mixing_ratio": {"ratio": "string|null", "note": "string|null"},
        "drying_time": {"min": "number|null", "max": "number|null", "unit": "hours|minutes|...", "note": "string|null"},
        "sheen_level": "string|null",
        "voc": "string|null",
        "shelf_life": {"value": "number|string|null", "unit": "string|null"},
        "warranty": {"duration_years": "int|null", "badge_text": "string|null", "warranty_type": "string|null", "note": "string|null"},
        "features": ["string", "..."],
        "application_steps": ["string", "..."],
        "bases": ["string", "..."],
        "shades": {"note": "string|null"},
        "evidence": [{"field": "string", "page": "int|null", "snippet": "string"}],
    }

    prompt = (
        f"{sys_hint}\n\n"
        f"Document type: {doc.document_type}\n"
        f"File name: {doc.file_path.name}\n"
        f"Detected product name: {doc.product_name}\n\n"
        "Return ONLY valid JSON (no markdown, no commentary) matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Rules:\n"
        "- If a value is not explicitly present, set it to null (or omit the sub-object entirely).\n"
        "- Prefer PIS for coverage/dilution/mixing/drying; prefer warranty PDF for duration_years.\n"
        "- When you extract a numeric fact, add an evidence item with a short snippet and page number.\n"
        "- For mixing ratio, keep the exact ratio text (e.g. \"1:1 (Base:Hardener)\").\n\n"
        "CONTEXT:\n"
        f"{context}\n"
    )

    stats = LlmExtractStats(
        document_id=doc.document_id,
        model_name=model_name,
        provider=provider,
        prompt_chars=len(prompt),
        response_chars=0,
        parse_ok=False,
    )
    try:
        raw = _invoke_llm_raw(llm, prompt)
        stats.response_chars = len(raw or "")
        try:
            payload = _extract_json_object(raw)
        except Exception:
            repaired_raw = _repair_to_strict_json(llm, raw)
            stats.response_chars = len(repaired_raw or "")
            payload = _extract_json_object(repaired_raw)
        normalized = _normalize_llm_offering_payload(payload)
        normalized.setdefault("product_name", doc.product_name)
        stats.parse_ok = True
        return normalized, stats
    except Exception as e:
        stats.error = str(e)
        raw_preview = (locals().get("raw") or "").replace("\n", " ")[:280]
        repaired_preview = (locals().get("repaired_raw") or "").replace("\n", " ")[:280]
        if repaired_preview:
            logger.warning(
                "LLM extraction failed for %s: %s | raw_preview=%r | repaired_preview=%r",
                doc.file_path.name,
                e,
                raw_preview,
                repaired_preview,
            )
        else:
            logger.warning(
                "LLM extraction failed for %s: %s | raw_preview=%r",
                doc.file_path.name,
                e,
                raw_preview,
            )
        # Fallback: empty normalized payload (caller may merge with regex extractor)
        return {"product_name": doc.product_name}, stats

