# backend/app/answer/composer.py
"""
Final response assembly: separate sections per intent and per product.
Citations: only relevant sources — RAG limited to chunks used in the answer, deduped by document; JSON one per dataset.
Never make up pricing/reward/shade/competitor/warranty; state what was found and what wasn't.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from backend.app.memory import ConversationState
from backend.app.kb.query_phrases import (
    COMPETITOR_STYLE_QUERY_PHRASES,
    MCQ_HINDI_OPTION_PICK_PHRASES,
    PHRASE_COMPETITION_AGAINST,
    PHRASE_COMPETES_WITH,
    SKIP_PM_SIMILARITY_PHRASES,
)
from backend.src.util.text_patterns import RE_BASE_SHADES_COUNT, RE_NON_ALNUM

try:
    from backend.src.config.settings import settings as _settings
except Exception:
    _settings = None

# RAG / citation display: single source for extension lists (Sonar S1192)
_JSON_EXT = ".json"
_XLSX_EXT = ".xlsx"
_PDF_EXT = ".pdf"
_DOC_EXT = ".doc"
_DOCX_EXT = ".docx"
_XLS_EXT = ".xls"
_STRIP_FILE_EXTENSIONS: Tuple[str, ...] = (_PDF_EXT, _JSON_EXT, _XLSX_EXT, _XLS_EXT, _DOC_EXT, _DOCX_EXT)
_RAG_HAS_EXT_SUFFIXES: Tuple[str, ...] = (_PDF_EXT, _JSON_EXT, _XLSX_EXT, _DOC_EXT)
_TABULAR_DOC_EXTS: Tuple[str, ...] = (_PDF_EXT, _JSON_EXT, _XLSX_EXT, _XLS_EXT)

# Bounded-gap whitespace in pricing/user-query regexes (Sonar S1192 / S5852).
_RE_WS_GAP_24 = r"\s{0,24}"

_BRAND_STRIP_TOKENS = frozenset(
    {"acme", "acme", "style", "calista", "prime", "one", "alldry", "allwood"}
)


def _prefer_imperial_from_query(user_query: str) -> bool:
    q_l = (user_query or "").lower()
    return any(t in q_l for t in ("sq ft", "sqft", "sq.ft", "square feet"))


def _canon_structured_product_key(name: str) -> str:
    try:
        s = re.sub(RE_NON_ALNUM, " ", (name or "").lower())
        toks = [t for t in s.split() if t and t not in _BRAND_STRIP_TOKENS]
        return " ".join(toks).strip()
    except Exception:
        return (name or "").strip().lower()


def _warranty_months_score(v: Any) -> int:
    """Best-effort normalize a warranty fact value to months for ranking."""
    try:
        if isinstance(v, dict):
            dy = v.get("duration_years")
            if dy is not None:
                badge = str(v.get("badge_text") or "").lower()
                penalty = 1 if "month" in badge and "year" not in badge else 0
                return int(dy) * 12 + 3 - penalty
            v = str(v.get("badge_text") or "")
        s = str(v or "").lower()
        m = re.search(r"\b(\d{1,2})\s*(?:years?|yrs?)\b", s)
        if m:
            return int(m.group(1)) * 12 + 2
        m = re.search(r"\b(\d{1,3})\s*(?:months?|mos?)\b", s)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


def _row_json_dict(r: Any) -> Dict[str, Any]:
    if not isinstance(r, dict):
        return {}
    rj = r.get("row_json")
    if isinstance(rj, dict):
        return rj
    return r


def _format_structured_list_item(item: Any, *, prefer_imperial: bool) -> str:
    from backend.app.kb.coverage_uom import format_coverage_spec

    if not isinstance(item, dict):
        return str(item)
    name = item.get("name")
    if name and "coverage" in str(name).lower():
        bit = format_coverage_spec(item, prefer_imperial=prefer_imperial or True)
        if bit:
            return f"{name}: {bit}" if name else bit
        return ""
    raw = item.get("value_raw")
    if raw:
        return f"{name}: {raw}" if name else str(raw)
    lo = item.get("value_min")
    hi = item.get("value_max")
    unit = item.get("unit") or ""
    coats = item.get("coats")
    note = item.get("note")
    if lo is not None:
        if name and "mix" in str(name).lower() and hi is not None:
            rng = f"{lo}:{hi}"
        else:
            rng = f"{lo}-{hi}" if hi is not None else str(lo)
        bit = f"{name + ': ' if name else ''}{rng} {unit}".strip()
        if coats:
            bit += f" ({coats} coats)"
        if note:
            bit += f" ({note})"
        return bit
    if note:
        return f"{name}: {note}" if name else str(note)
    return ", ".join(f"{k}: {v}" for k, v in item.items() if v is not None)[:160]


def _format_structured_dict_value(value: Dict[str, Any], *, prefer_imperial: bool, user_query: str) -> str:
    from backend.app.kb.coverage_uom import format_coverage_spec
    from backend.app.kb.warranty_eligibility import format_warranty_eligibility_answer

    if "coverage" in str(value.get("name") or "").lower():
        return format_coverage_spec(value, prefer_imperial=prefer_imperial or True)
    if value.get("count_min") is not None or value.get("count_max") is not None:
        lo = value.get("count_min")
        hi = value.get("count_max")
        note = value.get("note") or ""
        if lo is not None and hi is not None and lo != hi:
            return f"{lo}-{hi}{note}".strip()
        if lo is not None:
            return f"{lo}{note}".strip()
        return f"{hi}{note}".strip()
    if any(k in value for k in ("duration_years", "badge_text", "warranty_type", "note")) and not value.get("name"):
        return format_warranty_eligibility_answer(value, user_query=user_query)
    badge = value.get("badge_text")
    if badge:
        return str(badge)
    return ", ".join(f"{k}: {v}" for k, v in value.items() if v is not None)[:700]


def _warranty_display_str(w: Dict[str, Any]) -> str:
    badge = (w.get("badge_text") or "") if isinstance(w, dict) else ""
    if badge:
        return str(badge)
    years = w.get("duration_years") if isinstance(w, dict) else None
    if years:
        return f"{years}-year warranty"
    return ""


def _competitor_row_warranty_cwstr(cw: Any) -> str:
    if isinstance(cw, (int, float)):
        return f"{cw} yr warranty"
    if cw:
        return str(cw)[:50]
    return ""


def _flipbook_shade_note(shades: Any) -> str:
    if not isinstance(shades, dict) or not (shades.get("count_min") or shades.get("count_max")):
        return ""
    return f"{shades.get('count_min') or ''}{shades.get('note') or ''} shades".strip()


def _flipbook_spec_bits(specs: Any) -> List[str]:
    from backend.app.kb.coverage_uom import format_coverage_spec

    spec_bits: List[str] = []
    for s in (specs or [])[:4]:
        if not isinstance(s, dict):
            continue
        nm = s.get("name")
        if nm and "coverage" in str(nm).lower():
            bit = format_coverage_spec(s, prefer_imperial=True)
            if bit:
                spec_bits.append(f"{nm}: {bit}")
            continue
        lo, hi, u = s.get("value_min"), s.get("value_max"), s.get("unit") or ""
        if nm and lo is not None:
            spec_bits.append(f"{nm}: {lo}-{hi} {u}".strip())
    return spec_bits


def _format_structured_fact_value(value: Any, *, user_query: str = "") -> str:
    prefer_imperial = _prefer_imperial_from_query(user_query)
    if isinstance(value, list):
        parts = [
            bit
            for item in value[:8]
            if (bit := _format_structured_list_item(item, prefer_imperial=prefer_imperial))
        ]
        return "; ".join(parts)[:700]
    if isinstance(value, dict):
        return _format_structured_dict_value(value, prefer_imperial=prefer_imperial, user_query=user_query)
    return str(value)[:700]


def _structured_fact_json_entries(json_results: Dict[str, Any]) -> List[tuple[str, List[Dict[str, Any]]]]:
    """Query-matched supplement rows first, then per-product structured facts."""
    out: List[tuple[str, List[Dict[str, Any]]]] = []
    for priority_key in ("structured_facts_query", "eval_structured_facts_query"):
        rows = json_results.get(priority_key) or []
        if rows:
            out.append((priority_key, rows))
    for k, rows in json_results.items():
        if k.startswith("structured_facts_") and rows:
            out.append((k, rows))
    return out


def _rows_are_warranty_only(rows: List[Dict[str, Any]]) -> bool:
    for r in (rows or [])[:20]:
        rj = r.get("row_json") or r
        facts = rj.get("facts") if isinstance(rj, dict) and isinstance(rj.get("facts"), dict) else {}
        if not facts:
            continue
        if set(facts.keys()) != {"warranty"}:
            return False
    return True


def _collapse_warranty_duplicate_rows(rows: List[Dict[str, Any]], user_query: str) -> List[Dict[str, Any]]:
    if not _rows_are_warranty_only(rows):
        return rows
    best_by_product: Dict[str, Dict[str, Any]] = {}
    best_score: Dict[str, int] = {}
    asks_min_reg = False
    try:
        from backend.app.kb.warranty_eligibility import (
            extract_warranty_registration_minimum,
            query_asks_warranty_registration_minimum,
        )

        asks_min_reg = query_asks_warranty_registration_minimum(user_query)
    except Exception:
        asks_min_reg = False
    for r in (rows or [])[:60]:
        rj = r.get("row_json") or r
        if not isinstance(rj, dict):
            continue
        pname = rj.get("product_name") or r.get("product_name") or "Product"
        pid = (r.get("baseproduct_id") or "").strip()
        facts = rj.get("facts") if isinstance(rj.get("facts"), dict) else {}
        if "warranty" not in facts:
            continue
        warranty_val = facts.get("warranty")
        if asks_min_reg:
            note = str((warranty_val or {}).get("note") or "") if isinstance(warranty_val, dict) else ""
            score = 1000 if extract_warranty_registration_minimum(note) else 0
        else:
            score = _warranty_months_score(warranty_val)
        key = pid if pid else _canon_structured_product_key(str(pname))
        if key not in best_score or score > best_score[key]:
            best_score[key] = score
            best_by_product[key] = r
    return list(best_by_product.values()) if best_by_product else rows


def _structured_fact_priority_types(user_query: str) -> List[str]:
    q_l = (user_query or "").lower()
    priority_types: List[str] = []
    if "voc" in q_l:
        priority_types.append("technical_specs")
    if any(w in q_l for w in ("mixing ratio", "mix ratio")):
        priority_types.append("mixing_ratio")
    if any(w in q_l for w in ("coverage", "cover ", "sq ft", "sqft")):
        priority_types.append("coverage")
    if any(w in q_l for w in ("drying time", "dry time", "recoat")):
        priority_types.extend(["drying_time", "technical_specs"])
    if "temperature" in q_l:
        priority_types.extend(["technical_specs", "drying_time"])
    if "warranty" in q_l or "guarantee" in q_l:
        priority_types.append("warranty")
    try:
        from backend.app.kb.warranty_eligibility import query_asks_warranty_registration_minimum

        if query_asks_warranty_registration_minimum(user_query):
            priority_types.insert(0, "warranty")
    except Exception:
        pass
    if any(w in q_l for w in ("feature", "highlighted", "smoothness", "resistance")):
        priority_types.append("features")
    return priority_types


def _structured_fact_rows_to_lines(rows: List[Dict[str, Any]], *, user_query: str = "") -> List[str]:
    lines: List[str] = []
    seen: set[str] = set()
    try:
        rows = _collapse_warranty_duplicate_rows(rows, user_query)
    except Exception:
        pass

    priority_types = _structured_fact_priority_types(user_query)
    fact_order: List[str] = []
    for ft in priority_types:
        if ft not in fact_order:
            fact_order.append(ft)
    for fact_type in (
        "warranty",
        "coverage",
        "dilution",
        "mixing_ratio",
        "features",
        "technical_specs",
        "application",
        "drying_time",
        "shades",
        "bases",
    ):
        if fact_type not in fact_order:
            fact_order.append(fact_type)

    for r in rows[:12]:
        rj = r.get("row_json") or r
        if not isinstance(rj, dict):
            continue
        pname = rj.get("product_name") or r.get("product_name") or "Product"
        facts = rj.get("facts") if isinstance(rj.get("facts"), dict) else {}
        if not facts:
            continue
        fact_bits = []
        for fact_type in fact_order:
            if fact_type not in facts:
                continue
            label = fact_type.replace("_", " ").title()
            value_text = _format_structured_fact_value(facts[fact_type], user_query=user_query)
            if value_text.lower().startswith(label.lower() + ":"):
                fact_bits.append(value_text)
            else:
                fact_bits.append(f"{label}: {value_text}")
        if not fact_bits:
            continue
        line = f"- **{pname}**: " + " | ".join(fact_bits)
        if line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def _try_mcq_deterministic_answer(
    json_results: Dict[str, Any],
    user_query: str,
) -> Optional[Dict[str, Any]]:
    """MCQ-style training questions: NOT-a-feature, primer pairing, Style dilution."""
    try:
        from backend.app.kb.mcq_resolver import (
            try_comparison_feature_mcq_answer,
            try_comparison_feature_open_answer,
            try_competitor_mapping_mcq_answer,
            try_reverse_product_lookup_mcq_answer,
            try_structured_fact_mcq_answer,
            try_negative_feature_mcq_answer,
            try_primer_recommendation_answer,
            try_style_dilution_answer,
        )
    except Exception:
        return None

    style_rows = json_results.get("style_waterproofing_query") or []
    reverse_rows = json_results.get("reverse_feature_lookup_query") or []
    feat_rows = json_results.get("negative_feature_mcq_context") or []
    structured_rows = [
        r
        for k, rows in json_results.items()
        if (
            k.startswith("structured_facts_")
            or k in ("structured_facts_query", "eval_structured_facts_query")
        )
        and rows
        for r in rows
    ][:24]
    mapping_rows = (
        json_results.get("eval_competitor_mapping_query")
        or json_results.get("competitor_mapping_query")
        or []
    )
    if not feat_rows:
        feat_rows = [
            r
            for k, rows in json_results.items()
            if k.startswith("structured_facts_") and rows
            for r in rows
        ][:10]

    for resolver in (
        lambda: try_structured_fact_mcq_answer(user_query, structured_rows),
        lambda: try_comparison_feature_open_answer(user_query) or try_comparison_feature_mcq_answer(user_query),
        lambda: try_competitor_mapping_mcq_answer(user_query, mapping_rows),
        lambda: try_reverse_product_lookup_mcq_answer(user_query, reverse_rows),
        lambda: try_style_dilution_answer(user_query, style_rows),
        lambda: try_primer_recommendation_answer(user_query, style_rows),
        lambda: try_negative_feature_mcq_answer(user_query, feat_rows),
    ):
        text = resolver()
        if text:
            return {
                "response": text,
                "citations": [],
                "sections": [text],
                "incomplete": [],
            }
    return None


def _try_reverse_feature_lookup_answer(
    json_results: Dict[str, Any],
    user_query: str,
) -> Optional[Dict[str, Any]]:
    """Deterministic product name for 'which product …' feature questions."""
    ql = (user_query or "").lower()
    try:
        from backend.app.kb.mcq_resolver import parse_mcq_option_pairs

        if parse_mcq_option_pairs(user_query) and any(tok in ql for tok in MCQ_HINDI_OPTION_PICK_PHRASES):
            return None
    except Exception:
        pass
    rows = json_results.get("reverse_feature_lookup_query") or []
    if not rows:
        return None
    try:
        from backend.app.kb.json_store import is_reverse_product_lookup_query

        if not is_reverse_product_lookup_query(user_query or ""):
            return None
    except Exception:
        return None
    base_m = re.search(RE_BASE_SHADES_COUNT, (user_query or "").lower())
    if base_m:
        want_bases = int(base_m.group(1))
        top_src = (rows[0].get("row_json") or {}).get("source_row") or {}
        top_bases = top_src.get("bases") if isinstance(top_src, dict) else []
        if not (isinstance(top_bases, list) and len(top_bases) == want_bases):
            return None
    lines = _reverse_feature_lookup_rows_to_lines(rows)
    if not lines:
        return None
    top = rows[0]
    pname = (top.get("product_name") or (top.get("row_json") or {}).get("product_name") or "Product").strip()
    citations: List[str] = []
    for r in rows[:3]:
        citations.append(_cite_json(r))
    alts = [ln for ln in lines[1:4] if ln]
    body = f"**{pname}** best matches your question based on our structured product data."
    if lines[0]:
        body += "\n\n" + lines[0]
    if alts:
        body += "\n\nOther close matches:\n" + "\n".join(alts)
    return {
        "response": body,
        "citations": citations,
        "sections": [body],
        "incomplete": [],
    }


def _reverse_feature_lookup_rows_to_lines(rows: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    seen: set[str] = set()
    for r in rows[:10]:
        rj = r.get("row_json") or r
        if not isinstance(rj, dict):
            continue
        pname = rj.get("product_name") or r.get("product_name") or "Product"
        matched = rj.get("matched_features") or []
        src = rj.get("source_row") if isinstance(rj.get("source_row"), dict) else {}
        extra_feats = (src.get("features") or []) + (src.get("other_features") or [])
        feat_bits = [str(x) for x in matched[:4]]
        if not feat_bits and extra_feats:
            feat_bits = [str(x) for x in extra_feats[:4]]
        line = f"- **{pname}**"
        if feat_bits:
            line += ": " + "; ".join(feat_bits)
        if line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def _flipbook_acme_section_lines(rj0: Dict[str, Any], oname: str) -> List[str]:
    w = rj0.get("warranty") or {}
    wstr = _warranty_display_str(w) if isinstance(w, dict) else ""
    ofeats = rj0.get("features") or []
    oother = rj0.get("other_features") or []
    opos = (rj0.get("positioning") or "")[:320]
    bases = rj0.get("bases") or []
    sh_note = _flipbook_shade_note(rj0.get("shades"))
    spec_bits = _flipbook_spec_bits(rj0.get("specs"))
    lines = [
        f"### Acme Paints — {oname}",
        f"- Warranty: {wstr or '—'}",
        f"- Features: {'; '.join(ofeats[:16]) if ofeats else '—'}",
    ]
    if oother:
        lines.append(f"- Other: {'; '.join(str(x) for x in oother[:8])}")
    if bases:
        lines.append(f"- Bases: {', '.join(str(b) for b in bases[:10])}")
    if sh_note:
        lines.append(f"- Shades: {sh_note}")
    if spec_bits:
        lines.append(f"- Specs: {'; '.join(spec_bits)}")
    lines.append(f"- Positioning: {opos or '—'}")
    lines.append("")
    lines.append("### Competitors (flipbook — compare to Acme above)")
    return lines


def _flipbook_competitor_bullet_lines(competitors: Any) -> List[str]:
    out: List[str] = []
    for c in (competitors or [])[:8]:
        brand = (c.get("brand") or "").strip()
        pn = (c.get("product_name") or c.get("product_name_raw") or "").strip()
        cf = c.get("features") or []
        cw = c.get("warranty_years") or c.get("warranty")
        cwstr = _competitor_row_warranty_cwstr(cw)
        feat_line = "; ".join(str(x) for x in cf[:14]) if cf else "—"
        cw_prefix = f"{cwstr}. " if cwstr else ""
        out.append(f"- **{brand} — {pn}**: {cw_prefix}Features: {feat_line}")
    return out


def _flipbook_comparison_markdown(fr: Dict[str, Any]) -> str:
    """Full flipbook Acme vs competitors block for LLM (compare queries)."""
    rj0 = fr.get("row_json") or fr
    if not isinstance(rj0, dict):
        return ""
    oname = rj0.get("product_name") or fr.get("product_name") or "Acme product"
    lines = _flipbook_acme_section_lines(rj0, oname)
    lines.extend(_flipbook_competitor_bullet_lines(rj0.get("competitors")))
    return "FLIPBOOK COMPARISON (authoritative for Acme vs listed competitors):\n" + "\n".join(lines)


def _append_subcategory_lines(lines: List[str], subcats: Any, max_subcats_per_cat: int) -> None:
    n_sub = 0
    for sc in subcats or []:
        s = (str(sc) if sc is not None else "").strip()
        if not s or s in ("(None)", "None"):
            continue
        if n_sub >= max_subcats_per_cat:
            lines.append("  - _…further subcategories omitted_")
            break
        lines.append(f"  - {s}")
        n_sub += 1


def _append_category_block_lines(
    lines: List[str],
    cats: Any,
    *,
    max_categories_per_sb: int,
    max_subcats_per_cat: int,
) -> None:
    for c in (cats or [])[:max_categories_per_sb]:
        name = (c.get("name") or "—").strip()
        subcats = c.get("subcategories") or []
        lines.append(f"- **{name}**")
        _append_subcategory_lines(lines, subcats, max_subcats_per_cat)
        lines.append("")


def _catalog_hierarchy_markdown_for_llm(
    by_subbrand: Dict[str, Any],
    display_subbrands: List[str],
    *,
    max_categories_per_sb: int = 14,
    max_subcats_per_cat: int = 40,
) -> str:
    """Nested GFM sample for subbrand → category → subcategory (matches chat UI / SYSTEM_PROMPT hierarchy rules)."""
    lines = [
        "Catalog hierarchy (mirror this structure in your answer — ## subbrand, then `- **Category**`, then `  -` subcategory lines):",
        "",
    ]
    for sb in display_subbrands:
        data = by_subbrand.get(sb) or {}
        if not isinstance(data, dict):
            continue
        cats = data.get("categories") or []
        lines.append(f"## {sb}")
        if not cats:
            lines.append("- _(No categories in catalog for this subbrand)_")
            lines.append("")
            continue
        _append_category_block_lines(
            lines, cats, max_categories_per_sb=max_categories_per_sb, max_subcats_per_cat=max_subcats_per_cat
        )
    return "\n".join(lines).rstrip() + "\n"


def _flipbook_competitor_match_for_tokens(toks: List[str], comps: Any) -> Optional[Dict[str, Any]]:
    if not toks:
        return None
    for c in comps or []:
        blob = f"{c.get('brand') or ''} {c.get('product_name') or c.get('product_name_raw') or ''}".lower()
        if any(t in blob for t in toks):
            return c
    return None


def _flipbook_find_competitor_hit(pair: Tuple[str, str], onorm: str, comps: Any) -> Optional[Dict[str, Any]]:
    for side in (pair[0].strip(), pair[1].strip()):
        sl = side.lower()
        if not sl or len(sl) < 2:
            continue
        if sl in onorm or onorm in sl or any(w in onorm for w in sl.split() if len(w) >= 4):
            continue
        toks = [t for t in re.split(RE_NON_ALNUM, sl) if len(t) >= 3]
        hit = _flipbook_competitor_match_for_tokens(toks, comps)
        if hit:
            return hit
    return None


def _flipbook_compare_focus_instruction(user_query: str, rj0: Dict[str, Any]) -> str:
    """Tell LLM which competitor row matches user's 'compare X and Y' (e.g. Bison vs Super Bright)."""
    try:
        from backend.app.router import _extract_compare_pair, _normalize_compare_query
    except Exception:
        return ""
    pair = _extract_compare_pair(_normalize_compare_query(user_query or ""))
    if len(pair) != 2:
        return ""
    oname = (rj0.get("product_name") or "").strip()
    onorm = oname.lower()
    comps = rj0.get("competitors") or []
    hit = _flipbook_find_competitor_hit((pair[0], pair[1]), onorm, comps)
    if not hit:
        return ""
    bn = (hit.get("brand") or "").strip()
    pn = (hit.get("product_name") or hit.get("product_name_raw") or "").strip()
    cf = hit.get("features") or []
    feats = "; ".join(str(x) for x in cf[:10]) if cf else "(see flipbook line)"
    return (
        f"USER ASKED TO COMPARE **{oname}** (Acme Paints) vs **{bn} — {pn}** (competitor). "
        f"Use the flipbook competitor line for **{bn} {pn}**: features = {feats}. "
        "For the competitor column: put those features under Key features; use '—' or 'not in flipbook' only for warranty/shades/bases/coverage if that competitor line does not list them—do NOT leave cells blank or say 'not available' when features are given above."
    )


def _acme_label_from_mapping_row(rj: Dict[str, Any], r: Optional[Dict[str, Any]] = None) -> str:
    """Prefer catalog-resolved display name (json_store) over segment/category labels."""
    r = r or {}
    return (
        (rj.get("acme_paints_display_name") or "").strip()
        or (r.get("product_name") or "").strip()
        or (rj.get("acme_paints_product_name_raw") or "").strip()
        or (rj.get("acme_paints_sku_code") or "").strip()
        or (rj.get("segment_label") or "").strip()
    )


def _no_answer_fallback() -> str:
    """Message when no relevant context found; include Acme FLEX and website links when configured."""
    base = "Oops, it seems like I don't have information about that. Please reach out to your respective ASM / RTM / AT"
    flex = (_settings and getattr(_settings, "ACME_FLEX_URL", None) or "").strip()
    if flex:
        base += f" or head on to [Acme FLEX]({flex}) for more information."
    else:
        base += " or head on to Acme FLEX for more information."
    if _settings:
        acme = (getattr(_settings, "ACMEPAINTS_WEBSITE_URL", None) or "").strip()
        prime = (getattr(_settings, "PRIME_WEBSITE_URL", None) or "").strip()
        if acme and prime:
            base += f" You can also visit the [Acme Paints website]({acme}) and [Acme Paints Prime]({prime}) for product details and resources."
        elif acme:
            base += f" You can also visit the [Acme Paints website]({acme}) for product details and resources."
        elif prime:
            base += f" You can also visit [Acme Paints Prime]({prime}) for product details and resources."
    return base


def _parse_margin_percent(query: str) -> Optional[float]:
    """Extract margin % from short user queries; patterns use bounded whitespace to limit ReDoS surface (S5852)."""
    if not query:
        return None
    # Cap length so worst-case regex work stays bounded for untrusted input.
    q = query[:512]
    # Number as (int|float) alternation avoids nested \\d+(?:\\.\\d+)? backtracking.
    _ws = _RE_WS_GAP_24
    _num = r"(\d{1,12}\.\d{1,6}|\d{1,12})"
    m = re.search(rf"(?:dealer{_ws})?margin{_ws}(?:is{_ws})?{_num}{_ws}%", q, re.I)
    if m:
        return float(m.group(1))
    m = re.search(rf"{_num}{_ws}%{_ws}(?:dealer{_ws})?margin", q, re.I)
    if m:
        return float(m.group(1))
    return None


def _parse_currency_amount(query: str) -> Optional[float]:
    if not query:
        return None
    q = query[:4096]
    _s = _RE_WS_GAP_24
    _amt = r"([\d,]{1,24}\.[\d,]{1,12}|[\d,]{1,24})"
    patterns = (
        rf"(?:user{_s})?cost{_s}is{_s}(?:₹|rs\.?{_s})?{_amt}",
        rf"(?:dealer{_s})?(?:price|cost){_s}is{_s}(?:₹|rs\.?{_s})?{_amt}",
        rf"(?:₹|rs\.?{_s}){_amt}{_s}(?:\(|,|\?|$|and)",
    )
    for p in patterns:
        m = re.search(p, q, re.I)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def _margin_calc_target(query: str) -> str:
    q = (query or "").lower()
    if any(k in q for k in ("dpl", "dlp")):
        return "DPL"
    if "mrp" in q:
        return "MRP"
    # Default when ambiguous: user usually asks for MRP.
    return "MRP"


def _margin_cost_placeholder_x_message(query: str, ql: str) -> Optional[str]:
    """If query uses a literal X for user cost, return deterministic message."""
    sx = _RE_WS_GAP_24
    if not (
        re.search(rf"\b(?:user{sx})?cost{sx}is{sx}x\b", ql)
        or re.search(rf"\bcost{sx}[:=]{sx}x\b", ql)
    ):
        return None
    tgt = _margin_calc_target(query)
    return f"Can't calculate {tgt} from this query (user cost is **X**, not a number)."


def _margin_mrp_math_section(query: str) -> Optional[str]:
    """Deterministic margin ↔ MRP math when user gives % margin and a rupee amount."""
    if not query:
        return None
    ql = query.lower()[:4096]
    if not any(k in ql for k in ("margin", "mrp", "dpl", "dealer")):
        return None
    margin = _parse_margin_percent(query)
    amount = _parse_currency_amount(query)
    if margin is None or margin <= 0 or margin >= 100:
        return None
    # If user uses a placeholder like "cost is X", we cannot compute a number.
    # Return a deterministic "not possible" message and avoid dumping pricing tables.
    if amount is None:
        return _margin_cost_placeholder_x_message(query, ql)
    if amount <= 0:
        return None
    # Interpretation: dealer/user cost = DPL; margin% is share of MRP retained as margin → DPL = MRP×(1−p/100), MRP = DPL/(1−p/100)
    factor = 1.0 - (margin / 100.0)
    if factor <= 0:
        return None
    mrp_from_cost = amount / factor
    dpl_from_mrp = amount * factor
    lines = [
        "Dealer margin / MRP calculation (deterministic — use these numbers in your answer; do not recompute differently):",
        f"- Assumption: **{margin:g}%** is the dealer margin as a percentage of **MRP**, and the given rupee figure is the **dealer/user cost (DPL)** when you are asked for MRP.",
        f"- **MRP** = dealer cost ÷ (1 − margin/100) = {amount:g} ÷ {factor:.4f} ≈ **₹{mrp_from_cost:,.2f}**.",
        f"- If instead the given **{amount:g}** were **MRP** and you need dealer cost: **DPL** = MRP × (1 − margin/100) ≈ **₹{dpl_from_mrp:,.2f}**.",
        "- State clearly which interpretation you used if the question is ambiguous.",
    ]
    return "\n".join(lines)


def _shade_card_resource_section(query: str) -> Optional[str]:
    """User-facing pointers when users ask for soft/digital shade cards (no LLM-stage instructions)."""
    if not query:
        return None
    ql = query.lower()
    if not any(p in ql for p in ("shade card", "shade cards", "colour card", "color card", "shade chart", "colour chart", "color chart")):
        return None
    if not any(p in ql for p in ("soft copy", "digital", "download", "pdf", "e-shade", "eshade", "online", "email", "get a")):
        return None
    if not _settings:
        return None
    acme = (getattr(_settings, "ACME_SHADES_TOOLS_URL", None) or "").strip() or (getattr(_settings, "ACMEPAINTS_WEBSITE_URL", None) or "").strip()
    flex = (getattr(_settings, "ACME_FLEX_URL", None) or "").strip()
    lines = [
        "For **digital / soft-copy shade resources**, use these official entry points:",
    ]
    if acme:
        lines.append(f"- [Acme Paints — shades & colour tools]({acme})")
    if flex:
        lines.append(f"- [Acme FLEX — dealer / partner tools & assets]({flex}) (<{flex}>)")
    if len(lines) < 2:
        return None
    lines.append(
        "If anything in the retrieved context describes downloads or shade tools, mention it briefly in plain language; "
        "otherwise the links above are the right places to get shade cards."
    )
    return "\n".join(lines)


# Human-friendly labels for RAG citations (layman-readable; not raw file names)
# Only show citations from first MAX_RAG_CITATIONS chunks; dedupe by document
MAX_RAG_CITATIONS = 8
MAX_JSON_CITATIONS_PER_DATASET = 1
_DOC_TYPE_LABELS = {
    "warranty": "Warranty document",
    "pis": "Product Information Sheet",
    "brochure": "Product Brochure",
    "flipbook": "Competitor comparison",
    "flipbook_competitor": "Competitor comparison",
    "pricing": "Pricing list",
    "tds": "Technical data sheet",
    "msds": "Safety data sheet",
    "certification": "Certification document",
    "reward_summary_comparison": "Rewards summary",
    "schemes_rewards_program": "Rewards program",
    "heroes_reward": "Heroes Reward program",
    "shades_bases_comparison": "Shades & bases",
    "competition_mapping": "Competitor mapping",
    "brochure_waterproofing": "Waterproofing Brochure",
    "brochure_prime": "Prime Brochure",
    "brochure_product": "Product Brochure",
}


def _reward_scalar_present(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip().lower()
    return s not in ("", "none", "na", "n/a")


def _reward_row_json_dict(r: Dict[str, Any]) -> Dict[str, Any]:
    rj = r.get("row_json")
    return rj if isinstance(rj, dict) else (r if isinstance(r, dict) else {})


def _reward_pack_label(rj: Dict[str, Any]) -> str:
    acme = rj.get("acme_product") if isinstance(rj.get("acme_product"), dict) else {}
    vol = (rj.get("pack_size_raw") or rj.get("pack_label") or rj.get("ltr_kg") or "").strip()
    if not vol and acme.get("pack_size") is not None:
        vol = f"{acme.get('pack_size')} {acme.get('pack_uom') or 'LTR'}".strip()
    return vol


def _reward_fields_from_row(r: Dict[str, Any], rj: Dict[str, Any]) -> tuple[str, str, Any, Any, Any]:
    acme = rj.get("acme_product") if isinstance(rj.get("acme_product"), dict) else {}
    name = (r.get("product_name") or "").strip()
    if not name:
        name = (
            rj.get("product_name_raw")
            or rj.get("product_name")
            or rj.get("name_raw")
            or acme.get("product_name")
            or ""
        ).strip()
    token = (
        rj.get("token")
        or rj.get("token_raw")
        or acme.get("token")
        or rj.get("points_awarded")
        or rj.get("points_awarded_raw")
    )
    contractor = (
        rj.get("contractor")
        or rj.get("contractor_raw")
        or rj.get("base_benefit")
        or acme.get("base_benefit")
    )
    total = (
        rj.get("total")
        or rj.get("total_raw")
        or rj.get("total_reward")
        or acme.get("total_reward")
    )
    return name, _reward_pack_label(rj), token, contractor, total


def _format_reward_bullet(
    name: str,
    pack: str,
    token: Any,
    contractor: Any,
    total: Any,
    *,
    competitors_list: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    if not _reward_scalar_present(token) and not _reward_scalar_present(contractor) and not _reward_scalar_present(total):
        return None
    pack_part = f" ({pack})" if pack else ""
    bits: List[str] = []
    if _reward_scalar_present(contractor):
        bits.append(f"Base benefit {contractor}")
    if _reward_scalar_present(token):
        bits.append(f"Token {token}")
    if _reward_scalar_present(total):
        bits.append(f"Total {total}")
    line = f"{name}{pack_part}: " + ", ".join(bits)
    if competitors_list:
        comp_parts = []
        for c in competitors_list[:2]:
            if not isinstance(c, dict):
                continue
            brand = (c.get("brand") or "").strip()
            cname = (c.get("product_name") or c.get("product_name_raw") or "").strip()
            ct = c.get("total_reward") if c.get("total_reward") is not None else c.get("total")
            if brand and _reward_scalar_present(ct):
                comp_parts.append(f"{brand} {cname or 'equivalent'} (total {ct})".strip())
        if comp_parts:
            line += " | vs " + "; ".join(comp_parts)
    return line


def _heroes_reward_cell_line(name: str, cell: Dict[str, Any], tier: str) -> Optional[str]:
    pack = (cell.get("pack_label") or "").strip()
    token_rs = cell.get("token_rs")
    token_pts = cell.get("token_pts")
    if token_rs is None and token_pts is None:
        return None
    pack_short = pack.split("(")[0].strip() if pack else ""
    bits = []
    if token_rs is not None:
        bits.append(f"₹{token_rs:g}" if isinstance(token_rs, (int, float)) else str(token_rs))
    if token_pts is not None:
        bits.append(f"{token_pts:g} pts" if isinstance(token_pts, (int, float)) else f"{token_pts} pts")
    if not bits:
        return None
    tier_part = f" [{tier}]" if tier else ""
    return f"{name} ({pack_short}): " + ", ".join(bits) + tier_part


def _reward_table_cell(val: Any) -> str:
    """Markdown table cell; em dash when value missing."""
    if not _reward_scalar_present(val):
        return "—"
    if isinstance(val, float) and val == int(val):
        return str(int(val))
    return str(val).strip().replace("|", "\\|")


def _reward_rows_to_markdown_table(rows: List[Dict[str, Any]]) -> Optional[str]:
    """Markdown table for reward_summary rows (Acme + competitor lines). None if only heroes tier cells."""
    data_rows: List[List[str]] = []
    seen: set[tuple[str, ...]] = set()
    has_summary = any(r.get("dataset") == "reward_summary_comparison" for r in rows)
    ordered = sorted(
        rows,
        key=lambda r: (0 if r.get("dataset") == "reward_summary_comparison" else 1, r.get("row_index") or 0),
    )
    for r in ordered:
        ds = r.get("dataset") or ""
        if has_summary and ds == "heroes_reward":
            continue
        rj = _reward_row_json_dict(r)
        if ds == "heroes_reward" and rj.get("reward_cells"):
            return None
        name, pack, token, contractor, total = _reward_fields_from_row(r, rj)
        if not _reward_scalar_present(token) and not _reward_scalar_present(contractor) and not _reward_scalar_present(total):
            continue
        acme_row = [
            "Acme Paints",
            name or "Product",
            pack or "—",
            _reward_table_cell(contractor),
            _reward_table_cell(token),
            _reward_table_cell(total),
        ]
        sig = tuple(acme_row)
        if sig not in seen:
            seen.add(sig)
            data_rows.append(acme_row)
        competitors_list = rj.get("competitors_list") if isinstance(rj.get("competitors_list"), list) else None
        _append_competitor_reward_rows(competitors_list, seen=seen, data_rows=data_rows)
    if not data_rows:
        return None
    header = "| Brand | Product | Pack | Base benefit | Token | Total |"
    sep = "| --- | --- | --- | --- | --- | --- |"
    body = "\n".join("| " + " | ".join(cells) + " |" for cells in data_rows)
    return "\n".join([header, sep, body])


def _reward_rows_to_bullets(rows: List[Dict[str, Any]]) -> List[str]:
    """Turn JSON reward rows into deduped bullet lines (summary sheet preferred over heroes)."""
    lines: List[str] = []
    seen: set[str] = set()
    has_summary = any(r.get("dataset") == "reward_summary_comparison" for r in rows)
    ordered = sorted(
        rows,
        key=lambda r: (0 if r.get("dataset") == "reward_summary_comparison" else 1, r.get("row_index") or 0),
    )
    for r in ordered:
        ds = r.get("dataset") or ""
        if has_summary and ds == "heroes_reward":
            continue
        rj = _reward_row_json_dict(r)
        name, pack, token, contractor, total = _reward_fields_from_row(r, rj)
        if ds == "heroes_reward" and rj.get("reward_cells"):
            tier = (rj.get("tier_label_raw") or "").strip()
            for cell in rj.get("reward_cells") or []:
                if not isinstance(cell, dict):
                    continue
                line = _heroes_reward_cell_line(name or "Product", cell, tier)
                if line and line not in seen:
                    seen.add(line)
                    lines.append(line)
            continue
        line = _format_reward_bullet(
            name or "Product",
            pack,
            token,
            contractor,
            total,
            competitors_list=rj.get("competitors_list") if isinstance(rj.get("competitors_list"), list) else None,
        )
        if line and line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def _strip_extension(name: str) -> str:
    """Return doc/file name without extension (e.g. .pdf, .json)."""
    if not name:
        return name
    nl = name.lower()
    for ext in _STRIP_FILE_EXTENSIONS:
        if nl.endswith(ext):
            return name[: -len(ext)]
    return name


def _rag_has_file_extension(file_name: str) -> bool:
    fnl = file_name.lower()
    return "." in file_name and any(fnl.endswith(ext) for ext in _RAG_HAS_EXT_SUFFIXES)


def _rag_title_heuristic(file_name: str) -> bool:
    """True when file_name reads like a prose title rather than a filename stem."""
    if not file_name:
        return False
    return (
        len(file_name) > 40
        or (" " in file_name and file_name.count(" ") >= 3)
        or "+" in file_name
        or ("Report" in file_name or "Terms" in file_name or "Deck" in file_name)
    )


def _rag_short_stem_ok(file_name: str) -> bool:
    return bool(file_name) and len(file_name) < 50 and (" " not in file_name or "_" in file_name)


def _rag_hint_extension_for_doc_type(base: str, doc_type: str) -> str:
    if base.endswith(_TABULAR_DOC_EXTS):
        return base
    dtl = (doc_type or "").lower()
    jsonish = dtl in ("pis", "brochure", "warranty", "flipbook") or any(
        x in dtl for x in ("brochure", "comparison", "reward", "scheme")
    )
    if jsonish:
        return f"{base}{_JSON_EXT}"
    if dtl in ("tds", "msds", "certification"):
        return f"{base}{_PDF_EXT}"
    return base


def _rag_source_display(chunk: Any) -> str:
    """Return the source file/doc name without extension so the user can identify the doc."""
    file_name = (getattr(chunk, "file_name", None) or "").strip()
    payload = getattr(chunk, "payload", None) or {}
    document_id = (payload.get("document_id") or getattr(chunk, "document_id", None) or "").strip()

    has_extension = _rag_has_file_extension(file_name)
    title_like = _rag_title_heuristic(file_name)
    short_stem = _rag_short_stem_ok(file_name)
    if (has_extension or (short_stem and not title_like)) and file_name:
        base = file_name
    elif document_id:
        doc_type = (getattr(chunk, "document_type", None) or payload.get("document_type") or "").lower()
        base = _rag_hint_extension_for_doc_type(document_id, doc_type)
    else:
        base = file_name or "Document"

    return _strip_extension(base)


def _rag_citation_label(chunk: Any) -> str:
    """Return a short label for deduping; actual citation text is built in _cite_rag."""
    return _rag_source_display(chunk)


def _cite_rag(chunk: Any) -> str:
    """Return a single citation: source file (so user can open the doc) + page number."""
    source = _rag_source_display(chunk)
    page_start = getattr(chunk, "page_start", None) or getattr(chunk, "page_number", None)
    page_end = getattr(chunk, "page_end", None) or page_start
    if page_start is not None and page_end is not None and int(page_start) > 0:
        return f"{source}, page {page_start}" if page_start == page_end else f"{source}, pages {page_start}–{page_end}"
    return source


def _cite_try_int_page(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _cite_rag_collect_pages(chunks: List[Any]) -> set[int]:
    pages: set[int] = set()
    for c in chunks:
        ps = getattr(c, "page_start", None) or getattr(c, "page_number", None)
        pe = getattr(c, "page_end", None) or ps
        ip = _cite_try_int_page(ps)
        if ip is not None:
            pages.add(ip)
        if pe is not None and pe != ps:
            ie = _cite_try_int_page(pe)
            if ie is not None:
                pages.add(ie)
    return pages


def _cite_rag_range(chunks: List[Any]) -> str:
    """Return one citation for a set of chunks from the same doc: source + page range (e.g. pages 1–5)."""
    if not chunks:
        return "Unknown"
    first = chunks[0]
    source = _rag_source_display(first)
    pages = _cite_rag_collect_pages(chunks)
    if not pages:
        return source
    min_p, max_p = min(pages), max(pages)
    if min_p == max_p:
        return f"{source}, page {min_p}"
    return f"{source}, pages {min_p}–{max_p}"


def _cite_json(row: Dict[str, Any]) -> str:
    """Return only the doc/source name without extension (no RAG/JSON prefix, no page/section)."""
    ds = (row.get("dataset") or "json").strip()
    return _strip_extension(ds) or ds


def _product_label_from_key(key: str, id_to_name: Dict[str, str]) -> str:
    """From result key like pricing_910110 or competitor_mapping_910110 return display label for verification."""
    parts = key.split("_")
    if len(parts) >= 2:
        pid = parts[-1]
        return id_to_name.get(pid) or f"id {pid}"
    return key


def _pricing_bucket_allowed_for_query(user_query: str, label: str) -> bool:
    """Filter pricing buckets so variants don't override an explicit user ask."""
    q = (user_query or "").lower()
    lab = (label or "").lower()
    # Ever Clear vs Ever Clear Matte: if user didn't ask matte/matt, don't show matte.
    if "ever clear" in q and ("matte" not in q and "matt" not in q):
        if "matte" in lab or re.search(r"\bmatt\b", lab):
            return False
    # Ever Wash vs Ever Wash Shine: if user didn't ask shine, don't show shine.
    if ("ever wash" in q or "everwash" in q) and ("shine" not in q):
        if "shine" in lab:
            return False
    return True


def _inr_from_mrp_field(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _inr_from_mrp_raw(raw: Any) -> Optional[int]:
    if raw in (None, ""):
        return None
    try:
        return int(float(str(raw).replace(",", "")))
    except (TypeError, ValueError):
        return None


def _price_cell_inr(pc: Dict[str, Any]) -> Optional[int]:
    """Integer rupee from a DPL/MRP price cell."""
    got = _inr_from_mrp_field(pc.get("mrp_inr"))
    if got is not None:
        return got
    return _inr_from_mrp_raw(pc.get("mrp_raw"))


_VOL_ML = frozenset(("ml", "milliliter", "millilitre", "milliliters", "millilitres"))
_VOL_L = frozenset(("l", "ltr", "litre", "liter", "litres", "liters"))


def _format_ml_volume(n: float) -> Optional[str]:
    if n <= 0:
        return None
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n))}ML"
    return f"{n:g}ML".upper()


def _format_l_or_kg_volume(n: float, suffix: str) -> Optional[str]:
    if n <= 0:
        return None
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n))}{suffix}"
    s = f"{n:.3f}".rstrip("0").rstrip(".")
    return f"{s}{suffix}"


def _volume_token_to_pack_label_norm(num_s: str, unit_s: str) -> Optional[str]:
    """Map a numeric volume from the user query to pricing JSON pack_label_norm (e.g. 200+ml -> 200ML, 3.6+l -> 3.6L)."""
    try:
        n = float(num_s)
    except (TypeError, ValueError):
        return None
    u = (unit_s or "").lower()
    if u in _VOL_ML:
        return _format_ml_volume(n)
    if u in _VOL_L:
        return _format_l_or_kg_volume(n, "L")
    if u == "kg":
        return _format_l_or_kg_volume(n, "KG")
    return None


def _pack_sort_key(label_norm: str) -> int:
    """Sort packs left-to-right: ml first ascending, then litres/kg by volume."""
    s = (label_norm or "").strip().upper()
    m = re.match(r"^(\d{1,12}\.\d{1,6}|\d{1,12})\s{0,20}(ML|L|KG)$", s)
    if not m:
        return 999999999
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "ML":
        return int(val)
    return int(val * 1000) + 2000000


def _parse_requested_pack_norms_from_query(query: str) -> List[str]:
    """Detect user-requested packs (200ML, 1L, 10L, 20KG, …) aligned to pricing JSON pack_label_norm."""
    q = (query or "").lower()[:4096]
    if not q.strip():
        return []
    seen: set = set()
    out: List[str] = []

    def add(norm: Optional[str]) -> None:
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)

    patterns = [
        (r"\b10\s{0,12}(?:l|ltr|litre|liter|litres|liters)\b", "10L"),
        (r"\b20\s{0,12}(?:l|ltr|litre|liter|litres|liters)\b", "20L"),
        (r"\btwenty\s{1,12}(?:l|ltr|litre|liter|litres|liters)\b", "20L"),
        (r"\bten\s{1,12}(?:l|ltr|litre|liter|litres|liters)\b", "10L"),
    ]
    for pat, norm in patterns:
        if re.search(pat, q):
            add(norm)
    _gap = r".{0,200}?"
    if re.search(rf"\b10\b{_gap}\b20\b{_gap}\b(?:litre|liter|ltr)\b", q) or re.search(
        rf"\b20\b{_gap}\b10\b{_gap}\b(?:litre|liter|ltr)\b", q
    ):
        add("10L")
        add("20L")
    # Keep regex simple (Sonar): consolidate numeric alternation into optional decimal.
    vol_pat = r"\b(\d{1,12}(?:\.\d{1,6})?)\s{0,20}(ml|milliliters?|millilitres?|l|ltr|litres?|liters?|kg)\b"
    for m in re.finditer(vol_pat, q, re.I):
        add(_volume_token_to_pack_label_norm(m.group(1), m.group(2)))
    return sorted(out, key=_pack_sort_key)


def _pricing_table_rows_sorted(tbl_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        tbl_rows,
        key=lambda tr: ((tr.get("product_name") or "").lower(), (tr.get("row_label") or "").lower()),
    )


def _pricing_query_needs_clarification(user_query: str, pricing_keys: List[str], products: List[Any]) -> bool:
    """True when pricing query is too underspecified and would dump many tables."""
    q = (user_query or "").lower()
    if not q.strip():
        return False
    # If the user asked for explicit pack sizes or "1L/4L/10L" etc., they likely want a table.
    if _parse_requested_pack_norms_from_query(user_query):
        return False
    # If query clearly specifies a specific product line, allow.
    if any(x in q for x in ("ever clear", "everwash", "ever wash", "ever stay", "neo star", "neo floor", "sparkle", "pro white", "perfect choice")):
        return False
    # Generic "price of calista ever" / "price of ever" style: too broad.
    if ("calista" in q and "ever" in q) or q.strip().endswith("calista ever") or "price of calista ever" in q:
        return True
    # Many pricing buckets returned (multiple products / variants) with no disambiguation.
    if len([k for k in pricing_keys if k.startswith("pricing_")]) >= 3:
        # If router resolved many products, it's probably an over-expansion.
        if len(products or []) >= 3:
            return True
    return False


def _row_has_price_for_packs(by_pack: Dict[str, Dict[str, Any]], pack_norms: List[str]) -> bool:
    for pk in pack_norms:
        pc = by_pack.get(pk)
        if pc is None or _price_cell_inr(pc) is None:
            return False
    return True


def _price_cells_by_pack(cells: Any) -> Dict[str, Dict[str, Any]]:
    by_pack: Dict[str, Dict[str, Any]] = {}
    for pc in cells or []:
        k = (pc.get("pack_label_norm") or pc.get("pack_label") or "").strip()
        if k:
            by_pack[k] = pc
    return by_pack


def _pack_focus_other_pack_strings(cells: Any, focus_set: set[str], availability_only: bool) -> List[str]:
    others: List[str] = []
    for pc in cells or []:
        k = (pc.get("pack_label_norm") or pc.get("pack_label") or "").strip()
        if not k or k in focus_set:
            continue
        v = _price_cell_inr(pc)
        if v is None:
            continue
        if availability_only:
            others.append(k)
        else:
            others.append(f"{k} ₹{v}")
    return others


def _md_pack_row_display_cells(by_pack: Dict[str, Dict[str, Any]], pack_norms: List[str], availability_only: bool) -> List[str]:
    if availability_only:
        return ["Yes" for _ in pack_norms]
    return [f"₹{_price_cell_inr(by_pack[pk])}" for pk in pack_norms]


def _md_pack_supplemental_lines(
    title: str,
    others: List[str],
    pack_norms: List[str],
    availability_only: bool,
) -> str:
    t = title[:72]
    if availability_only:
        sup_line = ", ".join(others)
        return f"- **{t}**: also listed for packs **{sup_line}** — **not** listed for {', '.join(pack_norms)}."
    return (
        f"- **{t}**: "
        + "; ".join(others)
        + f" — **no** DPL row for {', '.join(pack_norms)}; use only these pack labels."
    )


def _markdown_pack_focus_table(
    tbl_rows: List[Dict[str, Any]],
    pack_norms: List[str],
    *,
    availability_only: bool = False,
) -> Tuple[str, str]:
    """Table with only shades that have **every** requested pack priced; no 'not listed' rows.

    Returns (main_markdown, supplemental_markdown). Supplemental lists other shades that have DPL data
    but not the requested packs, with correct pack labels only (e.g. 9L / 18L).
    """
    if not pack_norms:
        return "", ""
    focus_set = set(pack_norms)
    included_lines: List[str] = []
    supplemental: List[str] = []
    for tr in tbl_rows:
        title = (tr.get("row_label") or "").strip() or "—"
        cells = tr.get("price_cells") or []
        by_pack = _price_cells_by_pack(cells)
        others = _pack_focus_other_pack_strings(cells, focus_set, availability_only)
        if _row_has_price_for_packs(by_pack, pack_norms):
            disp = _md_pack_row_display_cells(by_pack, pack_norms, availability_only)
            included_lines.append("| " + title[:72] + " | " + " | ".join(disp) + " |")
        elif others:
            supplemental.append(_md_pack_supplemental_lines(title, others, pack_norms, availability_only))

    if not included_lines:
        main = ""
    else:
        headers = "| Variant / shade | " + " | ".join(pack_norms) + " |"
        sep = "| --- |" + " --- |" * len(pack_norms)
        main = "\n".join([headers, sep] + included_lines)

    sup = ""
    if supplemental:
        if availability_only:
            sup = (
                "Other rows in the same official list (other pack columns populated — **do not** treat as the requested packs):\n"
                + "\n".join(supplemental[:40])
            )
        else:
            sup = (
                f"Other shades in the same price list (priced for other pack sizes only — **do not** map these to "
                f"{', '.join(pack_norms)}):\n"
                + "\n".join(supplemental[:40])
            )
    return main, sup


def _append_competitor_reward_rows(
    competitors_list: Any,
    *,
    seen: set[tuple[str, ...]],
    data_rows: List[List[str]],
) -> None:
    for c in (competitors_list or [])[:6]:
        if not isinstance(c, dict):
            continue
        brand = (c.get("brand") or "Competitor").strip()
        cname = (c.get("product_name") or c.get("product_name_raw") or "").strip() or "—"
        ct = c.get("total_reward") if c.get("total_reward") is not None else c.get("total")
        cb = c.get("base_benefit") if c.get("base_benefit") is not None else c.get("contractor")
        ctoken = c.get("token")
        if not _reward_scalar_present(ct) and not _reward_scalar_present(cb) and not _reward_scalar_present(ctoken):
            continue
        comp_row = [
            brand,
            cname,
            "—",
            _reward_table_cell(cb),
            _reward_table_cell(ctoken),
            _reward_table_cell(ct),
        ]
        csig = tuple(comp_row)
        if csig not in seen:
            seen.add(csig)
            data_rows.append(comp_row)


def _compose_deterministic_short_circuits(
    resolved: Dict[str, Any],
    *,
    intents: List[str],
    products: List[Any],
    json_results: Dict[str, Any],
    rag_chunks: List[Any],
    hierarchy_data: Any,
    user_query_for_compare: str,
    user_query_l: str,
) -> Optional[Dict[str, Any]]:
    if intents == ["GREETING"] and not json_results and not rag_chunks and not hierarchy_data:
        return {
            "response": "Hi! How can I help you with Acme Paints products today?",
            "citations": [],
            "sections": [],
            "incomplete": [],
        }
    if intents == ["IDENTITY"]:
        return {
            "response": "I'm your Acme Paints assistant. I can help with product information, pricing, warranty, competitor comparison, rewards, shades & bases, and more. What would you like to know?",
            "citations": [],
            "sections": [],
            "incomplete": [],
        }
    if intents == ["DOCUMENT_PORTAL"]:
        try:
            from backend.app.query_signals import format_official_document_portal_response

            kind = str(resolved.get("document_portal_kind") or "both")
            body = format_official_document_portal_response(kind)
        except Exception:
            body = (
                "You can find official Acme Paints documents on our website: "
                "https://api.example.com/architects-and-interior-designers/tools-and-resources/product-information-sheet "
                "and https://api.example.com/warranty"
            )
        return {
            "response": body,
            "citations": [],
            "sections": [body],
            "incomplete": [],
        }
    if intents == ["OUT_OF_SCOPE"]:
        return {
            "response": _no_answer_fallback(),
            "citations": [],
            "sections": [],
            "incomplete": [],
        }

    mcq_answer = _try_mcq_deterministic_answer(json_results, user_query_for_compare)
    if mcq_answer:
        return mcq_answer

    try:
        from backend.app.kb.eval_query_resolver import try_eval_query_answer, try_open_competitor_answer

        if "COMPETITOR_COMPARISON" in intents:
            comp_early = try_open_competitor_answer(user_query_for_compare, json_results)
            if comp_early:
                return {
                    "response": comp_early,
                    "citations": [],
                    "sections": [comp_early],
                    "incomplete": [],
                }
    except Exception:
        pass

    try:
        from backend.app.kb.eval_query_resolver import try_eval_query_answer

        eval_answer = try_eval_query_answer(user_query_for_compare, json_results)
        if eval_answer:
            return eval_answer
    except Exception:
        pass

    try:
        from backend.app.kb.collection_shade_master import (
            extract_shade_name_from_query,
            user_asks_for_shade_list,
            user_asks_for_shade_overview,
        )
        from backend.app.kb.mcq_resolver import try_direct_structured_fact_answer

        has_shade_lookup = any(
            k.startswith("shade_lookup_")
            and isinstance(v, dict)
            and v.get("found")
            for k, v in json_results.items()
        )
        specific_shade_q = bool(extract_shade_name_from_query(user_query_for_compare or ""))
        shade_list_q = user_asks_for_shade_list(user_query_for_compare or "")
        shade_overview_q = user_asks_for_shade_overview(user_query_for_compare or "")
        uql = (user_query_for_compare or "").lower()
        dual_bases_q = "how many" in uql and "base" in uql and "respect" in uql
        skip_structured_shortcut = (
            "SHADES_BASES" in intents
            and (has_shade_lookup or specific_shade_q or shade_list_q or shade_overview_q)
            and not dual_bases_q
        )
        structured_rows = [
            r
            for k, rows in json_results.items()
            if (
                k.startswith("structured_facts_")
                or k in ("structured_facts_query", "eval_structured_facts_query")
            )
            and rows
            for r in rows
        ][:24]
        direct = None
        if not skip_structured_shortcut:
            direct = (
                None
                if "PITCH" in intents
                else try_direct_structured_fact_answer(user_query_for_compare, structured_rows)
            )
        if direct:
            return {
                "response": direct,
                "citations": [],
                "sections": [direct],
                "incomplete": [],
            }
    except Exception:
        pass

    try:
        from backend.app.kb.json_store import try_reverse_taxonomy_answer

        tax = try_reverse_taxonomy_answer(user_query_for_compare)
        if tax:
            body = f"{tax['answer']} best matches your question based on our structured product data."
            if tax.get("detail"):
                body += f"\n\n{tax['detail']}"
            return {
                "response": body,
                "citations": [],
                "sections": [body],
                "incomplete": [],
            }
    except Exception:
        pass

    reverse_answer = _try_reverse_feature_lookup_answer(json_results, user_query_for_compare)
    if reverse_answer:
        return reverse_answer

    if resolved.get("category_product_clarification"):
        json_results = resolved.get("json_results") or {}
        has_shade_json = any(
            (k.startswith("collection_shades_") or k.startswith("shade_lookup_"))
            and isinstance(v, dict)
            and v.get("found")
            for k, v in json_results.items()
        )
        if not (has_shade_json and "SHADES_BASES" in intents):
            try:
                from backend.app.query_signals import format_category_product_clarification_response

                crit = resolved.get("category_product_criteria") or {}
                body = format_category_product_clarification_response(user_query_for_compare or "", crit)
                return {
                    "response": body,
                    "citations": ["product_catalog"],
                    "sections": [],
                    "incomplete": [],
                }
            except Exception:
                pass

    if intents == ["VAGUE_RECOMMENDATION"]:
        return {
            "response": "I’d be happy to help you choose. To give you a useful recommendation, could you narrow it down a bit?\n\n**Which type are you looking for?**\n- **Interior paint** (e.g. economy or premium emulsions)\n- **Exterior paint** (e.g. wall & roof)\n- **Waterproofing** (e.g. Total 2K Flex, Crack Master)\n- **Primer** (e.g. One Epoxy 1K, Salt Seal, Calista Perfect Choice)\n\nOr tell me **two specific products** you want to compare (e.g. “Style vs Calista”), and I’ll compare them for you.",
            "citations": [],
            "sections": [],
            "incomplete": [],
        }

    if intents == ["GENERAL_CLARIFICATION"]:
        try:
            from backend.app.query_signals import format_general_topic_clarification_response

            payload = resolved.get("general_topic_clarification") or {}
            body = format_general_topic_clarification_response(payload)
        except Exception:
            body = (
                "Your question is quite broad. Could you rephrase it with the exact **product name** "
                "or **application** (interior wall, exterior, wood, metal) so I can give you a precise answer?"
            )
        return {
            "response": body,
            "citations": ["product_catalog"],
            "sections": [],
            "incomplete": [],
        }

    competitor_style_q = any(tok in user_query_l for tok in COMPETITOR_STYLE_QUERY_PHRASES)
    if (
        resolved.get("product_not_found")
        and not products
        and not hierarchy_data
        and not json_results.get("reverse_feature_lookup_query")
        and not competitor_style_q
    ):
        sugg = [str(s).strip() for s in (resolved.get("product_not_found_suggestions") or []) if str(s).strip()]
        if sugg:
            bullets = "\n".join(f"- {s}" for s in sugg[:5])
            return {
                "response": (
                    "This product is not available in our current knowledge base.\n\n"
                    "Did you mean one of these products?\n\n"
                    f"{bullets}"
                ),
                "citations": ["product_catalog"],
                "sections": [],
                "incomplete": [],
            }
        return {
            "response": "That product isn't in our Acme Paints catalog. Please check the name or ask about another product.",
            "citations": [],
            "sections": [],
            "incomplete": [],
        }
    return None


def _compose_pm_similar_early_response(
    pm_sim_early: List[Dict[str, Any]],
    user_query_l: str,
) -> Optional[Dict[str, Any]]:
    skip_pm_sim = (
        "warranty" in user_query_l
        and any(w in user_query_l for w in ("dream effect", "one dream", "choose the correct warranty"))
    ) or any(w in user_query_l for w in SKIP_PM_SIMILARITY_PHRASES)
    if skip_pm_sim or not pm_sim_early:
        return None
    if not any(
        k in user_query_l
        for k in (
            "similar",
            "equivalent",
            "alternative",
            "out of stock",
            "oos",
            "replacement",
            "replace with",
            "what should i pitch",
            "what to pitch",
            "other subbrand",
            "other subbrands",
            "different subbrand",
            "same substrate",
            "same productgrp",
            "same product group",
        )
    ):
        return None
    blocks: List[str] = [
        "## Rough Similar Products",
        "",
        "These are product-master based matches using **same substrate** and **same product group** (category/subcategory used as secondary fit).",
    ]
    for blk in pm_sim_early[:6]:
        anchor = blk.get("anchor") or {}
        cands = blk.get("candidates") or []
        if not cands:
            continue
        an_name = (anchor.get("product_name") or anchor.get("baseproduct_id") or "anchor product").strip()
        an_bits = ", ".join(
            [
                x
                for x in [
                    anchor.get("subbrand"),
                    anchor.get("category"),
                    anchor.get("subcategory"),
                    anchor.get("substrate"),
                    anchor.get("product_group"),
                ]
                if x
            ]
        )
        blocks.extend(["", f"### {an_name}" + (f" ({an_bits})" if an_bits else ""), ""])
        for c in cands[:10]:
            nm = (c.get("product_name") or c.get("baseproduct_id") or "").strip()
            if not nm:
                continue
            reason = ", ".join(c.get("reasons") or []) or "profile match"
            ctx = ", ".join([x for x in [c.get("subbrand"), c.get("category"), c.get("subcategory")] if x])
            blocks.append(f"- **{nm}**" + (f" ({ctx})" if ctx else "") + f": {reason}")
    return {
        "response": "\n".join(blocks).strip(),
        "citations": ["product_catalog"],
        "sections": blocks,
        "incomplete": [],
    }


def compose(
    resolved: Dict[str, Any],
    state: ConversationState,
) -> Dict[str, Any]:
    """
    Produce response with sections per intent/product and citations.
    Returns dict: response (str), citations (list), sections (list), incomplete (list of what wasn't found).
    """
    intents = resolved.get("intents", [])
    products = resolved.get("resolved_products", [])
    json_results = resolved.get("json_results", {})
    rag_chunks = resolved.get("rag_chunks", [])
    hierarchy_data = resolved.get("hierarchy_data")
    user_query_for_compare = (resolved.get("user_query") or "").strip()
    user_query_l = user_query_for_compare.lower()
    warranty_summary_only = bool(resolved.get("warranty_summary_only"))

    early = _compose_deterministic_short_circuits(
        resolved,
        intents=intents,
        products=products,
        json_results=json_results,
        rag_chunks=rag_chunks,
        hierarchy_data=hierarchy_data,
        user_query_for_compare=user_query_for_compare,
        user_query_l=user_query_l,
    )
    if early:
        return early

    sections: List[str] = []
    citations: List[str] = []
    incomplete: List[str] = []

    try:
        from backend.app.kb.eval_query_resolver import (
            is_eval_training_query,
            is_fill_in_blank_query,
            is_true_false_statement,
        )

        if is_eval_training_query(user_query_for_compare or ""):
            if is_true_false_statement(user_query_for_compare or ""):
                sections.append(
                    "EVAL TRUE/FALSE (required): Treat the user line as a factual claim. "
                    "Using ONLY the structured JSON snippets below, answer **True** or **False** first, "
                    "then one short sentence citing the exact spec/feature/warranty/competitor row that supports your verdict."
                )
            elif is_fill_in_blank_query(user_query_for_compare or ""):
                sections.append(
                    "EVAL FILL-IN-THE-BLANK (required): The underscores are the missing answer. "
                    "Reply with: The answer is **<value>**. Use ONLY structured JSON / competitor mapping / "
                    "warranty / pricing rows below — give the precise word, number, or product name that fills the blank."
                )
    except Exception:
        pass

    pm_sim_response = _compose_pm_similar_early_response(
        json_results.get("product_master_similar_products") or [],
        user_query_l,
    )
    if pm_sim_response:
        return pm_sim_response

    uq = (resolved.get("user_query") or "").strip()

    # Follow-up: user replies with just a number after a margin-calc placeholder "X" question.
    # Router would otherwise treat it as "<number> pricing" and dump tables.
    _w = _RE_WS_GAP_24
    if uq and re.match(rf"^{_w}[\d,]{{1,24}}(?:\.\d{{1,12}})?{_w}$", uq):
        pending = (getattr(state, "session_memory", None) or {}).get("pending_margin_calc")
        if isinstance(pending, dict) and pending.get("margin_percent") and pending.get("target"):
            try:
                amount = float(uq.replace(",", "").strip())
            except ValueError:
                amount = None
            if amount and amount > 0:
                m = float(pending["margin_percent"])
                factor = 1.0 - (m / 100.0)
                tgt = str(pending.get("target") or "MRP").upper()
                if factor <= 0:
                    resp = "Can't calculate (invalid margin %)."
                elif tgt in ("DPL", "DLP"):
                    # Assumption: provided amount is MRP, compute DPL.
                    dpl = amount * factor
                    resp = f"DPL ≈ **₹{dpl:,.2f}** (assuming margin {m:g}% on MRP and user cost ₹{amount:g} is MRP)."
                else:
                    # Assumption: provided amount is DPL, compute MRP.
                    mrp = amount / factor
                    resp = f"MRP ≈ **₹{mrp:,.2f}** (assuming margin {m:g}% on MRP and user cost ₹{amount:g} is DPL)."
                return {
                    "response": resp,
                    "citations": [],
                    "sections": [resp],
                    "incomplete": [],
                    "memory_patch": {"pending_margin_calc": None},
                }

    _math_sec = _margin_mrp_math_section(uq)
    if _math_sec:
        # If math section is a deterministic "not possible" response, return early
        # to avoid dumping pricing tables that do not answer the calculation question.
        if any(tok in _math_sec.lower() for tok in ("not possible", "can't calculate", "cannot calculate")):
            return {
                "response": _math_sec,
                "citations": [],
                "sections": [_math_sec],
                "incomplete": [],
                "memory_patch": {
                    "pending_margin_calc": {
                        "margin_percent": _parse_margin_percent(uq),
                        "target": _margin_calc_target(uq),
                    }
                },
            }
        sections.append(_math_sec)
    _shade_sec = _shade_card_resource_section(uq)
    if _shade_sec:
        sections.append(_shade_sec)

    specific_json_context_available = any(
        (
            k.startswith("structured_facts_")
            or k.startswith("warranty_comparison_")
            or k.startswith("competitor_mapping_")
            or k in ("reverse_feature_lookup_query", "structured_facts_query", "eval_structured_facts_query", "eval_competitor_mapping_query")
        )
        and bool(v)
        for k, v in json_results.items()
    )
    try:
        from backend.app.kb.eval_query_resolver import (
            is_eval_training_query,
            is_true_false_statement,
        )

        _eval_tf = is_true_false_statement(user_query_for_compare or "")
        _eval_training = is_eval_training_query(user_query_for_compare or "")
    except Exception:
        _eval_tf = False
        _eval_training = False
    suppress_hierarchy_for_specific_answer = (
        specific_json_context_available or _eval_tf or _eval_training
    ) and any(
        i in intents for i in ("PRODUCT_INFO", "PIS", "WARRANTY", "WARRANTY_COMPARISON", "COMPETITOR_COMPARISON", "SHADES_BASES", "INTERNAL_COMPARISON")
    )

    # General product hierarchy from catalog (subbrands, then categories and subcategories under each)
    if hierarchy_data and not suppress_hierarchy_for_specific_answer:
        h = hierarchy_data
        if h.get("criteria_type") == "segment_only":
            return {
                "response": (
                    "To compare **luxury** and **economy** products I need the scope first—"
                    "please tell me **which subbrand** or **interior vs exterior** you mean.\n\n"
                    "**Which subbrand?** (e.g. Style, Prime, Calista, One) Or say **interior** / **exterior** so I can list the right products."
                ),
                "citations": ["product_catalog"],
                "sections": [],
                "incomplete": [],
            }
        by_subbrand = h.get("by_subbrand", {})
        # Use all subbrands from catalog (display_subbrands = major first, then rest); fallback to major_subbrands or keys
        display_subbrands = h.get("display_subbrands") or h.get("major_subbrands") or list(by_subbrand.keys())
        intro = "Acme Paints product range includes the following subbrands (from product catalog): "
        bits = []
        for sb in display_subbrands:
            data = by_subbrand.get(sb, {})
            n = data.get("product_count", 0)
            cats = data.get("categories", [])
            examples = []
            for c in cats[:3]:
                examples.extend(c.get("example_products", [])[:2])
            ex_str = ", ".join(examples[:5]) if examples else "—"
            bits.append(f"{sb} (e.g. {ex_str})")
        sections.append(
            "Product hierarchy (catalog): " + intro + "; ".join(bits)
            + ". Use only these subbrands from the product catalog; do not add subbrands from other context."
        )
        # Nested markdown so the model (and UI) get real hierarchy, not comma-flattened lines
        hierarchy_section = _catalog_hierarchy_markdown_for_llm(by_subbrand, display_subbrands)
        hierarchy_section += (
            "\nUse only this hierarchy. Reply with the same nesting: ## per subbrand, `- **Category**`, "
            "then `  -` for each subcategory. Do not replace sub-bullets with comma-separated text.\n"
        )
        # Cap total hierarchy section to avoid huge prompts
        if len(hierarchy_section) > 3200:
            hierarchy_section = hierarchy_section[:3200] + "\n[Catalog truncated.]"
        sections.append(hierarchy_section)
        citations.append("product_catalog")
        # List products that match the user's criteria (subbrand/category/subcategory) so the answer includes actual product names
        criteria_products = h.get("criteria_products") or []
        criteria_label = h.get("criteria_label") or "all products"
        criteria_type = h.get("criteria_type", "all")
        criteria_count = h.get("criteria_count", 0)
        if criteria_products and criteria_count > 0 and criteria_type != "all":
            names = []
            for p in criteria_products[:80]:  # Cap so prompt stays small
                if hasattr(p, "product_name") and p.product_name:
                    names.append(p.product_name)
                elif isinstance(p, dict) and (p.get("product_name") or p.get("baseProductName")):
                    names.append(p.get("product_name") or p.get("baseProductName"))
            if names:
                bullet_block = "\n".join(f"- {n}" for n in names)
                criteria_section = (
                    f"Products matching the user's criteria ({criteria_label}), count={len(names)}. "
                    "Output **one markdown bullet per product** (same `- name` lines as below). "
                    "Do not use a comma-separated paragraph for the list. "
                    "Any short summary belongs in a **new paragraph after a blank line**, never on the same line as the last bullet.\n\n"
                    f"{bullet_block}\n\n"
                    "List or summarize ONLY these products. Do not add SKUs not shown above."
                )
                if len(criteria_section) > 2400:
                    criteria_section = criteria_section[:2400] + "\n[Product list truncated.]"
                sections.append(criteria_section)

    # Product-master rough equivalents: same substrate + product group (+ category/subcategory when available).
    pm_sim = json_results.get("product_master_similar_products") or []
    if pm_sim:
        citations.append("product_catalog")
        sections.append(
            "Product-master similarity guidance: For 'similar/equivalent in other subbrands/categories/subcategories', "
            "prioritise matches where substrate and product group are the same; use category/subcategory as secondary fit."
        )
        for blk in pm_sim[:6]:
            anchor = blk.get("anchor") or {}
            cands = blk.get("candidates") or []
            if not cands:
                continue
            an_name = (anchor.get("product_name") or anchor.get("baseproduct_id") or "anchor product").strip()
            an_ctx = ", ".join(
                [
                    x
                    for x in [
                        f"subbrand={anchor.get('subbrand')}" if anchor.get("subbrand") else "",
                        f"category={anchor.get('category')}" if anchor.get("category") else "",
                        f"subcategory={anchor.get('subcategory')}" if anchor.get("subcategory") else "",
                        f"substrate={anchor.get('substrate')}" if anchor.get("substrate") else "",
                        f"group={anchor.get('product_group')}" if anchor.get("product_group") else "",
                    ]
                    if x
                ]
            )
            lines = []
            for c in cands[:8]:
                nm = (c.get("product_name") or c.get("baseproduct_id") or "").strip()
                if not nm:
                    continue
                reason = ", ".join(c.get("reasons") or []) or "profile match"
                extra = ", ".join(
                    [
                        x
                        for x in [
                            c.get("subbrand"),
                            c.get("category"),
                            c.get("subcategory"),
                        ]
                        if x
                    ]
                )
                lines.append(f"- {nm}" + (f" ({extra})" if extra else "") + f" — {reason}")
            if lines:
                sections.append(
                    f"Rough internal equivalents for {an_name}"
                    + (f" ({an_ctx})" if an_ctx else "")
                    + ":\n"
                    + "\n".join(lines)
                )

    # Map baseproduct_id -> product name for section labels (verify which product data is for)
    id_to_name: Dict[str, str] = {}
    for p in products or []:
        pid = getattr(p, "baseproduct_id", None) or (p.get("baseproduct_id") if isinstance(p, dict) else None)
        pname = getattr(p, "product_name", None) or (p.get("product_name") if isinstance(p, dict) else None)
        if pid and pname:
            id_to_name[str(pid)] = str(pname)
    # Canonical user-facing labels (catalog JSON may lag; avoids "Alpha Ever Wash" for Calista Ever Wash).
    _canon_labels = {
        "942002": "Calista Ever Wash",
        "942008": "Calista Ever Wash",
        "942003": "Calista Ever Wash Shine",
        "942009": "Calista Ever Wash Shine",
    }
    for _pid, _lbl in _canon_labels.items():
        if _pid in id_to_name:
            id_to_name[_pid] = _lbl

    def _rag_warranty_chunk_matches_products(chunk: Any, product_names_normalized: set) -> bool:
        """True if chunk is a warranty doc and matches one of the resolved products (by file_name or product_name)."""
        doc_type = (getattr(chunk, "document_type", None) or "").lower()
        if "warranty" not in doc_type:
            return False
        fn = (getattr(chunk, "file_name", None) or "").lower().replace("-", " ").replace("_", " ")
        pn = (getattr(chunk, "product_name", None) or "").lower()
        for n in product_names_normalized:
            if len(n) < 3:
                continue
            if n in fn or n in pn:
                return True
        return False

    # Normalized product name tokens for matching RAG warranty docs (e.g. "alldry wall n roof 10", "wall n roof 10")
    product_names_normalized: set = set()
    for p in products or []:
        pname = getattr(p, "product_name", None) or (p.get("product_name") if isinstance(p, dict) else None)
        if pname:
            norm = (pname or "").strip().lower().replace("-", " ").replace("_", " ")
            if norm:
                product_names_normalized.add(norm)
            # Also add key parts for "Alldry Wall N Roof 10" -> "wall n roof 10"
            parts = norm.split()
            if len(parts) >= 2:
                product_names_normalized.add(" ".join(parts[-4:]))  # last 4 words often identify product
            # Resolved product may be "WALLNROOF 10" (no space) while RAG file is "alldry-wall-n-roof-10-warranty" — add variants
            if "wallnroof" in norm or "wall n roof" in norm:
                product_names_normalized.add("wall n roof 10")
                product_names_normalized.add("alldry wall n roof 10")
                product_names_normalized.add("wall n roof")

    # Prefer RAG warranty when we have warranty docs for this product; only then use JSON when no such RAG chunks
    has_rag_warranty_for_product = False
    if "WARRANTY" in intents and products and rag_chunks and product_names_normalized:
        has_rag_warranty_for_product = any(
            _rag_warranty_chunk_matches_products(c, product_names_normalized)
            for c in rag_chunks[:MAX_RAG_CITATIONS * 2]
        )

    # When we will use warranty from JSON (single-product WARRANTY), we skip RAG citations so we don't show unrelated PDFs.
    # Use JSON only when we do NOT have RAG warranty docs for the product (e.g. Calista Ever Stay has no dedicated PDF).
    warranty_json_only = False
    if (
        "WARRANTY" in intents
        and not has_rag_warranty_for_product
        and any(k.startswith("warranty_comparison_") and v for k, v in json_results.items())
    ):
        warranty_json_only = True
    if not warranty_json_only:
        # Group chunks by document (file) so we can show one citation per doc with page range (e.g. "file.pdf, pages 1–5")
        by_label: Dict[str, List[Any]] = {}
        for c in rag_chunks:
            label = _rag_citation_label(c)
            if label not in by_label:
                by_label[label] = []
            by_label[label].append(c)
        for label, group in list(by_label.items())[:MAX_RAG_CITATIONS]:
            cite = _cite_rag_range(group)
            citations.append(cite)

    # JSON citations and content by intent (SHADES_BASES first when present so shades_bases doc has precedence)
    for k, rows in json_results.items():
        if not (k.startswith("corrections_faq_") and rows):
            continue
        correction_lines: List[str] = []
        for r in rows[:5]:
            rj = r.get("row_json") or r
            if not isinstance(rj, dict):
                continue
            fact = (rj.get("fact") or rj.get("answer") or "").strip()
            question = (rj.get("question") or "").strip()
            if fact:
                correction_lines.append(f"- {question + ': ' if question else ''}{fact}")
            citations.append(_cite_json(r))
        if correction_lines:
            sections.append(
                "Reviewed correction facts (use only for source gaps; do not override source JSON when it is present):\n"
                + "\n".join(correction_lines)
            )

    intents_ordered = intents
    if "PITCH" in intents:
        intents_ordered = ["PITCH"] + [i for i in intents if i not in ("PITCH", "SHADES_BASES")]
    elif "SHADES_BASES" in intents:
        intents_ordered = ["SHADES_BASES"] + [i for i in intents if i != "SHADES_BASES"]
    _technical_query = any(
        w in user_query_l
        for w in (
            "voc",
            "mixing ratio",
            "mix ratio",
            "coverage",
            "drying time",
            "dry time",
            "temperature",
            "dilution",
            "elongation",
            "sheen",
        )
    )
    _has_structured_facts = any(
        (k.startswith("structured_facts_") or k == "structured_facts_query") and rows
        for k, rows in json_results.items()
    )
    if _technical_query and _has_structured_facts:
        intents_ordered = ["PRODUCT_INFO", "PIS"] + [
            i for i in intents_ordered if i not in ("PRODUCT_INFO", "PIS", "CERTIFICATION")
        ] + [i for i in intents if i == "CERTIFICATION"]
    for intent in intents_ordered:
        if intent == "PRICING":
            pricing_citation_seen: set = set()
            suppress_prices = bool(resolved.get("pricing_availability_only"))
            has_pricing_rows = any(
                k.startswith("pricing_") and v for k, v in json_results.items()
            )
            if not products and not has_pricing_rows:
                incomplete.append("Pricing: product not identified; please specify the product name (e.g. Calista Ever Clear).")
            requested_packs = _parse_requested_pack_norms_from_query(resolved.get("user_query") or "")
            pricing_keys = [k for k, v in (json_results or {}).items() if k.startswith("pricing_") and v]
            if _pricing_query_needs_clarification(resolved.get("user_query") or "", pricing_keys, products or []):
                # Ask a single disambiguation question instead of dumping many tables.
                sections.append(
                    "To share the correct price, I need one quick clarification:\n\n"
                    "**Which Calista 'Ever' product do you mean?**\n"
                    "- **Calista Ever Clear**\n"
                    "- **Calista Ever Wash** (or **Ever Wash Shine**)\n"
                    "- **Calista Ever Stay**\n\n"
                    "Also tell me **pack size** (e.g. **1L / 4L / 10L / 20L**) and whether you want **DPL** or **MRP**."
                )
                # Still include citations if pricing rows exist (so UI shows source), but no huge tables.
                for k in pricing_keys[:2]:
                    rows = json_results.get(k) or []
                    for r in rows[:MAX_JSON_CITATIONS_PER_DATASET]:
                        cite = _cite_json(r)
                        if cite not in pricing_citation_seen:
                            pricing_citation_seen.add(cite)
                            citations.append(cite)
                continue
            for k, rows in json_results.items():
                if not k.startswith("pricing_"):
                    continue
                label = _product_label_from_key(k, id_to_name)
                if not _pricing_bucket_allowed_for_query(resolved.get("user_query") or "", label):
                    continue
                if not rows:
                    incomplete.append(f"Pricing: no rows for product '{label}' (key {k})")
                    continue
                for r in rows[:MAX_JSON_CITATIONS_PER_DATASET]:
                    cite = _cite_json(r)
                    if cite not in pricing_citation_seen:
                        pricing_citation_seen.add(cite)
                        citations.append(cite)
                # Build one table per pricing type (DPL/MRP): rows = shades/bases, columns = pack sizes
                key_pid: Optional[str] = None
                if k.startswith("pricing_"):
                    _tail = k.split("_")[-1]
                    if _tail.isdigit():
                        key_pid = _tail
                by_type: Dict[str, List[Dict[str, Any]]] = {}
                for r in rows[:50]:
                    rj = r.get("row_json", r)
                    if not isinstance(rj, dict):
                        continue
                    price_cells = rj.get("price_cells", [])
                    if not price_cells:
                        continue
                    prod_line = (r.get("product_name") or rj.get("product_name_raw") or "").strip()
                    if key_pid:
                        # Rows may use the block's canonical product_code (e.g. 931004) while the result key
                        # is a sibling catalog id (931008). Do NOT drop on baseproduct_id mismatch — that empties
                        # the whole table. Drop cross-product rows: missing product line (e.g. colorants) or
                        # name that cannot match this pricing bucket.
                        exp_nm = (id_to_name.get(key_pid) or "").strip().lower()
                        pl = prod_line.lower()
                        if exp_nm:
                            if not pl:
                                continue
                            if exp_nm not in pl and pl not in exp_nm:
                                continue
                    pt = (r.get("pricing_type") or ("DPL" if (r.get("dataset") or "").lower().startswith("pricing_dpl") else "MRP"))
                    pt = str(pt).upper() if pt else "DPL"
                    if pt not in by_type:
                        by_type[pt] = []
                    offer_part = (
                        rj.get("offer_label_raw")
                        or rj.get("base_name_raw")
                        or rj.get("prod_base_code_raw")
                        or rj.get("base_name")
                        or "Variant"
                    )
                    if prod_line and offer_part:
                        row_label = f"{prod_line} — {offer_part}"
                    else:
                        row_label = prod_line or offer_part or (r.get("product_name") or "Variant")
                    by_type[pt].append(
                        {
                            "row_label": row_label,
                            "price_cells": price_cells,
                            "product_name": prod_line,
                        }
                    )
                for pt in ["DPL", "MRP"]:
                    if pt not in by_type or not by_type[pt]:
                        continue
                    tbl_rows = _pricing_table_rows_sorted(by_type[pt][:25])
                    first_cells = tbl_rows[0]["price_cells"]
                    pack_headers = []
                    for pc in first_cells:
                        h = (pc.get("pack_label_norm") or pc.get("pack_label") or "").strip() or "Pack"
                        pack_headers.append(h)
                    header_line = "| Shade / Base | " + " | ".join(pack_headers[:12]) + " |"
                    sep_line = "|" + "---|" * (min(12, len(pack_headers)) + 1) + "|"
                    data_lines = []
                    seen_rows: set[tuple[str, tuple[str, ...]]] = set()
                    for tr in tbl_rows:
                        cells = tr["price_cells"]
                        cell_by_pack: Dict[str, str] = {}
                        for pc in cells:
                            pkey = (pc.get("pack_label_norm") or pc.get("pack_label") or "").strip()
                            if pkey:
                                v = pc.get("mrp_inr")
                                if v is None and pc.get("mrp_raw") not in (None, ""):
                                    try:
                                        v = float(str(pc.get("mrp_raw")).replace(",", ""))
                                    except (TypeError, ValueError):
                                        v = None
                                if suppress_prices:
                                    cell_by_pack[pkey] = "Yes" if v is not None else "—"
                                else:
                                    cell_by_pack[pkey] = f"₹{int(v)}" if v is not None else "-"
                        vals = [
                            cell_by_pack.get((pc.get("pack_label_norm") or pc.get("pack_label") or "").strip(), "-" if not suppress_prices else "—")
                            for pc in first_cells[:12]
                        ]
                        sig = (tr["row_label"][:56], tuple(vals))
                        if sig in seen_rows:
                            continue
                        seen_rows.add(sig)
                        data_lines.append("| " + tr["row_label"][:56] + " | " + " | ".join(vals) + " |")
                    table = "\n".join([header_line, sep_line] + data_lines)
                    if suppress_prices:
                        sections.append(
                            f"Pack listing {pt} ({label}) — **Yes** = that pack column exists on the official list for the row; **—** = empty/not listed:\n{table}"
                        )
                    else:
                        sections.append(f"Pricing {pt} ({label}):\n{table}")
                    if requested_packs:
                        narrow, narrow_extra = _markdown_pack_focus_table(
                            tbl_rows, requested_packs, availability_only=suppress_prices
                        )
                        bits: List[str] = []
                        if narrow and suppress_prices:
                            bits.append(
                                f"Pack focus {pt} — rows that list **all** of {', '.join(requested_packs)} (Yes in every column); "
                                f"do not treat other pack columns as these sizes:\n{narrow}"
                            )
                        elif narrow:
                            bits.append(
                                f"Pricing {pt} — shades that have **both** {', '.join(requested_packs)} in DPL (omit rows that do not; "
                                f"do not move 9L/18L prices into these columns):\n{narrow}"
                            )
                        if narrow_extra:
                            bits.append(narrow_extra)
                        if bits:
                            sections.append("\n\n".join(bits))

        elif intent == "REWARDS":
            from backend.app.query_signals import (
                chunk_looks_like_loyalty_collateral,
                query_asks_loyalty_program,
            )

            # Program overview from schemes_rewards_program / heroes_reward (for "program summary" queries)
            summary_list = json_results.get("rewards_program_summary", [])
            loyalty_program_q = query_asks_loyalty_program(user_query_for_compare)
            loyalty_rag = [
                c for c in (rag_chunks or [])
                if chunk_looks_like_loyalty_collateral(c) and (getattr(c, "text", None) or "").strip()
            ]
            if not loyalty_rag and loyalty_program_q and rag_chunks:
                loyalty_rag = [c for c in rag_chunks if (getattr(c, "text", None) or "").strip()][:8]

            if summary_list:
                for prog in summary_list[:2]:
                    name = prog.get("program_name", "")
                    period = prog.get("program_period", "")
                    overview = prog.get("overview", [])
                    header = f"{name} ({period})" if period else name
                    bits = [header]
                    for o in overview[:8]:
                        desc = (o.get("description") or "").strip()
                        n = (o.get("name_raw") or "").strip()
                        if desc:
                            bits.append(f"{n}: {desc}" if n else desc)
                    if bits:
                        sections.append("Rewards program overview: " + " | ".join(bits)[:1200])
                citations.append("schemes_rewards_program")
                citations.append("heroes_reward")

            if loyalty_rag:
                rag_bits = [c.text[:500] for c in loyalty_rag[:6]]
                sections.append("**Loyalty / rewards program (from documents)**\n" + "\n\n".join(rag_bits)[:2800])
                for c in loyalty_rag[:4]:
                    cid = getattr(c, "chunk_id", None) or (getattr(c, "payload", None) or {}).get("chunk_id")
                    if cid:
                        citations.append(str(cid))

            for k, rows in json_results.items():
                if "rewards" not in k or k == "rewards_program_summary":
                    continue
                label = _product_label_from_key(k, id_to_name)
                if not rows:
                    incomplete.append(f"Rewards: no rows for product '{label}' (key {k})")
                    continue
                if rows:
                    citations.append(_cite_json(rows[0]))
                try:
                    from backend.src.config.settings import settings as _app_settings

                    _shortcircuit_json = getattr(_app_settings, "COMPOSER_SHORTCIRCUIT_LLM", False)
                except Exception:
                    _shortcircuit_json = False
                # LLM path: bullets carry the same facts without dumping a wide markdown table.
                if _shortcircuit_json:
                    table_md = _reward_rows_to_markdown_table(rows[:12])
                    bullets = _reward_rows_to_bullets(rows[:12]) if not table_md else []
                else:
                    table_md = None
                    bullets = _reward_rows_to_bullets(rows[:12])
                if table_md or bullets:
                    generic_note = (
                        "_(General program overview; no product-specific row.)_\n\n"
                        if any(r.get("is_generic") for r in rows[:12])
                        else ""
                    )
                    reward_fact_note = (
                        "_Reward fact rule: any mix of reward/loyalty/contractor/dealer/benefit/"
                        "points/token/program/stars — always present **Base benefit**, **Token**, "
                        "and **Total** per pack when available._\n\n"
                        if not generic_note
                        else ""
                    )
                    body = generic_note + reward_fact_note + (
                        table_md if table_md else "\n".join(f"- {b}" for b in bullets[:8])
                    )
                    sections.append(f"**Rewards — {label}**\n{body}")
                else:
                    sections.append(f"Rewards ({label}): [Data present: {len(rows)} row(s) from JSON; row keys may differ from expected.]")

        elif intent == "SHADES_BASES":
            from backend.app.kb.collection_shade_master import (
                format_base_codes_list,
                query_asks_shade_base_requirement,
            )

            _has_shade_lookup = any(
                k.startswith("shade_lookup_")
                and isinstance(v, dict)
                and v.get("found")
                for k, v in json_results.items()
            )
            # Colorant/formulation queries must redirect to the tinting team (unless we have base lookup data)
            if json_results.get("colorant_tinting_redirect") and not _has_shade_lookup:
                sections.append(
                    "IMPORTANT INSTRUCTION: The user asked about colorant mixing, formulation, or tinting. "
                    "Your response MUST be exactly: "
                    "\"For formulation/colorant information, please reach out to the tinting team.\""
                )
            else:
                # Specific shade name lookup (Collection Shade Master)
                for k, lookup in json_results.items():
                    if not k.startswith("shade_lookup_") or not isinstance(lookup, dict):
                        continue
                    shade_nm = lookup.get("shade_name", "")
                    if lookup.get("found"):
                        rows = lookup.get("rows") or []
                        pname_lu = lookup.get("product_name", "")
                        _base_q = query_asks_shade_base_requirement(user_query_for_compare or "")
                        lines = [
                            f"**Shade Lookup — {shade_nm}** ({pname_lu})\n",
                            f"Found {lookup.get('match_count', len(rows))} matching shade row(s) in Collection Shade Master.\n",
                        ]
                        for row in rows[:8]:
                            coll = row.get("collection_name", "")
                            base_disp = row.get("base_name") or row.get("base_code") or ""
                            shade_code = row.get("shade_code", "")
                            paint_co = row.get("paint_company", "")
                            kind = "Direct Acme Paints shade" if row.get("is_direct") else "Color Craft shade"
                            lines.append(
                                f"- **{row.get('shade_name', shade_nm)}** — collection: **{coll}**"
                                + (f" ({paint_co})" if paint_co else "")
                                + f"; base required: **{base_disp}**"
                                + (f"; shade code: {shade_code}" if shade_code else "")
                                + f" ({kind})"
                            )
                        if _base_q:
                            lines.append(
                                "\nIMPORTANT INSTRUCTION: The user asked which **base** is needed for this shade/color. "
                                "Answer with the **base name/code from the rows above** (e.g. EC 2, EW 1). "
                                "Write each base code in full — e.g. **EC 6** not **EC**. "
                                "Then add one line: for exact colorant/tinting formula details, reach out to the tinting team."
                            )
                        else:
                            lines.append(
                                "\nIMPORTANT INSTRUCTION: Confirm the shade is available for this product, "
                                "state the collection and base required (e.g. EW 1). "
                                "Write each base code in full — e.g. **EC 6** not **EC**. "
                                "For exact colorant/tinting formula details, tell the user to reach out to the tinting team."
                            )
                        sections.append("\n".join(lines))
                    else:
                        sections.append(
                            f"**Shade Lookup — {shade_nm}**\n"
                            f"No matching shade named \"{shade_nm}\" was found in Collection Shade Master "
                            f"for the resolved product. Do not invent shade details."
                        )

                # Collection Shade Master data (primary source for shade/base counts and lists)
                for k, csm in json_results.items():
                    if not k.startswith("collection_shades_") or not isinstance(csm, dict) or not csm.get("found"):
                        continue
                    pname_csm = csm.get("product_name", "")
                    list_req = csm.get("list_requested", False)
                    overview_req = csm.get("overview_requested", False)
                    direct_count = csm.get("direct_shade_count", 0)
                    cc_count = csm.get("color_craft_shade_count", 0)
                    cc_colls = csm.get("color_craft_collections") or {}
                    direct_colls = csm.get("direct_collections") or {}
                    cc_companies = csm.get("color_craft_companies") or []

                    if list_req:
                        # Full listing: direct shades table, then per-collection color craft tables
                        lines = [f"**Shade & Base Information — {pname_csm}**\n"]

                        if direct_colls:
                            lines.append("**Direct Acme Paints Shades:**")
                            for coll_data in direct_colls.values():
                                lines.append(f"\nCollection: {coll_data['collection_name']}")
                                lines.append("| Shade Name | Shade Code | Base Code | Base Name |")
                                lines.append("|---|---|---|---|")
                                for shade in coll_data["shades"][:200]:
                                    lines.append(
                                        f"| {shade['shade_name']} | {shade['shade_code']} "
                                        f"| {shade['base_code']} | {shade['base_name']} |"
                                    )
                        else:
                            lines.append("No direct Acme Paints shades found for this product.")

                        if cc_colls:
                            lines.append("\n**Color Craft Shades (Competitor Collections):**")
                            lines.append(
                                "_These shades can be created using Acme Paints bases with our colorants. "
                                "For formulation details, contact the tinting team._"
                            )
                            for coll_data in cc_colls.values():
                                bases_str = ", ".join(coll_data["base_names"]) or ", ".join(coll_data["base_codes"])
                                lines.append(
                                    f"\nCollection: {coll_data['collection_name']} "
                                    f"({coll_data['paint_company']}) — {coll_data['shade_count']} shades "
                                    f"| Bases: {bases_str}"
                                )
                                lines.append("| Shade Name | Shade Code | Base Code | Base Name |")
                                lines.append("|---|---|---|---|")
                                for shade in coll_data["shades"][:200]:
                                    lines.append(
                                        f"| {shade['shade_name']} | {shade['shade_code']} "
                                        f"| {shade['base_code']} | {shade['base_name']} |"
                                    )
                        sections.append("\n".join(lines))
                    elif overview_req or not list_req:
                        # Grouped overview / count summary — group by collection and base
                        lines = [f"**Shade & Base Summary — {pname_csm}**"]
                        total = csm.get("total_shade_count", 0)
                        if total:
                            lines.append(f"- **Total tintable shades:** {total}+ (Collection Shade Master)")
                        if direct_count:
                            dcoll_names = ", ".join(direct_colls.keys())
                            lines.append(
                                f"- **Direct Shades:** {direct_count} shade(s) "
                                + (f"from Acme Paints collection(s): {dcoll_names}" if dcoll_names else "")
                            )
                            for coll_data in list(direct_colls.values())[:6]:
                                sample = ", ".join(
                                    s.get("shade_name", "") for s in coll_data.get("shades", [])[:5] if s.get("shade_name")
                                )
                                bases_str = ", ".join(coll_data.get("base_names") or coll_data.get("base_codes") or [])
                                lines.append(
                                    f"  - {coll_data['collection_name']}: {coll_data['shade_count']} shades"
                                    + (f" (bases: {bases_str})" if bases_str else "")
                                    + (f"; e.g. {sample}" if sample else "")
                                )
                        if cc_count:
                            cc_coll_count = len(cc_colls)
                            companies_str = (", ".join(cc_companies[:4]) + (" & more" if len(cc_companies) > 4 else "")) if cc_companies else ""
                            lines.append(
                                f"- **Color Craft Shades:** {cc_count} shade(s) matchable across "
                                f"{cc_coll_count} competitor collection(s)"
                                + (f" ({companies_str})" if companies_str else "")
                            )
                            for coll_data in list(cc_colls.values())[:8]:
                                sample = ", ".join(
                                    s.get("shade_name", "") for s in coll_data.get("shades", [])[:4] if s.get("shade_name")
                                )
                                bases_str = format_base_codes_list(
                                    coll_data.get("base_names"),
                                    coll_data.get("base_codes"),
                                )
                                lines.append(
                                    f"  - {coll_data['collection_name']}"
                                    + (f" ({coll_data.get('paint_company', '')})" if coll_data.get("paint_company") else "")
                                    + f": {coll_data['shade_count']} shades"
                                    + (f"; bases: {bases_str}" if bases_str else "")
                                    + (f"; e.g. {sample}" if sample else "")
                                )
                            lines.append(
                                "  _Ask about a specific collection, base, or shade name for details. "
                                "To see the full list, ask: \"list all shades for [product name]\"._"
                            )
                        if not direct_count and not cc_count:
                            lines.append("No shade data found in Collection Shade Master for this product.")
                        coll_filter = csm.get("collection_filter")
                        if coll_filter:
                            lines.append(
                                f"\n_Filtered to collection matching: **{coll_filter}**._"
                            )
                        lines.append(
                            "\nIMPORTANT INSTRUCTION: Use PIS supplement facts above for available **bases** "
                            "(White, Pastel, Clear, etc.) when the user asks about bases. "
                            "Use Collection Shade Master for shade names, collections, and per-shade base codes. "
                            "When listing bases for a collection, include **every** base code in full "
                            "(e.g. EC 1, EC 2, EC 5, EC 6, EC 99 — never truncate EC 6 to EC). "
                            "For formulation/colorant information, please reach out to the tinting team."
                        )
                        sections.append("\n".join(lines))

                # PIS supplement structured facts (bases, tintable counts) — complement Collection Shade Master.
                _has_csm = any(
                    k.startswith("collection_shades_")
                    and isinstance(json_results.get(k), dict)
                    and json_results[k].get("found")
                    for k in json_results
                )
                _sf_label = (
                    "Authoritative PIS supplement facts (JSON; bases, tintable shade counts, coverage when not above):\n"
                    if _has_csm
                    else "Authoritative structured shade/base facts (JSON; prefer for shade counts, bases, and tinting questions):\n"
                )
                for k, rows in json_results.items():
                    if not (k.startswith("structured_facts_") and rows):
                        continue
                    lines = _structured_fact_rows_to_lines(rows, user_query=user_query_for_compare)
                    if lines:
                        sections.append(_sf_label + "\n".join(lines))
                        for r in rows[:3]:
                            citations.append(_cite_json(r))
                for k, rows in json_results.items():
                    if "shades" not in k or k.startswith("collection_shades_"):
                        continue
                    label = _product_label_from_key(k, id_to_name)
                    if not rows:
                        incomplete.append(f"Shades/Bases: no rows for product '{label}' (key {k})")
                        continue
                    if rows:
                        citations.append(_cite_json(rows[0]))
                    parts = []
                    for r in rows[:10]:
                        rj = _row_json_dict(r)
                        if not isinstance(rj, dict):
                            continue
                        # Use row-level columns (from index) and row_json keys (shades_bases_comparison)
                        product = (
                            r.get("product_name")
                            or rj.get("acme_product")
                            or rj.get("product_name")
                            or ""
                        )
                        base = (
                            r.get("base")
                            or rj.get("base_name")
                            or rj.get("acme_base_name")
                            or rj.get("asian_base_code")
                            or rj.get("berger_base_code")
                            or rj.get("base", "")
                        )
                        shade = (
                            r.get("shade")
                            or rj.get("acme_shade")
                            or rj.get("asian_shade")
                            or rj.get("berger_shade")
                            or rj.get("shade", "")
                        )
                        label_text = (rj.get("label") or rj.get("text") or "").strip()
                        if product or base or shade:
                            parts.append(f"{product or 'Product'}: base {base}, shade {shade}")
                        elif label_text:
                            # Avoid "Info:" — models often echo it verbatim into the chat UI.
                            snippet = label_text[:200] + ("…" if len(label_text) > 200 else "")
                            parts.append(snippet)
                    if parts:
                        sections.append(f"Shades/Bases ({label}): " + "; ".join(parts[:8]))
                    else:
                        # Don't add to incomplete when we add Data present (avoids redundant "Not found" in body)
                        sections.append(f"Shades/Bases ({label}): [Data present: {len(rows)} row(s) from JSON; row keys may differ.]")

        elif intent == "INTERNAL_COMPARISON":
            # Internal (our products): JSON (flipbook, flipbook_prime, brochure_*) + RAG (PIS, brochure for both products)
            if json_results.get("compare_two_internal_acme_only"):
                sections.append(
                    "INTERNAL ACME COMPARISON (required): Compare the two Acme Paints products using ONLY the PIS/structured-fact "
                    "snippets below for **each** product. Use one compact markdown table (Type, Finish, Coverage, Dilution, Warranty, "
                    "Key features). Do not use flipbook or competitor mapping. Do not say 'not specified' if the PIS block lists the value."
                )
                for k, rows in json_results.items():
                    if not (k.startswith("structured_facts_") and rows):
                        continue
                    lines = _structured_fact_rows_to_lines(rows)
                    if lines:
                        label = _product_label_from_key(k, id_to_name)
                        sections.append(f"Structured facts ({label}):\n" + "\n".join(lines[:12]))
                        for r in rows[:2]:
                            citations.append(_cite_json(r))
            seen_internal = set()
            for k, rows in json_results.items():
                if "internal_comparison" not in k or not rows:
                    continue
                for r in rows[:20]:
                    r0 = r.get("row_json") or r
                    ds = r.get("dataset", "")
                    if ds and ds not in seen_internal:
                        seen_internal.add(ds)
                        citations.append(_cite_json(r))
                    text = (r0.get("text") or r0.get("description") or "").strip()
                    section = (r0.get("section") or r0.get("brochure_name") or "").strip()
                    if not text and isinstance(r0, dict):
                        text = " ".join(str(v) for k, v in r0.items() if k not in ("product_code", "product_name_raw") and v and isinstance(v, str))[:400]
                    if text or section:
                        parts = [s for s in [section, text[:500]] if s]
                        sections.append("Comparison (" + (r0.get("brochure_name") or ds or "brochure") + "): " + " ".join(parts)[:600])
            # Add RAG chunks (PIS + brochure). For Acme-vs-Acme compare, include per-product PIS (not flipbook-only).
            _include_compare_rag = (
                json_results.get("compare_two_internal_acme_only")
                or not json_results.get("compare_two_full_retrieval")
            )
            if rag_chunks and _include_compare_rag:
                np = max(2, min(6, len(products) or 2))
                n_rag = min(max(12, np * 5), 30)
                per_snip = min(1200, 400 + np * 180)
                body_cap = min(9000, 2500 + np * 1800)
                head = rag_chunks[:n_rag]
                text_parts = [c.text[:per_snip] for c in head if getattr(c, "text", None)]
                if text_parts:
                    rag_products = list({getattr(c, "product_name", None) or "" for c in head if getattr(c, "product_name", None)})
                    rag_label = ", ".join(filter(None, rag_products))[:120] if rag_products else "PIS/brochure"
                    sections.append(
                        "Comparison (from PIS/brochure"
                        + (f" – {rag_label}" if rag_label else "")
                        + "): "
                        + " ".join(text_parts)[:body_cap]
                    )
            # "Compare X and Y" parallel fetch: mapping (skip when flipbook-only compare path will carry mapping)
            if not json_results.get("compare_two_full_retrieval"):
                for k, rows in json_results.items():
                    if (k.startswith("competitor_mapping_") or k == "competitor_mapping_by_competitor") and rows:
                        if k == "competitor_mapping_by_competitor":
                            acme_names = []
                            for r in rows[:15]:
                                rj = r.get("row_json") or r
                                acme = _acme_label_from_mapping_row(rj if isinstance(rj, dict) else {}, r)
                                if acme and acme not in acme_names:
                                    acme_names.append(acme)
                            if acme_names:
                                sections.append("Competitor mapping (for context – Acme equivalent of competitor): " + "; ".join(acme_names))
                        else:
                            for r in rows[:5]:
                                rj0 = r.get("row_json") or r
                                if not isinstance(rj0, dict):
                                    continue
                                comps = rj0.get("competitors", [])
                                acme = _acme_label_from_mapping_row(rj0, r)
                                if not acme and not comps:
                                    continue
                                parts = [f"{c.get('brand')} – {c.get('product_name_raw') or c.get('product_name') or ''}".strip() for c in comps[:6] if c.get("brand")]
                                if parts:
                                    sections.append("Competitor mapping (for context): " + acme + " ↔ " + "; ".join(parts))
                        break

        elif intent == "COMPETITOR_COMPARISON":
            resolved_pids = [str(getattr(p, "baseproduct_id", "") or "") for p in (products or []) if getattr(p, "baseproduct_id", None)]
            compare_competitor_names = [n.strip().lower() for n in (json_results.get("compare_competitor_product_names") or []) if n and str(n).strip()]
            full_flipbook_block_added = False
            # "What products compete with Apex Ultima?" — Acme SKUs whose flipbook row lists that competitor
            _named_acme = json_results.get("flipbook_named_competitor_acme_skus") or []
            if _named_acme:
                sections.append(
                    "COMPETITOR QUESTION: User asked which **Acme Paints** products compete with a **named competitor product**. "
                    "Each line below is one Acme SKU in that battleground segment (from flipbook). "
                    "Answer by listing those Acme product names first, then summarize segment peers from the competitor lists."
                )
                seen_o: set = set()
                for ent in _named_acme[:20]:
                    rj = ent.get("row_json") or ent
                    if not isinstance(rj, dict):
                        continue
                    acme = (rj.get("product_name") or ent.get("product_name") or "").strip()
                    if not acme:
                        continue
                    ok = acme.lower()
                    if ok in seen_o:
                        continue
                    seen_o.add(ok)
                    comps = rj.get("competitors") or []
                    peers = [
                        f"{(c.get('brand') or '').strip()} — {(c.get('product_name') or c.get('product_name_raw') or '').strip()}"
                        for c in comps[:10]
                        if (c.get("brand") or c.get("product_name"))
                    ]
                    sections.append(f"**Acme Paints {acme}** — same segment as named competitor; flipbook peers: {', '.join(peers)}")
                citations.append("flipbook")
            # Compare competitor X with Acme Paints: flipbook side-by-side (mapping gives segment; flipbook gives features)
            primary_fb = json_results.get("primary_flipbook_comparison") or []
            if json_results.get("compare_competitor_vs_acme_full") and primary_fb:
                sections.append(
                    "PRIMARY TASK: The user asked to COMPARE a competitor product with Acme Paints. "
                    "Use the FLIPBOOK COMPARISON block below: neutral side-by-side facts (features, warranty, positioning as written). "
                    "No winner, no 'better/worse', no recommendation, no comment on service quality. "
                    "Mention only the competitor the user named plus Acme Paints — do not add unrelated competitor catalog blurbs."
                )
                for fr in primary_fb[:2]:
                    rj0 = fr.get("row_json") or fr
                    if not isinstance(rj0, dict):
                        continue
                    oname = rj0.get("product_name") or fr.get("product_name") or "Acme product"
                    w = rj0.get("warranty") or {}
                    wstr = _warranty_display_str(w) if isinstance(w, dict) else ""
                    ofeats = rj0.get("features") or []
                    opos = (rj0.get("positioning") or "")[:280]
                    lines = [
                        f"### Acme Paints — {oname}",
                        f"- Warranty: {wstr or 'see flipbook'}",
                        f"- Features: {'; '.join(ofeats[:14]) if ofeats else '—'}",
                        f"- Positioning: {opos or '—'}",
                        "",
                        "### Competitors (same segment — factual attributes from flipbook only; no editorial comparison)",
                    ]
                    for c in (rj0.get("competitors") or [])[:8]:
                        brand = (c.get("brand") or "").strip()
                        pn = (c.get("product_name") or c.get("product_name_raw") or "").strip()
                        cf = c.get("features") or []
                        cw = c.get("warranty_years") or c.get("warranty")
                        if isinstance(cw, (int, float)):
                            cwstr = f"{cw} yr"
                        elif cw:
                            cwstr = str(cw)[:40]
                        else:
                            cwstr = ""
                        war_prefix = f"Warranty: {cwstr}. " if cwstr else ""
                        lines.append(
                            f"- **{brand} — {pn}**: "
                            + war_prefix
                            + f"Features: {'; '.join(cf[:12]) if cf else '—'}"
                        )
                    finst = _flipbook_compare_focus_instruction(user_query_for_compare, rj0)
                    if finst:
                        sections.append(finst)
                    sections.append("FLIPBOOK COMPARISON:\n" + "\n".join(lines))
                    ds = fr.get("dataset", "")
                    if ds:
                        citations.append(_cite_json(fr))
                    map_rows = json_results.get("competitor_mapping_by_competitor") or []
                    if map_rows and compare_competitor_names:
                        mr = map_rows[0].get("row_json") or {}
                        utoks = {
                            t
                            for t in re.findall(
                                r"[a-z0-9]{1,64}", (compare_competitor_names[0] or "").lower()
                            )
                            if len(t) >= 2
                        }
                        for c in mr.get("competitors") or []:
                            pr = (c.get("product_name_raw") or c.get("product_name") or "").strip()
                            ptoks = [
                                t
                                for t in re.findall(r"[a-z0-9]{1,64}", pr.lower())
                                if len(t) >= 2
                            ]
                            if pr and ptoks and all(t in utoks for t in ptoks):
                                acme_map = _acme_label_from_mapping_row(mr, map_rows[0] if map_rows else {})
                                sections.append(
                                    f"COMPETITOR MAPPING (user-named product): **{c.get('brand', '')} — {pr}** "
                                    f"↔ Acme Paints **{acme_map}**. "
                                    "List flipbook facts for the named competitor line only when relevant to the question. "
                                    "If the named competitor is not on the flipbook snippet, state mapping to Acme Paints per mapping — do not invent competitor claims."
                                )
                                break
            # "Compare A and B" (Acme + competitor): one full flipbook markdown block so LLM is not starved by RAG truncation
            if (
                json_results.get("compare_two_full_retrieval")
                and not json_results.get("compare_two_internal_acme_only")
                and not (json_results.get("compare_competitor_vs_acme_full") and primary_fb)
            ):
                cand_keys = sorted(
                    k
                    for k, v in json_results.items()
                    if k.startswith("competitor_comparison_")
                    and v
                    and k != "competitor_comparison_by_competitor_names"
                )
                for k in cand_keys:
                    if len(resolved_pids) == 1 and resolved_pids[0] and resolved_pids[0] not in k:
                        continue
                    rows = json_results.get(k) or []
                    for r in rows[:1]:
                        block = _flipbook_comparison_markdown(r)
                        if not block:
                            continue
                        sections.append(
                            "PRIMARY: Answer the user's compare question using ONLY the flipbook block below "
                            "(and one-line mapping if present). Ignore pitch decks, SPEAK, CHS, and unrelated brochures. "
                            "User may say 'AP Tractor'; flipbook lists **AP Tractor — Tractor Emulsion** — use that name."
                        )
                        rj_focus = r.get("row_json") or r
                        if isinstance(rj_focus, dict):
                            finst = _flipbook_compare_focus_instruction(user_query_for_compare, rj_focus)
                            if finst:
                                sections.append(finst)
                        sections.append(block)
                        ds = r.get("dataset", "")
                        if ds:
                            citations.append(_cite_json(r))
                        full_flipbook_block_added = True
                        break
                    if full_flipbook_block_added:
                        break
                if not full_flipbook_block_added:
                    alt = json_results.get("competitor_comparison_by_competitor_names") or []
                    for r in alt[:1]:
                        block = _flipbook_comparison_markdown(r)
                        if block:
                            sections.append(
                                "PRIMARY: Use only this flipbook data for the comparison. Ignore unrelated document chunks."
                            )
                            rj_focus = r.get("row_json") or r
                            if isinstance(rj_focus, dict):
                                finst = _flipbook_compare_focus_instruction(user_query_for_compare, rj_focus)
                                if finst:
                                    sections.append(finst)
                            sections.append(block)
                            if r.get("dataset"):
                                citations.append(_cite_json(r))
                            full_flipbook_block_added = True
                            break
            # Reverse lookup: "Acme equivalent of [competitor product]" -> list Acme product names from mapping
            reverse_rows = json_results.get("competitor_mapping_by_competitor") or []
            if reverse_rows and not (
                json_results.get("compare_two_full_retrieval") and full_flipbook_block_added
            ):
                acme_names = []
                for r in reverse_rows[:15]:
                    rj = r.get("row_json") or r
                    acme = _acme_label_from_mapping_row(rj if isinstance(rj, dict) else {}, r)
                    if acme and acme not in acme_names:
                        acme_names.append(acme)
                if acme_names:
                    sections.append(
                        "Acme equivalent of competitor product (from mapping): " + "; ".join(acme_names)
                    )
            # When user asked "compare X and Y" and Y is a competitor product, prioritise flipbook and filter to that competitor
            if compare_competitor_names:
                if len(compare_competitor_names) >= 2:
                    sections.append(
                        "User asked to compare two competitor products. Use flipbook facts only for the dimensions asked — neutral table/bullets, no winner or recommendation."
                    )
                else:
                    sections.append(
                        "Compare Acme vs competitor: use the Flipbook block below — name both products and state attributes from context only. "
                        "Neutral facts; no 'better/worse' or service-quality opinions."
                    )
            keys_order = ["competitor_mapping", "competitor_comparison"]
            seen_json_dataset: set = set()
            for key in keys_order:
                for k, rows in json_results.items():
                    if key not in k:
                        continue
                    if not rows:
                        continue
                    if len(resolved_pids) == 1 and resolved_pids[0] and not any(pid in k for pid in resolved_pids if pid):
                        continue
                    if (
                        key == "competitor_mapping"
                        and json_results.get("compare_two_full_retrieval")
                        and full_flipbook_block_added
                    ):
                        continue
                    label = _product_label_from_key(k, id_to_name)
                    if rows:
                        r0 = rows[0]
                        ds = r0.get("dataset", "")
                        if ds and ds not in seen_json_dataset:
                            seen_json_dataset.add(ds)
                            citations.append(_cite_json(r0))
                    if key == "competitor_mapping":
                        for r in rows[:10]:
                            rj0 = r.get("row_json") or r
                            if not isinstance(rj0, dict):
                                continue
                            comps = rj0.get("competitors", [])
                            acme = _acme_label_from_mapping_row(rj0, r) or label
                            if not acme and not comps:
                                continue
                            # Explicit competitor product names: "Brand – Product Name" (include only entries that have a product name)
                            parts = []
                            for c in comps[:8]:
                                brand = (c.get("brand") or "").strip()
                                pname = (c.get("product_name_raw") or c.get("product_name") or "").strip()
                                if brand:
                                    parts.append(f"{brand} – {pname}" if pname else brand)
                            if not parts:
                                continue
                            sections.append(
                                f"Competitor equivalents for {acme} (list product names): " + "; ".join(parts)
                            )
                    elif key == "competitor_comparison":
                        if json_results.get("compare_competitor_vs_acme_full") and json_results.get(
                            "primary_flipbook_comparison"
                        ):
                            continue
                        if full_flipbook_block_added:
                            continue
                        for r in rows[:10]:
                            rj0 = r.get("row_json") or r
                            if not isinstance(rj0, dict):
                                continue
                            # Filter to rows that mention the compared competitor (e.g. "ultima").
                            # "compare Color Smart and AP Tractor": only "ap tractor" may be in the list;
                            # flipbook lists "Tractor Emulsion" — substring match fails, so for compare-two
                            # queries show the full flipbook row (all competitors on that Acme SKU).
                            if compare_competitor_names and not json_results.get("compare_two_full_retrieval"):
                                comps = rj0.get("competitors") or []
                                match = False
                                for c in comps:
                                    pn = (c.get("product_name") or c.get("product_name_raw") or "").strip().lower()
                                    br = (c.get("brand") or "").strip().lower()
                                    blob = f"{pn} {br}"
                                    if not pn and not br:
                                        continue
                                    for cn in compare_competitor_names:
                                        cn_l = (cn or "").strip().lower()
                                        if pn and (cn_l in pn or pn in cn_l):
                                            match = True
                                            break
                                        # e.g. "ap tractor" vs "Tractor Emulsion"
                                        for tok in re.split(RE_NON_ALNUM, cn_l):
                                            if len(tok) >= 4 and tok in blob:
                                                match = True
                                                break
                                        if match:
                                            break
                                    if match:
                                        break
                                if not match:
                                    continue
                            pname = rj0.get("product_name", "") or r.get("product_name") or label
                            warr = rj0.get("warranty") or {}
                            if isinstance(warr, dict):
                                badge = warr.get("badge_text") or ""
                                years = warr.get("duration_years")
                                dur = f"{years} yr" if years else ""
                                warr_str = badge or dur
                            else:
                                warr_str = str(warr)[:50]
                            pos = (rj0.get("positioning") or "")[:120]
                            feats = rj0.get("features") or []
                            feat_str = ", ".join(feats[:5]) if isinstance(feats, list) else ""
                            comps = rj0.get("competitors", [])
                            comp_parts = [f"{c.get('brand')}: {c.get('product_name') or c.get('product_name_raw', '')}" for c in comps[:5]]
                            bits = [b for b in [pname, warr_str, pos, feat_str, "Competitors: " + "; ".join(comp_parts) if comp_parts else ""] if b]
                            sections.append("Flipbook (" + (pname or "product") + "): " + " | ".join(bits)[:500])
            # When we have both (e.g. "compare true look and ultima"): show internal comparison as secondary context only
            if not json_results.get("compare_two_full_retrieval"):
                for k, rows in json_results.items():
                    if k.startswith("internal_comparison_") and rows:
                        for r in rows[:5]:
                            rj = r.get("row_json") or r
                            if isinstance(rj, dict) and (rj.get("text") or rj.get("section")):
                                sections.append(
                                    "Internal comparison (for context only; prefer Flipbook above for Acme vs competitor): "
                                    + (rj.get("text") or rj.get("section", ""))[:400]
                                )
                        break

        elif intent == "WARRANTY_COMPARISON":
            resolved_pids = [str(getattr(p, "baseproduct_id", "") or "") for p in (products or []) if getattr(p, "baseproduct_id", None)]
            keys_order = ["warranty_comparison", "competitor_mapping"]
            seen_json_dataset = set()
            for key in keys_order:
                if key == "competitor_mapping" and json_results.get("compare_two_full_retrieval"):
                    continue
                for k, rows in json_results.items():
                    if key not in k:
                        continue
                    if not rows:
                        continue
                    if len(resolved_pids) == 1 and resolved_pids[0] and not any(pid in k for pid in resolved_pids if pid):
                        continue
                    label = _product_label_from_key(k, id_to_name)
                    if rows:
                        r0 = rows[0]
                        ds = r0.get("dataset", "")
                        if ds and ds not in seen_json_dataset:
                            seen_json_dataset.add(ds)
                            citations.append(_cite_json(r0))
                    if key == "competitor_mapping":
                        for r in rows[:5]:
                            rj0 = r.get("row_json") or r
                            if not isinstance(rj0, dict):
                                continue
                            comps = rj0.get("competitors", [])
                            acme = _acme_label_from_mapping_row(rj0, r) or label
                            parts = []
                            for c in comps[:8]:
                                brand = (c.get("brand") or "").strip()
                                pname = (c.get("product_name_raw") or c.get("product_name") or "").strip()
                                if brand:
                                    parts.append(f"{brand} – {pname}" if pname else brand)
                            if parts:
                                sections.append(f"Competitor equivalents for {acme} (list product names): " + "; ".join(parts))
                    elif key == "warranty_comparison":
                        cap = 2 if json_results.get("compare_two_full_retrieval") else 10
                        for r in rows[:cap]:
                            rj0 = r.get("row_json") or r
                            if not isinstance(rj0, dict):
                                continue
                            pname = rj0.get("product_name") or rj0.get("product_name_raw") or label
                            range_label = rj0.get("row_label") or rj0.get("subbrand") or ""
                            warr = rj0.get("warranty_raw") or ""
                            min_vol = rj0.get("min_volume_eligibility_raw") or ""
                            name_bits = [str(x) for x in (range_label, pname) if x]
                            display_name = " / ".join(name_bits) if name_bits else pname
                            parts = [f"{display_name}: {warr}" if warr else display_name]
                            if min_vol and str(min_vol).upper() not in ("NA", "N/A", ""):
                                parts.append(f"min volume: {min_vol}")
                            sections.append("Warranty (" + label + "): " + "; ".join(parts))
            if rag_chunks and not json_results.get("compare_two_full_retrieval"):
                text_parts = [c.text[:400] for c in rag_chunks[:8] if getattr(c, "text", None)]
                if text_parts:
                    sections.append("Warranty comparison (from documents): " + " ".join(text_parts)[:2000])

        elif intent in ("WARRANTY", "PRODUCT_INFO", "PIS", "PITCH", "CERTIFICATION", "GENERAL"):
            if intent in ("PRODUCT_INFO", "PIS") and "PITCH" in intents:
                continue
            if intent == "PITCH":
                pitch_blocks: List[str] = []
                for k, rows in json_results.items():
                    if not (k.startswith("product_specs_flipbook_") and rows):
                        continue
                    for r in rows[:2]:
                        rj = r.get("row_json") or r
                        if not isinstance(rj, dict):
                            continue
                        pname = (
                            rj.get("product_name")
                            or rj.get("product_name_raw")
                            or r.get("product_name")
                            or id_to_name.get(k.rsplit("_", 1)[-1], "Product")
                        )
                        block = "\n".join(_flipbook_acme_section_lines(rj, str(pname)))
                        if block.strip():
                            pitch_blocks.append(block)
                            citations.append(_cite_json(r))
                feat_lines = _structured_fact_rows_to_lines(
                    [
                        r
                        for k, rows in json_results.items()
                        if k.startswith("structured_facts_") and rows
                        for r in rows
                    ]
                )
                feature_lines = [ln for ln in feat_lines if "feature" in ln.lower() or "coverage" in ln.lower() or "finish" in ln.lower()]
                if pitch_blocks or feature_lines:
                    pitch_section = (
                        "PITCH — product features & benefits (required: build the dealer speech from these; "
                        "loyalty/rewards are secondary only if present below):\n"
                        + "\n".join(pitch_blocks)
                    )
                    if feature_lines:
                        pitch_section += "\n" + "\n".join(feature_lines[:8])
                    sections.append(pitch_section)
            # Flipbook JSON carries coverage/specs when RAG PIS chunks are missing (Qdrant filter or post-filter)
            if intent in ("PRODUCT_INFO", "PIS"):
                if resolved.get("paint_quantity_product_switch_followup"):
                    sections.append(
                        "Follow-up (required): The user is continuing a **paint quantity / coverage** question from their "
                        "previous message. The structured context includes the earlier wall area and the product they "
                        "just named. Answer with **liters needed for that same area** using **this product's** coverage "
                        "from the data (not the previous example product). Briefly restate the area from the prior question "
                        "so the answer is self-contained."
                    )
                if resolved.get("generic_paint_quantity_example"):
                    ex_name = ""
                    if products:
                        p0 = products[0]
                        ex_name = (getattr(p0, "product_name", None) or "").strip()
                    sections.append(
                        "MANDATORY REPLY STRUCTURE: (1) Your **opening paragraph** must say that paint quantity depends on "
                        "**which exact Acme Paints product** they will use, and you must **ask them to name that product** "
                        "(or confirm the example). (2) **Only after that**, give the worked example using **"
                        + (ex_name or "the example product below")
                        + "** with coverage from context, clearly labeled **'For example'** or **'Illustrative example'**. "
                        "Do not open with a heading that only names the example product as if they chose it."
                    )
                if resolved.get("multi_part_paint_query"):
                    sections.append(
                        "MULTI-PART QUESTION (required): The user asked for **both** (a) **how many litres** are needed "
                        "for the stated area/size **and** (b) **how many coats** are required. Answer **both parts** in "
                        "one reply — do not skip the litre calculation. If the product is not pinned, ask which SKU first, "
                        "then give an illustrative litre estimate and state coats from the product datasheet."
                    )
                for _sf_key, rows in _structured_fact_json_entries(json_results):
                    lines = _structured_fact_rows_to_lines(rows, user_query=user_query_for_compare)
                    if not lines:
                        continue
                    sections.append(
                        "Authoritative structured product facts (JSON; prefer over loose document snippets for coverage, dilution, mixing ratio, shades, and bases):\n"
                        + "\n".join(lines)
                    )
                    for r in rows[:3]:
                        citations.append(_cite_json(r))
                    if _sf_key == "structured_facts_query":
                        break
                reverse_rows = json_results.get("reverse_feature_lookup_query") or []
                if reverse_rows:
                    rev_lines = _reverse_feature_lookup_rows_to_lines(reverse_rows)
                    if rev_lines:
                        sections.append(
                            "Product recommendation from structured features (JSON; rank #1 first — name that product in your answer):\n"
                            + "\n".join(rev_lines)
                        )
                        for r in reverse_rows[:3]:
                            citations.append(_cite_json(r))
                for k, rows in json_results.items():
                    if not (k.startswith("product_specs_flipbook_") and rows):
                        continue
                    for r in rows[:2]:
                        rj = r.get("row_json") or r
                        if not isinstance(rj, dict):
                            continue
                        pname = (
                            rj.get("product_name")
                            or rj.get("product_name_raw")
                            or r.get("product_name")
                            or id_to_name.get(k.rsplit("_", 1)[-1], "Product")
                        )
                        specs = rj.get("specs") or []
                        cov_bits = []
                        for s in specs:
                            if not isinstance(s, dict):
                                continue
                            nm = (s.get("name") or "").lower()
                            if "coverage" not in nm and "spread" not in nm:
                                continue
                            raw = (s.get("value_raw") or "").strip()
                            vm = s.get("value_min")
                            vx = s.get("value_max")
                            u = (s.get("unit") or "").strip()
                            coats = s.get("coats")
                            note = (s.get("note") or "").strip()
                            sname = (s.get("name") or "Coverage").strip()
                            if raw:
                                cov_bits.append(f"{sname}: {raw}")
                            elif vm is not None:
                                rng = f"{vm}-{vx}" if vx is not None else str(vm)
                                bit = f"{sname}: {rng} {u}".strip()
                                if coats:
                                    bit += f" ({coats} coats)"
                                if note:
                                    bit += f". {note}"
                                cov_bits.append(bit)
                        if cov_bits:
                            sections.append(
                                "Authoritative product specs (flipbook; use for how much paint / coverage): **"
                                + str(pname)
                                + "** - "
                                + " | ".join(cov_bits[:6])
                            )
                            citations.append(_cite_json(r))
            # WARRANTY: include supplement / flipbook structured facts (router may set structured_facts_query).
            if intent == "WARRANTY":
                for _sf_key, rows in _structured_fact_json_entries(json_results):
                    lines = _structured_fact_rows_to_lines(rows, user_query=user_query_for_compare)
                    if not lines:
                        continue
                    sections.append(
                        "Authoritative structured product facts (JSON; prefer for warranty years, coverage, dilution, mixing ratio):\n"
                        + "\n".join(lines)
                    )
                    for r in rows[:3]:
                        citations.append(_cite_json(r))
                    if _sf_key == "structured_facts_query":
                        break
            # Prefer JSON warranty_comparison when available for warranty (e.g. Calista Ever Stay has no dedicated PDF but is in warranty comparison JSON)
            has_warranty_json = intent == "WARRANTY" and (
                any(k.startswith("warranty_comparison_") and rows for k, rows in json_results.items())
                or any(
                    k.startswith("structured_facts_") and rows
                    for k, rows in json_results.items()
                )
            )
            if intent == "WARRANTY" and has_warranty_json:
                for k, rows in json_results.items():
                    if not k.startswith("warranty_comparison_") or not rows:
                        continue
                    label = _product_label_from_key(k, id_to_name)
                    for r in rows[:5]:
                        rj = r.get("row_json") or r
                        if not isinstance(rj, dict):
                            continue
                        pname = rj.get("product_name") or rj.get("product_name_raw") or label
                        range_label = rj.get("row_label") or rj.get("subbrand") or ""
                        warr = rj.get("warranty_raw") or ""
                        min_vol = rj.get("min_volume_eligibility_raw") or ""
                        if warr or min_vol:
                            name_bits = [str(x) for x in (range_label, pname) if x]
                            display_name = " / ".join(name_bits) if name_bits else pname
                            parts = [f"{display_name}: {warr}" if warr else display_name]
                            if min_vol and str(min_vol).upper() not in ("NA", "N/A", ""):
                                parts.append(f"min volume for eligibility: {min_vol}")
                            sections.append("Warranty (" + label + "): " + "; ".join(parts))
                            citations.append(_cite_json(r))
                            break
            # For GENERAL or PRODUCT_INFO, prefer catalog hierarchy when present; do not mix in RAG
            use_rag = rag_chunks and (intent != "WARRANTY" or not has_warranty_json)
            if hierarchy_data and intent in ("GENERAL", "PRODUCT_INFO") and not suppress_hierarchy_for_specific_answer:
                use_rag = False
            if use_rag:
                # WARRANTY / CERTIFICATION: tables and multi-page facts must not be trimmed away (e.g. SRI rows on page 3).
                _heavy_rag = intent in ("WARRANTY", "CERTIFICATION") and not (
                    intent == "WARRANTY" and warranty_summary_only
                )
                max_chunks = 15 if _heavy_rag else 5
                if intent == "PITCH":
                    max_chunks = 8
                if intent == "WARRANTY":
                    if warranty_summary_only:
                        max_chunks = 4
                        max_char_per_chunk = 450
                        cap_total = 1400
                    else:
                        max_char_per_chunk = 600
                        cap_total = 4500
                elif intent == "CERTIFICATION":
                    max_char_per_chunk = 4500
                    cap_total = 8000
                elif intent == "PITCH":
                    max_char_per_chunk = 900
                    cap_total = 4000
                else:
                    max_char_per_chunk = 400
                    cap_total = 1500
                rag_slice = rag_chunks[:max_chunks]
                if intent == "WARRANTY" and warranty_summary_only:
                    try:
                        from backend.app.warranty_query import rag_warranty_chunk_is_schedule_table

                        rag_slice = [
                            c
                            for c in rag_slice
                            if not rag_warranty_chunk_is_schedule_table(getattr(c, "text", None) or "")
                        ]
                    except Exception:
                        pass
                text_parts = [c.text[:max_char_per_chunk] for c in rag_slice if getattr(c, "text", None)]
                if text_parts:
                    rag_products = list({getattr(c, "product_name", None) or "" for c in rag_slice if getattr(c, "product_name", None)})
                    rag_label = ", ".join(filter(None, rag_products))[:80] if rag_products else ""
                    if intent == "CERTIFICATION":
                        cert_mid = f" – {rag_label}" if rag_label else ""
                        prefix = "Certification (from documents we have)" + cert_mid + ": "
                    elif intent == "WARRANTY" and warranty_summary_only:
                        prefix = (
                            f"Warranty highlights ({rag_label}) — use for maximum period and key conditions only; "
                            "ignore replacement-cost year tables in excerpts: "
                            if rag_label
                            else "Warranty highlights — headline period and key conditions only: "
                        )
                    else:
                        prefix = (
                            f"Product brochure / PIS ({rag_label}) — features & benefits for pitch: "
                            if intent == "PITCH" and rag_label
                            else (f"Information ({rag_label}): " if rag_label else "Information: ")
                        )
                    sections.append(prefix + " ".join(text_parts)[:cap_total])

    llm_sections = list(sections)
    if incomplete:
        llm_sections.append("(Not found: " + "; ".join(incomplete[:5]) + ")")

    # Sections are LLM context only — never expose raw catalog/prompt instructions to the user.
    user_response = "" if llm_sections else _no_answer_fallback()
    if not user_response.strip() and llm_sections and intents == ["PRICING"]:
        pricing_bits = [
            s for s in llm_sections if isinstance(s, str) and "pricing" in s.lower()
        ]
        if pricing_bits:
            user_response = pricing_bits[0]

    # One entry per logical source label (e.g. many pricing_* keys all map to pricing_dpl / pricing_mrp)
    try:
        from backend.src.generation.llm_service import merge_page_citation_strings

        citations = merge_page_citation_strings(citations)
    except Exception:
        pass
    citations = list(dict.fromkeys(citations))

    return {
        "response": user_response,
        "citations": citations,
        "sections": llm_sections,
        "incomplete": incomplete,
    }
