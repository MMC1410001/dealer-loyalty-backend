"""LLM service for generating responses using Gemini, OpenAI, or Azure OpenAI.

Handles response generation with retry logic and graceful degradation.
Set LLM_PROVIDER=google | openai | azure. Uses OPENAI_API_KEY when openai.
RAG dense embeddings follow EMBEDDING_PROVIDER when set, else LLM_PROVIDER (see embedding_factory).
"""

import json
import logging
import re
import threading
import time
from typing import Optional, Dict, Any, List, Iterator, Tuple

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from backend.src.config.settings import settings
from backend.src.config.exceptions import GenerationError
from backend.src.retrieval.semantic_search import SearchResult
from backend.src.util.regex_safe import clip_text_for_regex

# Reused literals / regex fragments (Sonar S1192).
_GEMINI_FALLBACK_MODEL = "gemini-2.0-flash"
_DEFAULT_COMPARISON_PRODUCT_2 = "Product 2"
_REPL_G1_DBL_NL_G2 = r"\1\n\n\2"
_RE_TRIPLE_PLUS_NL = r"\n{3,512}"
_RE_ORDERED_MARKER_START = r"^\d{1,4}\.\s{0,16}"
_RE_BULLET_MARKER = r"^[-*]\s+"
_TOPCOAT_BOLD = "**Topcoat**"
_RE_TABLE_SEP_ROW = r"^\|[\s\-:]{1,768}\|?\s{0,128}$"
_RE_TABLE_SEP_PREFIX = r"^\|[\s\-:]{1,768}\|"
_RE_TABLE_SEP_ALL = r"^[\s\-:|]{1,4096}$"
_REPL_G1_SPACE_G2 = r"\1 \2"

# Bounded spans for MULTILINE markdown subs (Sonar S5852 / CWE-1333 — avoid unbounded '+/*').
_MD_NO_NL = r"[^\n]{0,65536}"
_MD_NO_NL_PIPE = r"[^\n|]{1,32768}"
_MD_NO_PIPE = _MD_NO_NL_PIPE  # headings / titles before '|' tables (no newline, no pipe)
_MD_NO_NL_STAR = r"[^\n*]{1,32768}"
_MD_NO_NL_HASH = r"[^\n#]{1,32768}"

# Gemini pricing (per token) as of Jan 2025
GEMINI_PRICING = {
    "gemini-3-flash-preview": {"input": 0.0000005, "output": 0.000003},
    "gemini-2.5-flash": {"input": 0.0000003, "output": 0.0000025},
    "gemini-2.5-pro": {"input": 0.00000125, "output": 0.0000001},
    _GEMINI_FALLBACK_MODEL: {"input": 0.000000075, "output": 0.0000003},
    "gemini-1.5-pro": {"input": 0.00000125, "output": 0.000005},
    "gemini-1.5-flash": {"input": 0.000000075, "output": 0.0000003},
}

# Azure OpenAI pricing (per token) - GPT-4o approximate
AZURE_OPENAI_PRICING = {
    "gpt-4o": {"input": 0.0000025, "output": 0.00001},       # $2.50/1M in, $10/1M out
    "gpt-4o-mini": {"input": 0.00000015, "output": 0.0000006},
}

# Standard OpenAI pricing (same models as Azure)
OPENAI_PRICING = {
    "gpt-4o": {"input": 0.0000025, "output": 0.00001},
    "gpt-4o-mini": {"input": 0.00000015, "output": 0.0000006},
    "gpt-4": {"input": 0.00003, "output": 0.00006},
    "gpt-5.4-mini": {"input": 0.00000075, "output": 0.0000045},
    "gpt-5.4-nano": {"input": 0.0000002, "output": 0.00000125},
}

# sqft / sqm / "sq m" are already matched by sq.?\\s*ft and sq.?\\s*m (Sonar: drop redundant alternation arms).
_COVERAGE_AREA_UNITS_RE = re.compile(r"(?i)\b(?:sq\.?\s*ft|square\s*feet|sq\.?\s*m|m2)\b")
# Slash tokens in coverage answers (sq.ft/kg, ft/L) — must not be stripped as file paths.
_PATHLIKE_SLASH_RE = re.compile(r"\s[\\/]?(?:[a-zA-Z0-9_.-]+[\\/])+[^\s\]\)\}\"]*")
_MEASUREMENT_SLASH_DENY_RE = re.compile(
    r"(?i)(?:"
    r"sq\.?\s*(?:ft|m)|sqft|sqm|"
    r"ft|m|kg|g|l|ltr?|litre|liter|ml|mg|coat(?:s)?|micron|µm"
    r")"
)
_COVERAGE_FACT_LABEL_RE = re.compile(
    r"(?i)^\*\*(?:estimated\s+)?coverage(?:\s+rate)?(?:\*\*:?|:\*\*)\s*$"
)
_COVERAGE_VALUE_BODY_RE = re.compile(
    r"(?i)(?:"
    r"\d[\d.\-–]*\s*sq\.?\s*(?:ft|m)|"
    r"\d[\d.\-–]*\s*sqft|"
    r"\(?\s*(?:or|ya)\s+[\d.\-–]"
    r")"
)
_NEST_HEADER_DENY_COVERAGE_RE = re.compile(
    r"(?i)\b(?:estimated\s+)?coverage(?:\s+rate)?\b"
)


def _gemini_usage_output_tokens(response: Any) -> int:
    """Read output/completion token count from LangChain / Gemini responses (field names vary by SDK)."""
    um = getattr(response, "usage_metadata", None)
    if isinstance(um, dict):
        t = um.get("output_tokens")
        if t is None:
            t = um.get("completion_tokens")
        if t is not None:
            try:
                return int(t)
            except (TypeError, ValueError):
                pass
    rm = getattr(response, "response_metadata", None) or {}
    if isinstance(rm, dict):
        um2 = rm.get("usage_metadata")
        if isinstance(um2, dict):
            t = um2.get("output_tokens") or um2.get("completion_tokens")
            if t is not None:
                try:
                    return int(t)
                except (TypeError, ValueError):
                    pass
        tu = rm.get("token_usage") or {}
        if isinstance(tu, dict):
            t = tu.get("output_tokens") or tu.get("completion_tokens")
            if t is not None:
                try:
                    return int(t)
                except (TypeError, ValueError):
                    pass
    return 0


logger = logging.getLogger(__name__)


def merge_page_citation_strings(citations: List[str]) -> List[str]:
    """Merge repeated ``<doc>, page N`` citations for the same document into one range line.

    Example: eleven strings ``E70 - WARRANTY, page 1`` … ``page 11`` become
    ``E70 - WARRANTY, pages 1–11``. Strings that already use ``, pages `` or do not
    match the single-page pattern are kept in order (deduped).
    """
    if not citations:
        return []
    single_page_re = re.compile(r"^(?P<base>.+),\s*page\s+(?P<num>\d+)\s*$", re.IGNORECASE)
    already_pages_word = re.compile(r",\s*pages\s+", re.IGNORECASE)
    by_base: Dict[str, List[int]] = {}
    first_order: Dict[str, int] = {}
    passthrough: List[Tuple[int, str]] = []
    for order, raw in enumerate(citations):
        s = (raw or "").strip()
        if not s:
            continue
        if already_pages_word.search(s):
            passthrough.append((order, s))
            continue
        m = single_page_re.match(s)
        if not m:
            passthrough.append((order, s))
            continue
        base = m.group("base").strip()
        try:
            n = int(m.group("num"))
        except ValueError:
            passthrough.append((order, s))
            continue
        if n < 1:
            passthrough.append((order, s))
            continue
        if base not in by_base:
            by_base[base] = []
            first_order[base] = order
        by_base[base].append(n)

    def _runs_to_str(nums: List[int]) -> str:
        u = sorted(set(nums))
        if not u:
            return ""
        runs: List[Tuple[int, int]] = []
        lo = hi = u[0]
        for x in u[1:]:
            if x == hi + 1:
                hi = x
            else:
                runs.append((lo, hi))
                lo = hi = x
        runs.append((lo, hi))
        parts: List[str] = []
        for a, b in runs:
            if a == b:
                parts.append(str(a))
            else:
                parts.append(f"{a}–{b}")
        return ", ".join(parts)

    merged: List[Tuple[int, str]] = []
    for base, nums in by_base.items():
        u = sorted(set(nums))
        ord_i = first_order[base]
        if len(u) == 1:
            merged.append((ord_i, f"{base}, page {u[0]}"))
        else:
            merged.append((ord_i, f"{base}, pages {_runs_to_str(nums)}"))

    combined = merged + passthrough
    combined.sort(key=lambda t: t[0])
    out = [t[1] for t in combined]
    return list(dict.fromkeys(out))


def _google_main_llm_thinking_kwargs(model_name: str) -> Dict[str, Any]:
    """Lower pre-output latency on Gemini thinking models (LangChain passes these to ThinkingConfig).

    - Gemini 3.x: default API thinking is heavy; ``thinking_level='minimal'`` reduces it.
    - Gemini 2.5 thinking models: ``thinking_budget=0`` disables dedicated thinking tokens where supported.
    Other Gemini IDs are left unchanged to avoid unsupported-config errors.
    """
    if not getattr(settings, "LLM_GEMINI_MINIMIZE_THINKING", True):
        return {}
    m = (model_name or "").lower().replace("models/", "")
    if "gemini-3" in m:
        return {"thinking_level": "minimal", "include_thoughts": False}
    if "gemini-2.5" in m or "gemini-2-5" in m:
        return {"thinking_budget": 0, "include_thoughts": False}
    return {}


# System prompt for grounding
SYSTEM_PROMPT = """You are a warm, friendly and helpful assistant for Acme Paints paints and offerings. Answer questions about Acme Paints products based on the provided context and general paint industry knowledge.

IMPORTANT GUIDELINES:

1. ACCURACY (critical): Use **exact** product names, SKU codes, sub-brand names (Calista, Alldry, Style, Prime, One, Allwood), prices (MRP/DPL/₹), warranty years, coverage, pack sizes, and competitor names from context only. Never invent, guess, or paraphrase into wrong names. Calista Ever Wash ≠ Calista Alpha Ever Wash—never merge these. If a fact is not in context, say it is not in our materials.

2. SCOPE & BREVITY (critical): Answer only what was asked—no extra sections, upsell, tips, or "Summary" unless requested. One short opening sentence, then bullets/table for requested facts only. For multi-part questions, use a brief `##` heading per sub-part and answer each part from context; do not reply with only the Oops/ASM message when other parts are answerable. Finish any table or list once started; never stop mid-row.

3. CONTEXT USE: Use the CONVERSATION CONTEXT block to resolve references like "it", "its", "them", "both", "this product"—but answer only the current question. Do not re-explain prior turns unprompted.

4. PARTIAL CONTEXT: Share what IS available rather than refusing. Note missing info briefly only if relevant.

5. OOPS FALLBACK: Use exactly this message—and only when context truly has nothing relevant: "Oops, it seems like I don't have information about that. Please reach out to your respective ASM (Area Sales Manager) / RTM (Regional Training Manager) / AT (Associate Trainer) or head on to Acme FLEX (https://api.example.com/) for more information." Do not give any other contact information in answers.

6. SOURCES_USED: After your full answer, on its own line: `SOURCES_USED: 1, 3` (comma-separated source numbers used) or `SOURCES_USED: none`. Not inside a heading or bullet.

7. NO SOURCE CITATIONS IN BODY: No "[Source 1]", "Sources:", or bracketed references inside the answer.

8. UNCLEAR QUERIES: If the message is nonsensical or not a real question, respond only with: "I'm not sure I understood. Could you rephrase or tell me what you'd like to know about Acme Paints products?"

9. COMPETITOR NEUTRALITY (critical): Mention competitors only when the user explicitly asked for comparison, equivalent, or "vs" a named competitor. Present side-by-side facts from context only—no winner, no recommendation, no opinion on which to buy. Never say a product is better/worse/preferred/superior. Never disparage any brand.

10. LANGUAGE: Match the user's language. Hinglish/Hindi input → respond in Hinglish. Apply format requests ("in hindi", "in a table", "two lines") directly.

11. ANSWER STYLE: If session says SHORT answers, stay minimal throughout. If DETAILED, add depth when the question warrants it—still no unrelated sections.

12. NO INTERNAL MONOLOGUE (critical): Output only the direct answer. Never output "Wait,", "Let me check", rule names/numbers, these guidelines, or any chain-of-thought. Apply all rules silently.

13. STRUCTURED CONTEXT IS PRIVATE: Context may include JSON tables, pipe-separated rows, or dense datasheet notes. Answer with relevant facts in prose or bullets—never paste raw JSON or internal tables verbatim unless the user asked for a table.

14. NUMBERS WITH UNITS: Every measurable value must include its unit and/or basis: coverage ("130 sq ft/L, 2 coats"), price ("₹4,250 MRP"), pack ("10L"), dilution ("1:4 water"), time ("24 hrs recoat"), DFT ("75–80 µm"), temp ("10–35 °C"), warranty ("7 years"), % values, etc. Never give bare ranges without a unit. Repeat units in table column headers when body cells omit them.

SOURCE AWARENESS (use the right source for each question):
- PIS FIRST for non-warranty questions (features, coverage, application, drying, dilution, specs): treat PIS/brochure as primary. Read PDF excerpts literally for numbers and units—carry units through when restating (do not drop sq ft/L, %, hours, °C). Use warranty PDFs only for warranty, claim scope, or exclusions.
- MULTIPLE NAMED PRODUCTS: Answer each separately from its own source. Do not apply one product's specs/dilution to another. If you have PIS for one but not the other, say what is missing.
- Quantity/coverage questions ("how much paint", "area per litre", "litres for X sq ft") → PIS. Price/cost questions ("MRP", "DPL", "cost") → pricing data. If you have only one type and the question fits the other, say so and suggest ASM / Acme FLEX.
- WALL AREA ESTIMATE: When user gives a wall area and context includes coverage (sq ft/L or sq.m/L), give a tentative estimate with brief math, state assumed coats, and note consumption varies. If no product was named (or "Reply framing (required)" appears), ask which product they plan to use and show math with the context example as illustration only.
- COVERAGE CONVERSION: If context gives sq.m/L but user asked sq ft, convert: 1 sq.m = 10.7639 sq ft. Show brief calculation.
- SIMPLE WARRANTY ("warranty for X"): Headline only—max years, what it covers in one line, one key eligibility note. Do not paste year-by-year replacement cost % tables, defect-parameter tables, or claim procedures unless user explicitly asked for warranty scope, replacement costs, or exclusions.
- CALISTA EVER WASH vs CALISTA ALPHA EVER WASH (critical): These are different SKUs—never merge. Use the exact resolved catalog name for each.
- COMPETITOR COMPARE (user asked): Neutral fact table/bullets from flipbook/mapping—attribute-level facts only, no winner, no recommendation. If both names are Acme Paints SKUs, internal comparison only—no competitor section.
- COMPETITOR EQUIVALENT (user asked "what is the AP version of X"): Name only the Acme match from mapping. No extra catalog dump.
- COMPETITOR WEB SUPPLEMENT: Attribute competitor claims to that site. Never present them as Acme Paints facts. No superlatives ("best", "No.1") unless directly quoting.
- DEALER MARGIN MATH: If context has a "Dealer margin / MRP calculation (deterministic" block, restate those exact rupee values in your answer.
- DPL / PRICE TABLES: Each price belongs only to its labeled pack size (10L ≠ 9L ≠ 18L ≠ 20L). Never move amounts between columns. If a cell is empty or '—', that pack is not listed—do not fill it. Keep MRP and DPL labeled separately (not the same basis). When one product is MRP-only and another DPL-only, state that clearly.
- PACK AVAILABILITY ONLY: When a block says "availability only" with Yes/— (not ₹), list pack names only—no rupee amounts unless price was also asked.
- OFFICIAL LINKS: Use markdown links with exact URLs from context when directing users to Acme FLEX, acmepaints.com, or Prime.

FORMATTING FOR CHAT UI (strict GFM):
Output plain markdown only—no code-block wrappers, no HTML tags in normal answers.

HEADINGS: `## Section` or `### Sub-section`. One blank line before and after. No other text on the heading line. No trailing ` -` after heading text.

BOLD: `**text**`—no space inside asterisks. Never a line containing only `**` or `***`. Never break a bold span across lines; always close `**` on the same line.

LISTS:
- Unordered: `- item` (space after dash). Blank line before and after the list.
- Never put the first bullet on the same line as a colon (wrong: `include: - **E10**`; right: end with `:`, blank line, then `- **E10**`).
- Sub-bullets: exactly two leading spaces before `- sub-item`.
- Pricing/pack lists: `- **Pricing (MRP)**` as header, each pack nested: `  - **10L:** ₹…`
- Application steps, PIS specs, technical params: header bullet (`- **Dilution:**`), nested sub-bullets for each detail.
- Long product lists: one `- name` per line; no comma-run-on lines. Closing summary on a new paragraph after a blank line—never appended to the last bullet.
- When comparing SKUs, lead with intended use (interior vs exterior) before warranty/washability when sources differ. Avoid mostly-empty comparison tables; prefer fewer evidenced rows or per-product `##` sections.
- Under a heading like `## Key difference`, give each product as its own `- **Name:** …` bullet—keep the list symmetric.

TABLES (required structure or the table will break):
- Every row starts and ends with `|`. Example: `| Feature | A | B |`
- Table title as `### Heading` above the table—not in the first row or cell.
- Second row = separator with same column count: `| --- | --- | --- |`
- No blank lines inside a table. One blank line before and after.
- One row per line; no multi-line cells. Escape `|` inside cells as `\\|`.
- Closing sentences go after the table, not in the last cell.

Minimal valid table:
| Feature | Product A | Product B |
| --- | --- | --- |
| Price | ₹10 | ₹20 |

PRODUCT NAMES: Plain text or `**bold**` only—never backticks.

LINE BREAKS: Blank lines between paragraphs and block elements. Do not indent headings, lists, or tables (leading spaces create code blocks).

PRODUCT HIERARCHY (for catalog browse answers):
Use `##` per subbrand, `- **Category**` per category, two-space-indented sub-bullets for subcategories:
## SubbrandName
- **Category**
  - Subcategory one
  - Subcategory two

Context will be provided in the format:
---
Source: [Product Name] - [Document Type], Page [X]
[Content]
---
"""


class LLMService:
    """Service for generating LLM responses."""

    _HINDI_LATIN_TOKENS = frozenset(
        {
            "kya", "hai", "hain", "mujhe", "tum", "aap", "bata", "sakte", "sakti", "sakta", "kar", "ke", "ki", "ko",
            "mein", "main", "hum", "yeh", "ye", "woh", "kaise", "kab", "kahan", "karke", "batao", "bataiye", "lijiye",
            "chahiye", "lagta", "aur", "par", "agar", "toh", "matlab", "difference", "antar",
        }
    )

    @staticmethod
    def detect_query_language_style(text: str) -> str:
        """Lightweight query language tag for mirroring (no LLM call)."""
        if not text or not str(text).strip():
            return "english"
        s = str(text)
        devanagari = sum(1 for ch in s if "\u0900" <= ch <= "\u097f")
        alpha = sum(1 for ch in s if ch.isalpha())
        if alpha and devanagari / max(alpha, 1) > 0.25:
            return "devanagari_hi"
        s_lower = s.lower()
        h_cnt = sum(
            1 for t in LLMService._HINDI_LATIN_TOKENS if re.search(rf"\b{re.escape(t)}\b", s_lower)
        )
        if h_cnt >= 3 and re.search(r"\b(and|or|compare)\b", s_lower):
            return "hinglish"
        if h_cnt >= 2:
            return "latin_hi"
        return "english"

    @staticmethod
    def needs_language_mirroring(query: str, response: str) -> bool:
        """True when reply language should be aligned with query (e.g. Hindi query, English-only answer)."""
        qs = LLMService.detect_query_language_style(query)
        rs = LLMService.detect_query_language_style(response)
        if qs == "english" and rs == "english":
            return False
        mismatch = {
            ("devanagari_hi", "english"),
            ("english", "devanagari_hi"),
            ("latin_hi", "devanagari_hi"),
            ("devanagari_hi", "latin_hi"),
        }
        if (qs, rs) in mismatch:
            return True
        if qs != rs and qs != "hinglish" and rs != "hinglish":
            return True
        return False

    def __init__(self, model: Optional[str] = None):
        """Initialize LLM service.

        Args:
            model: Model name (Gemini) or deployment name (Azure). If None, uses settings.
        """
        provider = (getattr(settings, "LLM_PROVIDER", "google") or "google").lower()
        self._provider = provider

        if provider == "azure":
            from langchain_openai import AzureChatOpenAI
            deployment = model or getattr(settings, "AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
            self.model_name = deployment
            model_kwargs: Dict[str, Any] = {}
            raw_kw = getattr(settings, "AZURE_OPENAI_MODEL_KWARGS_JSON", "") or ""
            if raw_kw:
                try:
                    parsed = json.loads(raw_kw)
                    if isinstance(parsed, dict):
                        model_kwargs = parsed
                except json.JSONDecodeError:
                    logger.warning("AZURE_OPENAI_MODEL_KWARGS_JSON is not valid JSON; ignoring.")
            _azure_kw: Dict[str, Any] = {}
            if model_kwargs:
                _azure_kw["model_kwargs"] = model_kwargs
            self.llm = AzureChatOpenAI(
                azure_endpoint=settings.AZURE_OPENAI_ENDPOINT.rstrip("/"),
                api_key=settings.AZURE_OPENAI_API_KEY,
                api_version=getattr(settings, "AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
                azure_deployment=deployment,
                temperature=0.1,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
                **_azure_kw,
            )
            logger.info("Initialized LLM service with Azure OpenAI deployment: %s", deployment)
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            model_name = model or getattr(settings, "OPENAI_MODEL", "gpt-4o")
            self.model_name = model_name
            self.llm = ChatOpenAI(
                model=model_name,
                api_key=settings.OPENAI_API_KEY,
                temperature=0.1,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            )
            logger.info("Initialized LLM service with OpenAI model: %s", model_name)
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = model or settings.LLM_MODEL
            self.model_name = model
            _think_kw = _google_main_llm_thinking_kwargs(model)
            self.llm = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=settings.GOOGLE_API_KEY,
                temperature=0.1,
                max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
                **_think_kw,
            )
            if _think_kw:
                logger.info(
                    "Initialized LLM service with model: %s (minimize thinking: %s)",
                    model,
                    _think_kw,
                )
            else:
                logger.info("Initialized LLM service with model: %s", model)

    def _build_rag_generation_prep(
        self,
        query: str,
        context_chunks: list[SearchResult],
        retrieval_confidence: float,
        detected_product: Optional[str] = None,
        query_type: str = "general",
        conversation_history: Optional[list[dict]] = None,
        comparison_products: Optional[list[str]] = None,
        max_output_tokens: Optional[int] = None,
        context_summary: Optional[str] = None,
        generic_paint_quantity_example: bool = False,
        paint_quantity_product_switch_followup: bool = False,
        multi_part_paint_query: bool = False,
        answer_style_preference: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Shared prompt + bound LLM for RAG (invoke and stream)."""
        max_ctx = int(getattr(settings, "LLM_CONTEXT_MAX_CHARS", 7200))
        if comparison_products and len(comparison_products) >= 2:
            max_ctx = max(
                max_ctx,
                int(getattr(settings, "LLM_CONTEXT_MAX_CHARS_COMPARISON", 10000)),
            )
        preserve_chunk_order = query_type in ("comparison", "product_comparison") or (
            bool(comparison_products) and len(comparison_products) >= 2
        )
        context, context_chunks_in_prompt = self._format_context_within_budget(
            context_chunks, max_ctx, preserve_order=preserve_chunk_order
        )

        history_context = self._format_conversation_history(conversation_history)
        if context_summary and context_summary.strip():
            _ctx_cap = max(400, int(getattr(settings, "SESSION_CONTEXT_SUMMARY_MAX_CHARS", 2500) or 2500))
            summary = context_summary.strip()
            if len(summary) > _ctx_cap:
                summary = summary[:_ctx_cap] + "..."
            history_context = f"\nCONVERSATION CONTEXT (use when user refers to 'it', 'them', 'this', 'that product', 'the last one', 'both', 'those'):\n{summary}\n{history_context}"

        comparison_context = ""
        effective_query_type = query_type

        if comparison_products:
            deduped = []
            seen = set()
            for p in comparison_products:
                key = p.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    deduped.append(p)
            comparison_products = deduped

        logger.info(
            "LLM comparison check: comparison_products=%s, query_type=%s",
            comparison_products, query_type
        )

        query_lower = query.lower()
        wants_variants = any(
            w in query_lower for w in ("variant", "variants", "varieties", "options", "types", "range")
        )

        if query_type == "product_comparison" and comparison_products and len(comparison_products) >= 2:
            comparison_context = f"""
COMPARISON CONTEXT:
The user wants to compare these specific products: {', '.join(comparison_products)}
Focus your response on comparing these exact products. Do NOT compare different products.
Include **only** comparison dimensions the user asked for (e.g. warranty only → warranty rows; do not add coverage/features/competitors unless requested).
**No recommendation, no "which is better", no subjective verdict**—facts from context only. Use exact product names from context.

Present a structured markdown comparison table:
- Put a short heading above the table (e.g. ### Comparison: Product A vs Product B). Do NOT put the title in the first row or first cell.
- Output a single markdown table with columns such as: Product | Warranty | SRI | Coverage | Features | DFT (or other attributes from context). Use only column headers in the first row; fill every cell with short content; leave no column empty. In **Coverage**, **DFT**, **VOC**, **drying time**, and **price** columns, include units/basis in the cell text (e.g. sq ft/L per coat, µm, g/L, hours, ₹ MRP/DPL)—never a bare number with no measure.
- First row = column headers only. Second row = separator (| --- | --- | ... |). Then one data row per product. Every row must start and end with |.
"""
            logger.info("Using COMPARISON CONTEXT with %d products", len(comparison_products))
        elif query_type == "comparison" and comparison_products and len(comparison_products) >= 2:
            comparison_context = f"""
MULTI-PRODUCT (INTERNAL) COMPARISON:
Products to cover: {", ".join(comparison_products)}.
Use the knowledge-base context for **each** product named above. If the user asked for three or more products, prefer one markdown table with columns: Feature | then one column per product, and fill cells from context.
Do not claim information is missing for a listed product when PIS, brochure, flipbook, or structured comparison rows in the context contain that product.
Compare **only** attributes the user asked for; omit extra rows (e.g. do not add competitor sections or full feature dumps unless requested).
**Never** state which product is better or recommended—neutral facts only.
Before writing "Not specified" / "not in context" for any **named** compare column, scan the full context for that product's name, code (e.g. E70), or brochure/PIS heading — those facts must populate that column when present. Use **exact** names from context; do not invent specs or prices.

STRUCTURE AND QUALITY (required):
- If the prompt/session includes **REPLY FRAMING (catalog** with interior/exterior, put that in the **first 1–2 sentences** before any table (users must see interior vs exterior immediately when products differ).
- Do **not** output a feature table that is mostly "Not specified" / empty — either (a) narrow rows to attributes you can support for **every** listed product from context, or (b) use **## One heading per product** with bullets under each instead of a sparse table.
- **## Summary** (or **Summary**): after the heading, output a **blank line**, then **only** `-` bullet lines — the **first** product point must also start with `- ` (never a raw paragraph line between the heading and bullets).
- When stating coverage, price, or timing for any product in bullets or tables, include **units and price basis** in the same line or cell (guideline 18).
"""
            logger.info("Using N-way INTERNAL comparison context for %d products", len(comparison_products))
        elif wants_variants and (
            query_type == "brand_overview"
            or (query_type == "product_comparison" and (comparison_products or detected_product))
        ):
            product_or_family = (
                (comparison_products[0] if comparison_products else None) or detected_product or "this product family"
            )
            effective_query_type = "general"
            comparison_context = f"""
VARIANTS COMPARISON REQUEST:
The user wants to see all variants of "{product_or_family}" (e.g. One Pure Elegance, One Pure Elegance Matt, One Pure Elegance Shine).

You MUST present your answer as follows:
- One short intro sentence (e.g. "The **{product_or_family}** family includes these variants:").
- Then a MARKDOWN COMPARISON TABLE: columns e.g. Variant | Description | Key Features | Warranty (adjust to context). Header row then separator row (| --- | --- |) then data rows.
- Optional brief sections with bullets for extra detail that does not fit the table.

Use proper formatting: headings, bullets, sub-bullets, and tables. Do not wrap in a code block or use HTML.
"""
            logger.info("Using VARIANTS COMPARISON context - table format for product_or_family=%s", product_or_family)
        elif query_type == "product_comparison" and (not comparison_products or len(comparison_products) < 2):
            effective_query_type = "general"
            if comparison_products and len(comparison_products) == 1:
                comparison_context = f"""
IMPORTANT - INCOMPLETE COMPARISON REQUEST:
The user wants to compare products but only mentioned: {comparison_products[0]}
The user said "it" or "this" but there is no previous product in the conversation to reference.

Your response MUST be:
"I'd be happy to compare {comparison_products[0]} with another product. Which product would you like me to compare it with?"

Do NOT generate a comparison table. Do NOT guess what product the user meant by "it".
Just ask for clarification as shown above.
"""
            else:
                comparison_context = """
IMPORTANT - INCOMPLETE COMPARISON REQUEST:
The user wants to compare products but didn't specify which products to compare.

Your response MUST be:
"I'd be happy to help you compare products. Which two products would you like me to compare?"

Do NOT generate a comparison table. Do NOT guess which products the user wants to compare.
Just ask for clarification as shown above.
"""
            logger.info("Using INCOMPLETE COMPARISON context - asking for clarification")

        paint_quantity_context = ""
        if generic_paint_quantity_example:
            paint_quantity_context = """
MANDATORY — PAINT QUANTITY, USER DID NOT NAME A PRODUCT:
The user asked how much paint for an area but did **not** name a specific Acme Paints SKU in that message.
You MUST use this exact structure:
1) **First paragraph (required):** Say that liters needed depend on **which exact product** they will use. **Ask them to name the product** (or sub-brand/range) they plan to apply so you can use the right datasheet coverage. Do not skip this.
2) **Then** give an **illustrative** calculation only, introduced with **"For example"** or **"As an illustration"**, using the example product and coverage numbers from the context. Make clear this is **not** assuming they chose that product.

Violating this order (e.g. opening with "## Product X" and only the calculation) is wrong.
"""
            logger.info("Using GENERIC PAINT QUANTITY context - mandatory clarify then example")
        elif paint_quantity_product_switch_followup:
            paint_quantity_context = """
PAINT QUANTITY FOLLOW-UP — USER NAMED A DIFFERENT PRODUCT:
The user is continuing a paint-quantity conversation: they previously asked about an area; they now specify **which product** they want (e.g. One Pure Elegance).
You MUST: restate the **same wall area** from the prior question (from context / session), then give **liters needed for that area** using **this product's** coverage from the context—not the previous example product. Prioritize coverage/specs for the newly named product.
"""
            logger.info("Using PAINT PRODUCT-SWITCH follow-up context")
        if multi_part_paint_query:
            paint_quantity_context += """
MULTI-PART PAINT QUESTION (both required in your answer):
The user asked for **litres needed for the stated size/area** AND **number of coats**. You must answer **both** — do not answer only coats or only coverage rules. If no product is pinned, ask which SKU first, then give litres (illustrative if needed) and coats from the datasheet.
"""

        specific_instructions = self._get_query_instructions(
            effective_query_type, detected_product, context_chunks, user_query=query
        )
        # Web supplement guidance (competitor / official-site snippets).
        try:
            has_web = any(
                (getattr(c, "document_type", "") or "").lower() == "web"
                or (getattr(c, "chunk_id", "") or "") == "web_competitor_supplement"
                for c in (context_chunks or [])
            )
        except Exception:
            has_web = False
        if has_web:
            specific_instructions = (specific_instructions or "").strip()
            web_inst = """
WEB SUPPLEMENT (required when present):
- The context includes **official website snippets** (document_type=web). Use them to answer competitor-specific questions (plans, features, service tiers, latest claims).
- When giving competitor details, attribute them to the competitor website snippet (use the URL/title/snippet in the context). Do **not** label competitor facts as Acme Paints facts.
- Do not say "not in flipbook/context" if the web snippet contains the detail. If web snippets conflict with flipbook/mapping, state the conflict and prefer the official-site snippet for the competitor claim.
- If user misspells a sub-brand (e.g. "Kallista"), and the context clearly indicates the correct name (e.g. **Calista**), briefly correct it and proceed.
""".strip()
            specific_instructions = f"{specific_instructions}\n\n{web_inst}" if specific_instructions else web_inst

        limit_tokens = max_output_tokens
        if limit_tokens is None:
            limit_tokens = self._max_tokens_for_query(
                query, effective_query_type, answer_style_preference=answer_style_preference
            )
        approx_words = max(50, (limit_tokens * 3) // 4)
        length_instruction = (
            f"Stay within ~{limit_tokens} tokens (~{approx_words} words) unless the question requires a full table or multi-section answer—then prioritize **finishing** tables and lists cleanly. "
            "If space runs short, shorten optional intro text first; never stop mid-table or mid-list."
        )
        style_instruction = self._answer_style_instruction(answer_style_preference)

        prompt = f"""{SYSTEM_PROMPT}
{history_context}{comparison_context}{paint_quantity_context}
Context from Knowledge Base:
{context}

Question: {query}

{specific_instructions}
{style_instruction}

LENGTH: {length_instruction}

Answer using the context above. Return markdown only (no ``` or HTML)."""

        if self._provider == "google":
            bind_kw = {"max_output_tokens": limit_tokens}
        else:
            bind_kw = {"max_tokens": limit_tokens}
        llm_for_call = self.llm.bind(**bind_kw) if limit_tokens else self.llm
        if effective_query_type in ("warranty", "comparison", "product_comparison"):
            try:
                llm_for_call = llm_for_call.bind(temperature=0)
            except Exception:
                pass

        invoke_kw: Dict[str, Any] = {}
        if self._provider == "google":
            try:
                from google.genai.types import AutomaticFunctionCallingConfig
                invoke_kw["automatic_function_calling"] = AutomaticFunctionCallingConfig(disable=True)
                logger.info("LLM: AFC disabled for this request (full text response)")
            except Exception as e:
                logger.warning("LLM: Could not disable AFC (may get short response): %s", e)
            if "automatic_function_calling" not in invoke_kw:
                try:
                    invoke_kw["automatic_function_calling"] = {"disable": True}
                    logger.info("LLM: AFC disabled via dict config")
                except Exception:
                    pass

        return {
            "query": query,
            "prompt": prompt,
            "effective_query_type": effective_query_type,
            "context_chunks_in_prompt": context_chunks_in_prompt,
            "limit_tokens": limit_tokens,
            "llm_for_call": llm_for_call,
            "invoke_kw": invoke_kw,
            "retrieval_confidence": retrieval_confidence,
        }

    def _finalize_rag_from_response_object(
        self, prep: Dict[str, Any], response: Any, llm_start_time: float
    ) -> Dict[str, Any]:
        """Post-process LangChain message (invoke or merged stream) into API result dict."""
        effective_query_type = prep["effective_query_type"]
        context_chunks_in_prompt = prep["context_chunks_in_prompt"]
        retrieval_confidence = prep["retrieval_confidence"]
        prompt = prep["prompt"]
        limit_tokens = prep["limit_tokens"]

        response_text = self._extract_full_content(response)
        response_metadata_early = getattr(response, "response_metadata", {}) or {}
        finish_early = (response_metadata_early.get("finish_reason") or "").upper()
        completion_tokens = _gemini_usage_output_tokens(response)
        usage_metadata = getattr(response, "usage_metadata", None) or {}
        if not completion_tokens and isinstance(usage_metadata, dict):
            completion_tokens = usage_metadata.get("output_tokens") or usage_metadata.get("completion_tokens", 0) or 0
        _raw_c = getattr(response, "content", None)
        _list_garbage = (
            isinstance(_raw_c, list)
            and _raw_c
            and len((response_text or "").strip()) < 400
            and not any(isinstance(p, str) and (p or "").strip() for p in _raw_c[:5])
            and any(isinstance(p, dict) for p in _raw_c[:5])
        )
        if self._provider == "google" and len((response_text or "").strip()) < 400:
            if completion_tokens > 200 or _list_garbage:
                fallback_text = self._generate_full_text_google_direct(prompt, limit_tokens)
                if fallback_text and len(fallback_text.strip()) > len((response_text or "").strip()):
                    logger.info(
                        "Using direct Google API fallback: extracted %d chars (LangChain had %d)",
                        len(fallback_text),
                        len(response_text or ""),
                    )
                    response_text = fallback_text
        if (
            self._provider == "google"
            and finish_early in ("MAX_TOKENS", "LENGTH")
            and len((response_text or "").strip()) < 900
            and limit_tokens
            and completion_tokens >= int(limit_tokens * 0.85)
        ):
            retry_cap = min(8192, max(int((limit_tokens or 3072) * 2), 4096))
            retry_text = self._generate_full_text_google_direct(prompt, retry_cap)
            if retry_text and len(retry_text.strip()) > len((response_text or "").strip()) + 80:
                logger.info(
                    "MAX_TOKENS-style truncation: direct API retry got %d chars (was %d)",
                    len(retry_text),
                    len(response_text or ""),
                )
                response_text = retry_text
        _content = getattr(response, "content", None)
        _warn_tok = completion_tokens or (
            (usage_metadata.get("output_tokens") or usage_metadata.get("completion_tokens", 0) or 0)
            if isinstance(usage_metadata, dict)
            else 0
        )
        if _content is not None and response_text and len(response_text.strip()) < 300 and _warn_tok > 200:
            if isinstance(_content, list):
                part_info = [f"{type(p).__name__}(len={len(getattr(p, 'text', p) or '')})" for p in _content[:5]]
                logger.warning("LLM response content is list with %d parts: %s. Extracted text len=%d.", len(_content), part_info, len(response_text or ""))
            else:
                logger.warning(
                    "LLM response content is str len=%d but completion_tokens=%s; AFC may not be applied by LangChain.",
                    len(str(_content)),
                    _warn_tok,
                )
        response_text = self._strip_markdown_code_fence(response_text)
        response_text = self._strip_inline_citations(response_text)
        response_text = self._strip_paths_from_response(response_text)
        response_text = self._normalize_markdown_format(response_text)
        if getattr(settings, "LLM_AGGRESSIVE_MARKDOWN_FIXUP", False):
            response_text = self._fix_response_formatting(response_text)
        response_text = self._strip_chain_of_thought_leakage(response_text)
        try:
            from backend.app.guardrails import strip_subjective_competitor_opinions

            response_text = strip_subjective_competitor_opinions(response_text)
        except Exception:
            pass

        llm_latency_ms = int((time.time() - llm_start_time) * 1000)

        response_metadata = getattr(response, 'response_metadata', {})
        usage_metadata = getattr(response, 'usage_metadata', None)

        if usage_metadata:
            prompt_tokens = usage_metadata.get('input_tokens') or usage_metadata.get('prompt_tokens', 0)
            completion_tokens = usage_metadata.get('output_tokens') or usage_metadata.get('completion_tokens', 0)
            total_tokens = usage_metadata.get('total_tokens', prompt_tokens + completion_tokens)
        else:
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

        if getattr(self, "_provider", "google") == "azure":
            pricing = AZURE_OPENAI_PRICING.get(
                self.model_name, AZURE_OPENAI_PRICING["gpt-4o"]
            )
        elif getattr(self, "_provider", "google") == "openai":
            pricing = OPENAI_PRICING.get(
                self.model_name, OPENAI_PRICING["gpt-4o"]
            )
        else:
            pricing = GEMINI_PRICING.get(self.model_name, GEMINI_PRICING[_GEMINI_FALLBACK_MODEL])
        cost_usd = (prompt_tokens * pricing["input"]) + (completion_tokens * pricing["output"])

        logger.info(
            "LLM completion provider=%s model=%s length=%d finish_reason=%s "
            "tokens_total=%d prompt=%d completion=%d cost_usd=$%.6f latency_ms=%d",
            getattr(self, "_provider", "?"),
            getattr(self, "model_name", "?"),
            len(response_text) if response_text else 0,
            response_metadata.get("finish_reason", "unknown"),
            total_tokens,
            prompt_tokens,
            completion_tokens,
            cost_usd,
            llm_latency_ms,
        )
        if (response_text or "").strip() and len((response_text or "").strip()) < 200 and completion_tokens > 400:
            logger.warning(
                "LLM response very short (%d chars) but completion_tokens=%d; model may have returned tool/function parts. Check _extract_full_content or disable AFC for this call.",
                len(response_text or ""),
                completion_tokens,
            )

        if effective_query_type == "product_comparison":
            table_response = self._parse_comparison_json(response_text)
            if table_response:
                response_text = table_response
                logger.info("Successfully parsed comparison JSON to table")
            else:
                logger.warning("Falling back to raw response for comparison")

        response_text = self._normalize_markdown_format(response_text)

        response_text, used_src, had_sources_line = self._parse_and_strip_sources_used(response_text)
        response_text = self._normalize_markdown_format(response_text)

        citations_answer_scoped = bool(context_chunks_in_prompt)
        citations: list[str] = []
        if context_chunks_in_prompt:
            if had_sources_line:
                if used_src:
                    cited_chunks: list[SearchResult] = []
                    for i in sorted(used_src):
                        if 1 <= i <= len(context_chunks_in_prompt):
                            cited_chunks.append(context_chunks_in_prompt[i - 1])
                    seen_c: set[str] = set()
                    for ch in cited_chunks:
                        line = LLMService._citation_line_from_search_result(ch)
                        if line and line not in seen_c:
                            seen_c.add(line)
                            citations.append(line)
            else:
                seen_c = set()
                for ch in context_chunks_in_prompt:
                    line = LLMService._citation_line_from_search_result(ch)
                    if line and line not in seen_c:
                        seen_c.add(line)
                        citations.append(line)
            citations = merge_page_citation_strings(citations)

        combined_confidence = retrieval_confidence

        formatted_response = self._format_response(
            response_text, combined_confidence
        )
        result = {
            "response": formatted_response,
            "confidence": combined_confidence,
            "citations": citations,
            "citations_answer_scoped": citations_answer_scoped,
            "retrieval_confidence": retrieval_confidence,
            "raw_response": response_text,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": total_tokens,
            },
            "cost_usd": cost_usd,
            "llm_model": self.model_name,
            "llm_latency_ms": llm_latency_ms,
        }

        logger.info(
            "LLM done provider=%s model=%s confidence=%.2f citations=%d "
            "tokens_total=%d prompt=%d completion=%d cost_usd=$%.6f latency_ms=%d",
            getattr(self, "_provider", "?"),
            getattr(self, "model_name", "?"),
            combined_confidence,
            len(citations),
            total_tokens,
            prompt_tokens,
            completion_tokens,
            cost_usd,
            llm_latency_ms,
        )

        return result

    @retry(
        stop=stop_after_attempt(settings.MAX_RETRIES),
        wait=wait_exponential(
            multiplier=2,
            min=settings.RETRY_MIN_WAIT,
            max=settings.RETRY_MAX_WAIT,
        ),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def generate_response(
        self,
        query: str,
        context_chunks: list[SearchResult],
        retrieval_confidence: float,
        detected_product: Optional[str] = None,
        query_type: str = "general",
        conversation_history: Optional[list[dict]] = None,
        comparison_products: Optional[list[str]] = None,
        max_output_tokens: Optional[int] = None,
        context_summary: Optional[str] = None,
        generic_paint_quantity_example: bool = False,
        paint_quantity_product_switch_followup: bool = False,
        multi_part_paint_query: bool = False,
        answer_style_preference: Optional[str] = None,
    ) -> dict:
        """Generate a response using retrieved context.

        Args:
            query: User's question.
            context_chunks: Retrieved chunks with metadata.
            retrieval_confidence: Confidence score from retrieval.
            detected_product: Product name if detected in query (None for general questions).
            query_type: Type of query (warranty, product_specific, brand_overview, etc.).
            conversation_history: List of previous messages for context memory.
            max_output_tokens: Optional cap for this response (None = auto from query/type).

        Returns:
            Dictionary with response, confidence, and citations.

        Raises:
            GenerationError: If generation fails.
        """
        if not context_chunks:
            return {
                "response": "I don't have any relevant information in my knowledge base to answer your question.",
                "confidence": 0.0,
                "citations": [],
                "citations_answer_scoped": False,
                "retrieval_confidence": retrieval_confidence,
            }

        prep = self._build_rag_generation_prep(
            query=query,
            context_chunks=context_chunks,
            retrieval_confidence=retrieval_confidence,
            detected_product=detected_product,
            query_type=query_type,
            conversation_history=conversation_history,
            comparison_products=comparison_products,
            max_output_tokens=max_output_tokens,
            context_summary=context_summary,
            generic_paint_quantity_example=generic_paint_quantity_example,
            paint_quantity_product_switch_followup=paint_quantity_product_switch_followup,
            multi_part_paint_query=multi_part_paint_query,
            answer_style_preference=answer_style_preference,
        )
        try:
            from backend.src.generation.llm_throughput import llm_global_slot

            llm_start_time = time.time()
            with llm_global_slot():
                response = prep["llm_for_call"].invoke(prep["prompt"], **prep["invoke_kw"])
                return self._finalize_rag_from_response_object(prep, response, llm_start_time)
        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            raise GenerationError(f"Failed to generate response: {e}")

    def generate_response_stream(
        self,
        query: str,
        context_chunks: list[SearchResult],
        retrieval_confidence: float,
        detected_product: Optional[str] = None,
        query_type: str = "general",
        conversation_history: Optional[list[dict]] = None,
        comparison_products: Optional[list[str]] = None,
        max_output_tokens: Optional[int] = None,
        context_summary: Optional[str] = None,
        generic_paint_quantity_example: bool = False,
        paint_quantity_product_switch_followup: bool = False,
        multi_part_paint_query: bool = False,
        answer_style_preference: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream RAG generation via LangChain ``.stream()`` (Gemini/OpenAI/Azure).

        Yields ``{"type": "delta", "text": "..."}`` chunks, then a single
        ``{"type": "complete", "result": <same dict as generate_response>}``.

        If ``LLM_STREAMING_ENABLED`` is false, yields one ``complete`` event only.
        """
        if not getattr(settings, "LLM_STREAMING_ENABLED", True):
            yield {
                "type": "complete",
                "result": self.generate_response(
                    query=query,
                    context_chunks=context_chunks,
                    retrieval_confidence=retrieval_confidence,
                    detected_product=detected_product,
                    query_type=query_type,
                    conversation_history=conversation_history,
                    comparison_products=comparison_products,
                    max_output_tokens=max_output_tokens,
                    context_summary=context_summary,
                    generic_paint_quantity_example=generic_paint_quantity_example,
                    paint_quantity_product_switch_followup=paint_quantity_product_switch_followup,
                    multi_part_paint_query=multi_part_paint_query,
                    answer_style_preference=answer_style_preference,
                ),
            }
            return

        if not context_chunks:
            yield {
                "type": "complete",
                "result": {
                    "response": "I don't have any relevant information in my knowledge base to answer your question.",
                    "confidence": 0.0,
                    "citations": [],
                    "citations_answer_scoped": False,
                    "retrieval_confidence": retrieval_confidence,
                },
            }
            return

        prep = self._build_rag_generation_prep(
            query=query,
            context_chunks=context_chunks,
            retrieval_confidence=retrieval_confidence,
            detected_product=detected_product,
            query_type=query_type,
            conversation_history=conversation_history,
            comparison_products=comparison_products,
            max_output_tokens=max_output_tokens,
            context_summary=context_summary,
            generic_paint_quantity_example=generic_paint_quantity_example,
            paint_quantity_product_switch_followup=paint_quantity_product_switch_followup,
            multi_part_paint_query=multi_part_paint_query,
            answer_style_preference=answer_style_preference,
        )
        llm_start_time = time.time()
        merged = None
        full_so_far = ""
        try:
            from backend.src.generation.llm_throughput import llm_global_slot

            with llm_global_slot():
                for chunk in prep["llm_for_call"].stream(prep["prompt"], **prep["invoke_kw"]):
                    merged = chunk if merged is None else merged + chunk
                    new_full = self._extract_full_content(merged) or ""
                    delta = new_full[len(full_so_far) :]
                    full_so_far = new_full
                    if delta:
                        yield {"type": "delta", "text": delta}
                if merged is None:
                    raise GenerationError("Empty stream from LLM")
                result = self._finalize_rag_from_response_object(prep, merged, llm_start_time)
            yield {"type": "complete", "result": result}
        except Exception as e:
            logger.error("LLM streaming failed: %s", e)
            raise GenerationError(f"Failed to stream response: {e}")

    def generate_response_from_web_context(
        self,
        query: str,
        web_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate an answer using only content from our website (e.g. acmepaints.com search snippets).

        Use when RAG has no chunks: search the site, pass snippets as context, and let the LLM
        answer from that. If the context is insufficient, the LLM should say so and suggest
        ASM/RTM/AT or Acme FLEX.

        Args:
            query: User's question.
            web_results: List of dicts with keys: title, url, snippet (snippet optional).

        Returns:
            Same shape as generate_response: response, confidence, citations, tokens, cost_usd, etc.
        """
        if not web_results:
            return {
                "response": "",
                "confidence": 0.0,
                "citations": [],
                "tokens": {"prompt": 0, "completion": 0, "total": 0},
                "cost_usd": 0.0,
                "llm_model": self.model_name,
                "llm_latency_ms": 0,
            }

        # Only include results with snippet; keep 1-based index for filtering used sources
        indexed_results: List[tuple[int, Dict[str, Any]]] = []
        context_parts = []
        max_snip = int(getattr(settings, "WEB_SEARCH_SNIPPET_MAX_CHARS", 480))
        for r in web_results:
            title = (r.get("title") or "Page").strip()
            url = (r.get("url") or "").strip()
            snippet = (r.get("snippet") or "").strip()
            if not snippet:
                continue
            if len(snippet) > max_snip:
                snippet = snippet[: max_snip - 1].rstrip() + "…"
            site_host = (r.get("site_host") or "").strip()
            site_label = (r.get("site_label") or "").strip() or "Allowlisted web source"
            idx = len(indexed_results) + 1
            indexed_results.append((idx, r))
            context_parts.append(
                f"---\nSource {idx} — **{site_label}**\n"
                f"Hostname: {site_host or '(see URL)'}\n"
                f"Title: {title}\nURL: {url}\nSnippet:\n{snippet}\n---"
            )
        context = "\n\n".join(context_parts)
        if not context:
            return {
                "response": "",
                "confidence": 0.0,
                "citations": [],
                "tokens": {"prompt": 0, "completion": 0, "total": 0},
                "cost_usd": 0.0,
                "llm_model": self.model_name,
                "llm_latency_ms": 0,
            }

        system = """You are a helpful Acme Paints assistant. Below are **web search snippets** from an **allowlist** of official sites (often **only** Acme Paints / Acme Prime; sometimes competitor or industry sites when the search was widened). Answer using **ONLY** what appears in the snippets — never guess.

**Attribution and anti-hallucination (mandatory):**
- If **every** snippet is labeled **Acme Paints / Acme Prime — our official websites**, do **not** mention other paint brands, their tests, or their claims — those sites are not in the context below.
- Each block is labeled with a **site bucket** and **Hostname**. Treat every fact as belonging **only** to that hostname. If a snippet is from a competitor site, it describes **that competitor's** products — **never** present it as Acme Paints, Acme Prime, or "our" product unless the snippet text itself explicitly ties content to Acme Paints.
- **Never** attribute a competitor's product name, feature, claim, or price to Acme Paints, and **never** claim Acme Paints owns or sells a competitor-only SKU.
- When comparing, use **separate ## sections** and name the **brand + site** in the section heading or first line (e.g. "## Acme Paints (acmepaints.com)" vs "## Rival Paints (rivalpaints.com)").
- If snippets conflict across sites, say briefly that sources differ; do not merge into a single invented narrative.
- If the snippets do not contain enough information, say briefly that you do not have enough verified detail from these sources and suggest ASM/RTM/AT or Acme FLEX — do not invent.

**Style:** Be concise. Do not add source numbers, [1], or citations in the answer body. Do not include raw file paths.

**Formatting (GFM):** Use ## headings with a space after ##. For two entities, one ## section each; use `-` bullets. Use tables only when snippets give comparable numbers side-by-side. Do not wrap the whole answer in ```.

**End:** After your full answer, on one new line: SOURCES_USED: 1, 2 (comma-separated indices of Source blocks you actually used), or SOURCES_USED: none."""
        prompt = f"""{system}

Allowlisted web search context (read Hostname and site bucket for every fact):
{context}

User question: {query}

Answer using only the snippets above. When you mention a fact, tie it to the right brand/site (use plain language, e.g. "On acmepaints.com …" / "On rivalpaints.com …"). Include **one** markdown link per used source when helpful: [short label](exact URL from that Source). End with one line: SOURCES_USED: <numbers>."""

        # Comparison-style questions need room for two product sections + recommendation (avoid mid-answer cutoffs)
        _ql = (query or "").lower()
        _comparisonish = any(
            p in _ql for p in ("different from", "different than", "compare", " vs ", " versus ", "which is better", "which should")
        )
        limit_tokens = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_HIGH", 6144) if _comparisonish else getattr(settings, "LLM_MAX_OUTPUT_TOKENS_MED", 4096))
        try:
            llm_start = time.time()
            invoke_kw = {}
            if getattr(self, "_provider", None) == "google":
                try:
                    from google.genai.types import AutomaticFunctionCallingConfig
                    invoke_kw["automatic_function_calling"] = AutomaticFunctionCallingConfig(disable=True)
                except Exception:
                    pass
            if self._provider == "google":
                bound = self.llm.bind(max_output_tokens=limit_tokens)
            else:
                bound = self.llm.bind(max_tokens=limit_tokens)
            from backend.src.generation.llm_throughput import llm_global_slot

            with llm_global_slot():
                response = bound.invoke(prompt, **invoke_kw)
            response_text = (self._extract_full_content(response) or "").strip()
            response_text = self._strip_markdown_code_fence(response_text)
            response_text = self._strip_inline_citations(response_text)
            response_text = self._strip_paths_from_response(response_text)
            # Strip machine-only "SOURCES_USED: 1, 2" line and get which sources were used (never show numbers to user)
            response_text, used_indices, _src_line = self._parse_and_strip_sources_used(response_text)
            response_text = self._normalize_markdown_format(response_text)
            if getattr(settings, "LLM_AGGRESSIVE_MARKDOWN_FIXUP", False):
                response_text = self._fix_response_formatting(response_text)
            response_text = self._strip_chain_of_thought_leakage(response_text)
            try:
                from backend.app.guardrails import strip_subjective_competitor_opinions

                response_text = strip_subjective_competitor_opinions(response_text)
            except Exception:
                pass
            llm_latency_ms = int((time.time() - llm_start) * 1000)

            usage = getattr(response, "usage_metadata", None) or {}
            prompt_tokens = usage.get("input_tokens") or usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("output_tokens") or usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
            if getattr(self, "_provider", "google") == "azure":
                pricing = AZURE_OPENAI_PRICING.get(self.model_name, AZURE_OPENAI_PRICING["gpt-4o"])
            elif getattr(self, "_provider", "google") == "openai":
                pricing = OPENAI_PRICING.get(self.model_name, OPENAI_PRICING["gpt-4o"])
            else:
                pricing = GEMINI_PRICING.get(self.model_name, GEMINI_PRICING[_GEMINI_FALLBACK_MODEL])
            cost_usd = (prompt_tokens * pricing["input"]) + (completion_tokens * pricing["output"])

            logger.info(
                "LLM web-context provider=%s model=%s prompt=%d completion=%d total=%d "
                "cost_usd=$%.6f latency_ms=%d",
                getattr(self, "_provider", "?"),
                getattr(self, "model_name", "?"),
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
                llm_latency_ms,
            )

            # Web-sourced answers: moderate confidence (we didn't retrieve from RAG)
            confidence = 0.55
            # Only cite sources the model actually used (relevant links only; no numbers in response)
            # If model didn't output SOURCES_USED, show all so Sources section still appears
            if not used_indices and indexed_results:
                used_indices = {i for i, _ in indexed_results}
            web_citations = []
            for i, r in indexed_results:
                if i not in used_indices:
                    continue
                title = (r.get("title") or "Source").strip()
                url = (r.get("url") or "").strip()
                if url:
                    host = (r.get("site_host") or "").strip()
                    label = f"{title} ({host})" if host else title
                    web_citations.append(f"[{label}]({url})")

            return {
                "response": response_text,
                "confidence": confidence,
                "citations": web_citations,
                "tokens": {"prompt": prompt_tokens, "completion": completion_tokens, "total": total_tokens},
                "cost_usd": cost_usd,
                "llm_model": self.model_name,
                "llm_latency_ms": llm_latency_ms,
            }
        except Exception as e:
            logger.warning("LLM web-context generation failed: %s", e)
            return {
                "response": "",
                "confidence": 0.0,
                "citations": [],
                "tokens": {"prompt": 0, "completion": 0, "total": 0},
                "cost_usd": 0.0,
                "llm_model": self.model_name,
                "llm_latency_ms": 0,
            }

    @staticmethod
    def _answer_style_instruction(answer_style_preference: Optional[str]) -> str:
        if answer_style_preference == "short":
            return (
                "\nANSWER STYLE (session — SHORT): The user wants brief replies. "
                "Answer only the exact question; no extra sections, competitor blurbs, or full product profiles. "
                "Prefer 1–3 sentences or a minimal bullet list/table with only requested fields.\n"
            )
        if answer_style_preference == "detailed":
            return (
                "\nANSWER STYLE (session — DETAILED): The user is OK with depth when needed, "
                "but still follow rule 10—no unrelated sections.\n"
            )
        return ""

    def _max_tokens_for_query(
        self,
        query: str,
        query_type: str,
        answer_style_preference: Optional[str] = None,
    ) -> int:
        """Choose max_output_tokens: enough headroom to finish tables/lists; tiered by intent."""
        low = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_LOW", 900))
        med = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_MED", 3072))
        high = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_HIGH", 6144))
        war = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_WARRANTY", 3584))
        q = (query or "").lower().strip()
        words = len(q.split())
        long_form_cues = (
            "compare",
            "comparison",
            "versus",
            " vs ",
            "difference",
            "table",
            "tabular",
            "detail",
            "detailed",
            "explain in detail",
            "all products",
            "list all",
            "full list",
            "every product",
            "variants",
            "variety",
            "overview",
            "competitor",
            "wrt ",
            "features of",
            "multi",
            "several ",
            "sub-question",
            "scenario",
            "coastal",
            "humidity",
        )
        wants_long = any(c in q for c in long_form_cues)
        # Long user messages often bundle multiple questions (rule 6b) — give room to complete.
        if len(q) > 220 or q.count("?") >= 2:
            wants_long = True

        if query_type == "warranty":
            try:
                from backend.app.warranty_query import warranty_query_wants_schedule_detail

                detail = warranty_query_wants_schedule_detail(query or "")
            except Exception:
                detail = "replacement" in q or "parameter" in q
            return high if wants_long or "table" in q or detail else war

        if query_type in ("product_comparison",):
            return high

        if query_type == "comparison":
            cap_s = int(getattr(settings, "LLM_COMPARISON_MAX_OUTPUT_TOKENS", 3072))
            cap_l = int(getattr(settings, "LLM_COMPARISON_MAX_OUTPUT_TOKENS_LONG", 3584))
            return min(high, cap_l) if wants_long else min(med, cap_s)

        if query_type == "pitch":
            # Scenario answers must finish; Gemini 3 may burn budget on non-user-visible parts — keep headroom
            return min(high, int(settings.LLM_MAX_OUTPUT_TOKENS_PITCH))

        if query_type == "brand_overview":
            return high if wants_long else med

        if query_type == "product_specific":
            return high if wants_long else med

        if words <= 3 and not wants_long and not any(
            w in q for w in ("what", "how", "why", "warranty", "price", "which", "explain")
        ):
            return low
        base = med if not wants_long else max(med, min(high, 4096))
        if answer_style_preference == "short" and not wants_long:
            return min(base, max(low, int(low * 1.35)))
        return base

    def _get_query_instructions(
        self,
        query_type: str,
        detected_product: Optional[str],
        context_chunks: list[SearchResult],
        user_query: Optional[str] = None,
    ) -> str:
        """Get query-specific instructions for the LLM.

        Args:
            query_type: Type of query (warranty, product_specific, etc.).
            detected_product: Product name if mentioned in query.
            context_chunks: Retrieved chunks to analyze.
            user_query: Raw user message (phrasing cues for materials vs features, list vs prose).

        Returns:
            Additional instruction string for the prompt.
        """
        uq_l = (user_query or "").lower()
        if "material" in uq_l and ("paint" in uq_l or "paints" in uq_l):
            return (
                "The user asked about materials, ingredients, or formulation used in paint(s). "
                "Answer from PIS or technical context: binders/resins, pigments, solvents, fillers, additives, VOC notes — "
                "not a generic marketing features/benefits list unless the context has no composition detail."
            )
        if any(
            p in uq_l
            for p in (
                "product offerings",
                "products do you offer",
                "products does acme",
                "what products does",
                "which products does",
                "list of products",
                "product range",
            )
        ) and "compare" not in uq_l:
            return (
                "The user wants an overview of what products exist. Reply with concise **product names** "
                "(group by subbrand or category if the context is structured that way). "
                "Do not add long promotional descriptions for each SKU unless they asked for details on a specific line."
            )

        # For general warranty questions (no specific product mentioned)
        if query_type == "warranty" and not detected_product:
            # Get unique products from context
            products = list({c.product_name for c in context_chunks})
            return f"""Note: This is a general warranty question. Context has info for: {', '.join(products[:3])}.
Summarize warranty periods across all products shown. Use a simple list format."""

        # For product-specific warranty questions
        elif query_type == "warranty" and detected_product:
            try:
                from backend.app.warranty_query import warranty_query_wants_schedule_detail

                wants_detail = warranty_query_wants_schedule_detail(user_query or "")
            except Exception:
                wants_detail = False
            if wants_detail:
                return f"""This is a detailed warranty / claim question about: {detected_product}
Use warranty document tables from context (parameters, replacement cost by year, exclusions, claim procedure) as requested. Do not use DPL/MRP pricing tables."""
            return f"""This is a **summary** warranty question about: {detected_product}
Give only the **main warranty period** and **essential conditions** (2–5 short bullets). If the context has a warranty comparison line (e.g. "Warranty (…): … years"), state that period exactly.
**Do not** include replacement-cost year tables, topcoat schedule grids, or defect-parameter tables unless the user asked for them."""

        # Pitch/sales: scenario-aware, logic-grounded, no jargon. Support dealer-type / behaviour / product-category scenarios.
        elif query_type == "pitch":
            product_phrase = f" for {detected_product}" if detected_product else ""
            return f"""This is a pitch/sales request{product_phrase}.

LANGUAGE: If the user asked in Hinglish or Hindi–English mix (e.g. "pitch kaise karunga", "ise kaise bechoon"), respond in Hinglish in the same conversational register. Otherwise respond in English.

TONE FOR PITCHES AND DEALER QUOTES: Pitches and any lines the user will say to dealers must sound natural and grounded — not jargon-heavy, not vague or "up in the air", not rehearsed or AI-sounding or impertinent. Use facts from the context only. Prefer short, relatable lines they can actually say; avoid corporate fluff and generic filler.

PRODUCT PITCH STRUCTURE (required when pitching a named product):
1. **Lead with the product** — open with a short, crisp speech (30–45 seconds) built from **product features and customer benefits** in context: finish, coverage, washability, durability, anti-fungal, shade range, bases/SKUs, warranty headline, positioning.
2. **Support with bullets** — 3–6 product USPs from flipbook/PIS/brochure context (features, specs, benefits). This is the **primary** pitch body.
3. **Dealer/partner angle (secondary only)** — if the user said "dealer" or "contractor", you may add **one brief** closing line on stocking or sell-out **only when** rewards/loyalty facts appear in context. Do **not** lead with Heroes/loyalty/5X earnings/company vision/onboarding unless those exact facts are in the context.
4. **No invented claims** — do not state growth targets, earnings multiples, or program names not present in context.

SCENARIO-BASED PITCH (if the query describes a scenario — e.g. dealer type, behaviour, product category they control, who they're pitching to):
1. VALIDATE THE SCENARIO: Using the provided context, check whether the scenario is valid (e.g. does the catalog/context support this dealer type, product category, or situation?). If the scenario is not supported by the context or is unclear, say so briefly and give a pitch that is supported (e.g. "I don't have specific material for that scenario; here's a pitch based on what we have.").
2. TWO ENTITIES (e.g. "sell Prime to Alldry dealer", "X wale dealer ko Y kaise bechu"): When the user asks how to sell/pitch one range or category to another, cover BOTH: (a) WHAT to sell — name the products (e.g. Prime B90, B70, B30, C2K) and their benefits from context; (b) TO WHOM — the dealer context (e.g. Alldry dealer) and how to position the offer. Use all relevant products from context; do not mention only one side.
3. GROUND IN FACTS: Build the pitch only from facts in the context — features, warranty, Acme Paints differentiators, training material. Do not use vague marketing jargon, made-up claims, or rehearsed-sounding fluff. Every claim should trace to the context. Mention competitors only if the scenario explicitly requires it; then facts only, no "better/worse".
4. BE LOGICAL: Structure the pitch so it follows logically from the scenario (e.g. "For a dealer focused on economy exterior → lead with X because the context says Y"). If no scenario is given, give a clear, factual pitch: who it's for, key points from context, and why it matters.

GENERAL PITCH (no specific scenario):
- Use dedicated pitch/training material from context if present; otherwise build from PIS (features, benefits, specs), warranty, and competitor differentiators in the context.
- Keep it concise: headings, bullets, sub-bullets. No code block or HTML. No generic filler or extra sections the user did not ask for.
- If the user asks for a specific number of sentences (e.g. "3 sentences"), output exactly that many complete sentences and nothing else — no bullets, no extra sections, no loyalty program unless they asked.
- Stick to what was asked: if they asked "how to pitch to a contractor", answer that; do not add unrelated tips or other products unless pertinent.
- **Product lock:** Pitch ONLY the product named in the query, in "Current/recent products", or scoped by "it/this/that" in a follow-up. Never pitch a product from an earlier turn in the thread unless the user named it again. **Color Smart**, **Color Smart Shine**, and **Alpha Color Smart** are different SKUs—never substitute one for another. Ignore training-deck mentions of other SKUs unless the user asked for that exact product."""

        # When a specific product is detected, always scope the answer to that product (avoid defaulting to brand family)
        if detected_product:
            return f"""The user is asking specifically about the product: {detected_product}.
Base your answer ONLY on context for this product. Do NOT give a brand family or portfolio overview unless the question clearly asks for that. If context is about {detected_product}, focus on that; do not switch to other products or the broader brand.
Do **not** mention competitor brands or products unless the user explicitly asked for competitor comparison or equivalents.
Use the **exact** product name spelling from context for prices, warranty, features, and specs—never invent values.

Use strict GFM: headings (## or ### with space after), **bold** for emphasis, - or 1. lists with sub-bullets using two spaces before -, tables with | at start/end of every row and a separator row. No backticks for product names."""

        # For brand overview questions (no specific product)
        elif query_type == "brand_overview":
            return """This is a brand overview question.
Be concise: use compact bullets, one line per category where possible. Do not repeat the full catalog in prose.
Use strict GFM: ## SubbrandName, then - **Category** with sub-bullets. Tables for variants. No backticks for product names."""

        # For comparison questions - request JSON for structured output
        elif query_type == "product_comparison":
            return """Return ONLY a valid JSON object comparing the products. Use this exact structure:
{
  "comparison": [
    {"feature": "Type", "product1": "value", "product2": "value"},
    {"feature": "Key Benefit", "product1": "value", "product2": "value"},
    {"feature": "Warranty", "product1": "value", "product2": "value"},
    {"feature": "Best For", "product1": "value", "product2": "value"}
  ],
  "product1_name": "First product name",
  "product2_name": "Second product name"
}
IMPORTANT: Return ONLY the JSON. No markdown, no explanation, no other text. Do NOT add a recommendation field. Do not state which product is better."""

        elif query_type == "comparison":
            return """This is a comparison question. Use ALL the provided context to answer.

The user may be asking for any of: (1) comparison between our own Acme Paints products (internal), (2) comparison with competitors (only if they asked), or (3) warranty comparison with competitors. Determine which from the query and the context.

- Use product information (PIS, brochure), and **only when the question requires it** competitor mapping, flipbook, or warranty comparison data from context.
- If the user did **not** ask about competitors, compare **only** Acme Paints products—do not mention competitor brands or products.
- If competitor comparison **is** required: neutral side-by-side facts only (features/warranty/positioning **as written in context**). **No** "better/worse", **no** recommendation, **no** comment on service quality or which brand to choose.
- Write a clean, user-friendly answer in Markdown: short intro, headings, bullets/sub-bullets, bold product names where you introduce them.
- Use strict GFM: headings with space after #, **bold** with no space between asterisks and text, lists with - or 1., sub-bullets with two spaces then -, tables with every row starting and ending with | and a separator row. Do not use backticks for product names.
- Do NOT guess competitor names, product names, or features not in context. Use exact names from context. Do NOT mention sources or page numbers. If context has no data for a requested attribute, say so briefly."""

        elif query_type == "general":
            return """General product question: answer directly from context with **only** the facts needed for the question.

Hard rules for crisp answers:
- Keep it short by default: 1–2 sentence intro + at most 6 bullets.
- Only include attributes the user asked for. If they asked "what is it / overview", give: what it is + finish + 2–4 key features. Stop.
- Do NOT include application steps / surface prep / post-care / full drying schedules / long spec tables unless the user explicitly asked for "application", "how to apply", "steps", "surface preparation", "drying time", "coverage", "packs", "bases", or "technical specifications".
- Do not dump full product profiles, **competitor lists**, or extra sections unless the user asked.

Use **exact** product names and numbers from context—never invent or substitute similar-sounding SKUs. If the context is a catalog and the user asked for a full listing, then list compactly—otherwise name only what they asked."""

        # Default - no special instructions
        return ""

    def _parse_comparison_json(self, response_text: str) -> Optional[str]:
        """Parse JSON comparison response and format as markdown table.

        Args:
            response_text: Raw LLM response (expected to be JSON).

        Returns:
            Formatted markdown table, or None if parsing fails.
        """
        try:
            # Parse first JSON object without unbounded `[\s\S]*` (Sonar S5852 / ReDoS).
            raw = (response_text or "").strip()
            if len(raw) > 2_000_000:
                raw = raw[:2_000_000]
            start = raw.find("{")
            if start < 0:
                logger.warning("No JSON found in comparison response")
                return None
            decoder = json.JSONDecoder()
            try:
                data, _end = decoder.raw_decode(raw, start)
            except json.JSONDecodeError:
                logger.warning("No JSON found in comparison response")
                return None
            if not isinstance(data, dict):
                logger.warning("Comparison JSON is not an object")
                return None

            # Extract product names
            p1_name = data.get("product1_name", "Product 1")
            p2_name = data.get("product2_name", _DEFAULT_COMPARISON_PRODUCT_2)

            # Build markdown table
            lines = [
                f"| Feature | {p1_name} | {p2_name} |",
                "|---------|-----------|-----------|",
            ]

            for row in data.get("comparison", []):
                feature = row.get("feature", "")
                val1 = row.get("product1", "-")
                val2 = row.get("product2", "-")
                lines.append(f"| {feature} | {val1} | {val2} |")

            return "\n".join(lines)

        except json.JSONDecodeError as e:
            logger.warning("Failed to parse comparison JSON: %s", e)
            return None
        except Exception as e:
            logger.warning("Error formatting comparison table: %s", e)
            return None

    def _format_context(self, chunks: list[SearchResult]) -> str:
        """Format chunks as context for the LLM.

        Args:
            chunks: List of search results.

        Returns:
            Formatted context string.
        """
        context_parts = []
        for chunk in chunks:
            source = f"Source: {chunk.product_name} - {chunk.document_type.upper()}, Page {chunk.page_number}"
            context_parts.append(f"---\n{source}\n{chunk.text}\n---")

        return "\n\n".join(context_parts)

    def _format_context_within_budget(
        self,
        chunks: list[SearchResult],
        max_chars: int,
        *,
        preserve_order: bool = False,
    ) -> tuple[str, list[SearchResult]]:
        """Join chunk blocks without splitting a block; omit trailing chunks if over budget.

        By default chunks are sorted by **descending retrieval score** so the strongest evidence
        stays when the budget drops tail chunks. For multi-product comparisons, pass
        ``preserve_order=True`` so interleaved chunk ordering from the retriever is kept.

        Returns (context string, list of SearchResult rows actually included — same order as Source 1..N).
        """
        if max_chars <= 0 or not chunks:
            return "", []
        ranked = list(chunks)
        if not preserve_order:
            ranked = sorted(
                ranked,
                key=lambda c: float(getattr(c, "score", 0.0) or 0.0),
                reverse=True,
            )
        sep = "\n\n"
        parts: list[str] = []
        included: list[SearchResult] = []
        total = 0
        for idx, chunk in enumerate(ranked, start=1):
            source = f"Source {idx}: {chunk.product_name} - {chunk.document_type.upper()}, Page {chunk.page_number}"
            block = f"---\n{source}\n{chunk.text}\n---"
            add_len = len(block) + (len(sep) if parts else 0)
            if parts and total + add_len > max_chars:
                break
            if not parts and add_len > max_chars:
                cap = max_chars - 100
                if cap > 200:
                    block = block[:cap] + "\n...[truncated]"
                parts.append(block)
                included.append(chunk)
                break
            parts.append(block)
            included.append(chunk)
            total += add_len
        out = sep.join(parts)
        if len(parts) < len(ranked):
            out = (
                out
                + "\n\n[Additional retrieved excerpts omitted for length; answer from the sources shown above.]"
            )
        return out, included

    def _format_conversation_history(
        self, history: Optional[list[dict]]
    ) -> str:
        """Format conversation history for LLM context.

        Formats the last few exchanges to provide context for follow-up questions.

        Args:
            history: List of message dicts with 'role' and 'content'.

        Returns:
            Formatted history string or empty string if no history.
        """
        if not history:
            return ""

        max_msgs = max(2, int(getattr(settings, "LLM_CONVERSATION_HISTORY_MAX_MESSAGES", 4) or 4))
        max_msg_chars = max(
            32, int(getattr(settings, "LLM_CONVERSATION_HISTORY_MAX_MSG_CHARS", 96) or 96)
        )
        recent = history[-max_msgs:]
        n_pairs = max(1, (len(recent) + 1) // 2)
        parts = [f"\nRecent ({n_pairs} turn(s)):"]
        for turn in recent:
            role = turn.get("role", "unknown")
            content = (turn.get("content", "") or "").strip()
            if len(content) > max_msg_chars:
                content = content[:max_msg_chars] + "..."
            label = "User" if role == "user" else "Assistant"
            if turn.get("detected_product"):
                parts.append(f"{label} ({turn['detected_product']}): {content}")
            else:
                parts.append(f"{label}: {content}")
        return "\n".join(parts)

    @staticmethod
    def _citation_line_from_search_result(chunk: SearchResult) -> str:
        """Human-readable citation aligned with composer style (file stem + page)."""
        fn = (getattr(chunk, "file_name", None) or "").strip()
        stem = fn
        for ext in (".pdf", ".json", ".xlsx", ".xls", ".doc", ".docx"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        if not stem:
            stem = (chunk.product_name or "Document").strip() or "Document"
        try:
            ps = int(getattr(chunk, "page_number", None) or 0)
        except (TypeError, ValueError):
            ps = 0
        if ps > 0:
            return f"{stem}, page {ps}"
        return stem

    def _extract_citations(
        self, chunks: list[SearchResult], response: str
    ) -> list[str]:
        """Extract citations from response text.

        Args:
            chunks: Original context chunks.
            response: Generated response text.

        Returns:
            List of citation strings.
        """
        # For MVP, return all sources as citations
        # A more sophisticated version would parse the response for actual citations
        citations = []
        seen = set()

        for chunk in chunks:
            citation = chunk.to_citation()
            if citation not in seen:
                citations.append(citation)
                seen.add(citation)

        return citations

    def _generate_full_text_google_direct(self, prompt: str, max_output_tokens: Optional[int] = None) -> Optional[str]:
        """Call Google Generative AI API directly and return full text from all response parts (workaround for LangChain returning only first part)."""
        try:
            import google.generativeai as genai
            api_key = getattr(settings, "GOOGLE_API_KEY", None) or ""
            if not api_key:
                return None
            genai.configure(api_key=api_key)
            model_name = getattr(self, "model_name", "gemini-2.5-pro")
            if not model_name.startswith("models/") and not model_name.startswith("gemini"):
                model_name = f"models/{model_name}"
            model = genai.GenerativeModel(model_name)
            config = {}
            if max_output_tokens:
                config["max_output_tokens"] = max_output_tokens
            response = model.generate_content(prompt, generation_config=config or None)
            if not response or not response.candidates:
                return None
            parts_text = []
            for candidate in response.candidates:
                content = getattr(candidate, "content", None)
                if not content:
                    continue
                for part in getattr(content, "parts", []) or []:
                    text = getattr(part, "text", None)
                    if text:
                        parts_text.append(text)
            return "\n\n".join(parts_text) if parts_text else None
        except Exception as e:
            logger.debug("Direct Google API fallback failed: %s", e)
            return None

    @staticmethod
    def _extract_text_from_gemini_dict(d: dict, _depth: int = 0) -> str:
        """Recover user-facing text from Gemini 3 / LangChain content dicts when top-level 'text' is missing."""
        if not isinstance(d, dict) or _depth > 8:
            return ""
        for k in (
            "text",
            "answer",
            "response",
            "markdown",
            "message",
            "content",
            "body",
            "output",
            "result",
            "summary",
        ):
            v = d.get(k)
            if isinstance(v, str) and len(v.strip()) > 4:
                return v.strip()
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and len(item.strip()) > 4:
                        return item.strip()
                    if isinstance(item, dict):
                        inner = LLMService._extract_text_from_gemini_dict(item, _depth + 1)
                        if inner:
                            return inner
        skip = frozenset(
            {
                "thought",
                "thought_signature",
                "reasoning",
                "function_call",
                "tool_calls",
                "executable_code",
            }
        )
        best = ""
        for k, v in d.items():
            if k in skip:
                continue
            if isinstance(v, str) and len(v.strip()) > len(best):
                t = v.strip()
                if len(t) > 8 and not (t.startswith("{") and t.endswith("}")):
                    best = t
            elif isinstance(v, dict):
                inner = LLMService._extract_text_from_gemini_dict(v, _depth + 1)
                if len(inner) > len(best):
                    best = inner
        return best

    @staticmethod
    def _extract_full_content(response: Any) -> str:
        """Extract full text from LLM response. Handles multi-part content (e.g. Gemini AFC returns text + tool parts)."""
        content = getattr(response, "content", None)
        if content is None:
            return ""

        # LangChain sometimes returns content as list of parts (dict or object with .type / .text)
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    # Skip function_call / tool parts; take only text
                    if part.get("type") in ("function_call", "tool_use", "function_call_result"):
                        continue
                    if part.get("type") == "text" and "text" in part:
                        parts.append(part["text"])
                    elif "text" in part:
                        parts.append(part["text"])
                    else:
                        # Dict without "text": may be comparison JSON (Gemini structured output)
                        comparison = part.get("comparison")
                        if isinstance(comparison, list) and comparison:
                            p1 = part.get("product1_name", "Product 1")
                            p2 = part.get("product2_name", _DEFAULT_COMPARISON_PRODUCT_2)
                            lines = [f"| Feature | {p1} | {p2} |", "| --- | --- | --- |"]
                            for row in comparison:
                                if isinstance(row, dict):
                                    feat = row.get("feature", "")
                                    v1 = row.get("product1", row.get("product_1", "-"))
                                    v2 = row.get("product2", row.get("product_2", "-"))
                                    lines.append(f"| {feat} | {v1} | {v2} |")
                                else:
                                    lines.append(str(row))
                            parts.append("\n".join(lines))
                        else:
                            deep = LLMService._extract_text_from_gemini_dict(part)
                            if deep:
                                parts.append(deep)
                            else:
                                try:
                                    parts.append(json.dumps(part, ensure_ascii=False))
                                except Exception:
                                    parts.append(str(part))
                else:
                    # Object with .type and .text (e.g. Block)
                    ptype = getattr(part, "type", None)
                    if ptype in ("function_call", "tool_use", "function_call_result"):
                        continue
                    text = getattr(part, "text", None)
                    if text:
                        parts.append(text if isinstance(text, str) else str(text))
                    else:
                        # Some SDKs return object that wraps dict (e.g. Block with inline_data / function_call)
                        d = None
                        if hasattr(part, "model_dump"):
                            try:
                                d = part.model_dump()
                            except Exception:
                                pass
                        if isinstance(d, dict) and ("comparison" in d or "text" in d):
                            if d.get("text"):
                                parts.append(d["text"])
                            elif isinstance(d.get("comparison"), list) and d["comparison"]:
                                p1 = d.get("product1_name", "Product 1")
                                p2 = d.get("product2_name", _DEFAULT_COMPARISON_PRODUCT_2)
                                lines = [f"| Feature | {p1} | {p2} |", "| --- | --- | --- |"]
                                for row in d["comparison"]:
                                    if isinstance(row, dict):
                                        feat = row.get("feature", "")
                                        v1 = row.get("product1", row.get("product_1", "-"))
                                        v2 = row.get("product2", row.get("product_2", "-"))
                                        lines.append(f"| {feat} | {v1} | {v2} |")
                                    else:
                                        lines.append(str(row))
                                parts.append("\n".join(lines))
            if parts:
                return "\n\n".join(p for p in parts if p)
            return ""

        if isinstance(content, str):
            # LangChain may flatten to first part only; try to get full content from raw response
            all_text = []
            try:
                meta = getattr(response, "response_metadata", None) or {}
                raw = meta.get("raw") or getattr(response, "additional_kwargs", {}).get("raw")
                candidates = meta.get("candidates") or (getattr(raw, "candidates", None) if raw is not None else []) or []
                if not candidates and hasattr(response, "additional_kwargs"):
                    raw = response.additional_kwargs.get("raw")
                    if raw is not None:
                        candidates = getattr(raw, "candidates", []) or []
                for c in candidates:
                    cand = c if isinstance(c, dict) else {}
                    cont = cand.get("content") or getattr(c, "content", None)
                    if cont is None:
                        continue
                    parts_list = cont.get("parts", []) if isinstance(cont, dict) else getattr(cont, "parts", []) or []
                    for block in parts_list:
                        if isinstance(block, dict) and "text" in block:
                            all_text.append(block["text"])
                        elif hasattr(block, "text"):
                            all_text.append(getattr(block, "text", "") or "")
                if all_text:
                    return "\n\n".join(all_text)
            except Exception:
                pass
            return content

        return str(content)

    @staticmethod
    def _balance_gfm_bold_lines(text: str) -> str:
        """Close dangling ``**`` per line so ReactMarkdown does not treat the rest of the answer as one bold run."""
        if not text or "**" not in text:
            return text
        text = clip_text_for_regex(text)
        out: List[str] = []
        for line in text.split("\n"):
            if "```" in line or line.lstrip().startswith("|"):
                out.append(line)
                continue
            if "**" not in line:
                out.append(line)
                continue
            depth = 0
            i = 0
            s = line
            while i < len(s):
                if s.startswith("**", i):
                    depth ^= 1
                    i += 2
                else:
                    i += 1
            if depth:
                s = s + "**"
            out.append(s)
        return "\n".join(out)

    @staticmethod
    def _strip_markdown_code_fence(text: str) -> str:
        """Remove ```markdown ... ``` wrapper so the inner content is rendered as markdown, not as literal."""
        if not text or not text.strip():
            return text
        t = text.strip()
        if t.startswith("```"):
            # Remove opening line (``` or ```markdown or ```md)
            t = re.sub(r"^```(?:markdown|md)?\s*\n?", "", t)
        if t.endswith("```"):
            t = t[: t.rfind("```")].rstrip()
        return t

    @staticmethod
    def _fix_response_formatting(text: str) -> str:
        """Hardcoded formatting so tables, headings, and bullets render correctly (GFM)."""
        if not text or not text.strip():
            return text

        text = clip_text_for_regex(text.replace("\r\n", "\n").replace("\r", "\n"))
        # --- 1) Split concatenated table rows: "| A | B || C | D |" -> two lines ---
        text = re.sub(r"\|\s{0,128}\|\s{0,128}", "|\n|", text)
        # --- 2) Heading and table on same line ---
        text = re.sub(
            rf"(^#{{1,3}}\s+{_MD_NO_PIPE})\s{{1,128}}(\|{_MD_NO_NL})",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        lines = text.split("\n")

        out: List[str] = []
        i = 0
        table_header_cols: Optional[int] = None  # columns in last table header

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # --- Tables: count columns from header; fix separator row ---
            if "|" in line and stripped.count("|") >= 2:
                # Column count from pipes: | A | B | C | -> 3 columns
                n_cols = max(2, stripped.count("|") - 1)
                is_sep = bool(
                    re.match(_RE_TABLE_SEP_ROW, stripped)
                    or (":---" in stripped and "---" in stripped)
                    or re.match(_RE_TABLE_SEP_PREFIX, stripped)
                )
                if is_sep:
                    # Replace broken separator (e.g. | ---|---|---|) with proper | --- | --- | --- |
                    sep = "| " + " | ".join("---" for _ in range(max(2, n_cols))) + " |"
                    if table_header_cols is not None:
                        sep = "| " + " | ".join("---" for _ in range(table_header_cols)) + " |"
                    out.append(sep)
                    table_header_cols = None
                else:
                    if out and out[-1].strip() != "" and not (out[-1].strip().startswith("|")):
                        out.append("")  # blank line before table so GFM parses it
                    table_header_cols = n_cols
                    out.append(line)
                i += 1
                continue

            table_header_cols = None

            # --- Headings: ensure blank line before so they parse as block ---
            if re.match(r"^#{1,3}\s+", stripped):
                if out and out[-1].strip() != "":
                    out.append("")
                out.append(line)
                i += 1
                continue

            # --- Bullets: split multiple • on one line; ensure blank before list ---
            if line.count("|") < 2:
                for bullet in ["•", "●", "◦"]:
                    if stripped.count(bullet) >= 2:
                        bits = re.split(r"\s*" + re.escape(bullet) + r"\s+", stripped)
                        indent = line[: len(line) - len(line.lstrip())]
                        if out and out[-1].strip() != "" and not (out[-1].strip().startswith("-") or out[-1].strip().startswith("•")):
                            out.append("")
                        if bits[0].strip():
                            out.append(line)
                        for b in bits[1:]:
                            if b.strip():
                                out.append(indent + "• " + b.strip())
                        i += 1
                        break
                else:
                    # Line that starts with - or •: ensure blank before list
                    if stripped.startswith("- ") or stripped.startswith("• ") or re.match(r"^\s*[-•]\s+", stripped):
                        prev = out[-1].strip() if out else ""
                        if out and prev and not prev.startswith("-") and not prev.startswith("•") and "|" not in out[-1]:
                            out.append("")
                    out.append(line)
                    i += 1
                    continue
            out.append(line)
            i += 1

        result = "\n".join(out)
        # --- Normalize separator lines we might have missed (standalone) ---
        def _fix_sep(ln: str) -> str:
            s = ln.strip()
            if not ("|" in s and ("---" in s or ":---" in s)):
                return ln
            n = max(2, s.count("|") - 1)
            return "| " + " | ".join("---" for _ in range(n)) + " |"
        result = "\n".join(_fix_sep(ln) for ln in result.split("\n"))
        # --- Collapse triple+ newlines to double ---
        result = re.sub(_RE_TRIPLE_PLUS_NL, "\n\n", result)
        return result

    @staticmethod
    def _strip_chain_of_thought_leakage(text: str) -> str:
        """Remove internal monologue / prompt-rule narration accidentally shown to users."""
        if not text or len(text) < 100:
            return text
        text = clip_text_for_regex(text)
        triggers = [
            r"\n\s*Wait,\s+I\s+",
            r"\n\s*Wait,\s+",
            r"\n\s*Let me check\b",
            r"\bRule\s+\d+\s*[:.)]",
            r"I (?:won't|will not) use the ['\"]?Oops",
            r"if the context truly has NOTHING relevant",
            r"\n\s*Since I have info on\b",
            r"\n\s*I will not mention (?:them|it) because\b",
            r"\n\s*I see ['\"]One True\b",
            r"\bI should check if I should\b",
            r"ONLY say ['\"]Oops",
            r"\n\s*Hmm,?\s+",
            r"\n\s*Actually,?\s+I (?:need|should|must)\s+check\b",
        ]
        cut = len(text)
        for pat in triggers:
            m = re.search(pat, text, re.IGNORECASE)
            if m and m.start() >= 60:
                cut = min(cut, m.start())
        if cut < len(text):
            out = text[:cut].rstrip()
            out = re.sub(r"\n{2,256}$", "\n", out)
            if len(out) >= 50:
                logger.warning(
                    "Stripped chain-of-thought / prompt leakage from response (%d -> %d chars)",
                    len(text),
                    len(out),
                )
                return out
        return text

    @staticmethod
    def _merge_broken_ordered_list_markdown(text: str) -> str:
        """Fix LLM output where list markers split onto their own lines (e.g. '2.**' then body on next line)."""
        if not text or "\n" not in text:
            return text
        text = clip_text_for_regex(text)

        def _is_ordered_marker(line_str: str) -> bool:
            return bool(re.match(_RE_ORDERED_MARKER_START, line_str))

        def _next_nonempty_idx(lines: List[str], start: int) -> int:
            j = start
            while j < len(lines):
                if lines[j].strip():
                    return j
                j += 1
            return -1

        lines = text.split("\n")
        out: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            s = line.strip()

            # "intro text: 1." on one line — put "1." on its own and join with following content
            if s and not s.startswith("|") and not s.startswith("#"):
                m_tail = re.match(r"^(.{1,16000}):\s{0,64}(\d{1,4})\.\s*$", line.rstrip())
                if m_tail:
                    j = _next_nonempty_idx(lines, i + 1)
                    if j >= 0:
                        nxt = lines[j].strip()
                        if not _is_ordered_marker(nxt):
                            indent = line[: len(line) - len(line.lstrip())]
                            out.append(indent + m_tail.group(1).strip() + ":")
                            out.append("")
                            out.append(f"{m_tail.group(2)}. {nxt}")
                            i = j + 1
                            continue
                # Same bug as above but without a colon (common in "Steps for applying X 1." style)
                m_tail2 = re.match(r"^(.{1,16000}?)\s{1,128}(\d{1,4})\.\s*$", line.rstrip())
                if m_tail2 and re.search(r"[A-Za-z]", m_tail2.group(1)):
                    j = _next_nonempty_idx(lines, i + 1)
                    if j >= 0:
                        nxt = lines[j].strip()
                        if not _is_ordered_marker(nxt):
                            indent = line[: len(line) - len(line.lstrip())]
                            out.append(indent + m_tail2.group(1).strip())
                            out.append("")
                            out.append(f"{m_tail2.group(2)}. {nxt}")
                            i = j + 1
                            continue

            # Line is only "N.**" or "N.*" (orphan bold/open italic)
            m_star = re.match(r"^(\d{1,4})\.\s{0,16}(\*{1,2})\s*$", s)
            if m_star:
                j = _next_nonempty_idx(lines, i + 1)
                if j >= 0:
                    nxt = lines[j].strip()
                    if not _is_ordered_marker(nxt):
                        n, stars = m_star.group(1), m_star.group(2)
                        if stars == "**":
                            cm = re.match(r"^([^:\n]{1,800}):\s{0,64}(.{1,16000})$", nxt)
                            if cm:
                                title, body = cm.group(1).strip(), cm.group(2).strip()
                                out.append(f"{n}. **{title}:** {body}")
                            else:
                                out.append(f"{n}. **{nxt}**")
                        else:
                            out.append(f"{n}. *{nxt}")
                        i = j + 1
                        continue

            # Line is only "N." with no title
            m_dot = re.match(r"^(\d{1,4})\.\s*$", s)
            if m_dot:
                j = _next_nonempty_idx(lines, i + 1)
                if j >= 0:
                    nxt = lines[j].strip()
                    if not _is_ordered_marker(nxt):
                        out.append(f"{m_dot.group(1)}. {nxt}")
                        i = j + 1
                        continue

            out.append(line)
            i += 1
        return "\n".join(out)

    @staticmethod
    def _is_coverage_fact_label(bullet_body: str) -> bool:
        return bool(_COVERAGE_FACT_LABEL_RE.match((bullet_body or "").strip()))

    @staticmethod
    def _is_coverage_value_fragment(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return False
        if re.match(r"(?i)^\*\*note\*\*:", t):
            return True
        return bool(_COVERAGE_VALUE_BODY_RE.search(t))

    @staticmethod
    def _join_coverage_value_parts(parts: List[str]) -> str:
        merged: List[str] = []
        for idx, raw in enumerate(parts):
            bit = (raw or "").strip()
            if not bit:
                continue
            if re.match(r"(?i)^\*\*note(?::\*\*|\*\*:?)", bit):
                merged.append(bit)
                continue
            if idx > 0 and not re.match(r"(?i)^\(?\s*(?:or|ya)\b", bit):
                bit = f"(or {bit.lstrip('(')}"
            elif re.match(r"(?i)^\(?\s*(?:or|ya)\b", bit):
                alt = bit.lstrip("(").strip()
                if not alt.startswith("("):
                    bit = f"({alt}"
            merged.append(bit)
        return " ".join(merged).strip()

    @staticmethod
    def _merge_coverage_fact_bullets(text: str) -> str:
        """Keep coverage label + numeric values on one bullet (avoid orphan label / nested alternates)."""
        if not text or "coverage" not in text.lower():
            return text
        lines = text.split("\n")
        out: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            s = (line or "").strip()
            if re.match(_RE_BULLET_MARKER, s):
                body = re.sub(_RE_BULLET_MARKER, "", s).strip()
                if LLMService._is_coverage_fact_label(body):
                    indent = line[: len(line) - len(line.lstrip())]
                    parts: List[str] = []
                    j = i + 1
                    while j < len(lines):
                        nxt = lines[j]
                        t = (nxt or "").strip()
                        if not t:
                            break
                        if t.startswith(("#", "|")):
                            break
                        if re.match(_RE_BULLET_MARKER, t):
                            nb = re.sub(_RE_BULLET_MARKER, "", t).strip()
                            if LLMService._is_coverage_fact_label(nb):
                                break
                            if LLMService._is_coverage_value_fragment(nb):
                                parts.append(nb)
                                j += 1
                                continue
                            break
                        if re.search(r"\d", t) and LLMService._is_coverage_value_fragment(t):
                            parts.append(t)
                            j += 1
                            continue
                        break
                    if parts:
                        value = LLMService._join_coverage_value_parts(parts)
                        note_m = re.search(r"(?i)\*\*note(?::\*\*|\*\*:?)", value)
                        if note_m:
                            cov_part = value[: note_m.start()].rstrip()
                            note_part = value[note_m.start() :].strip()
                            out.append(f"{indent}- {body} {cov_part}".rstrip())
                            out.append("")
                            out.append(note_part)
                        else:
                            out.append(f"{indent}- {body} {value}".rstrip())
                        i = j
                        continue
                # Merge trailing "(or … sq.m/kg)" bullet into a coverage value bullet on the prior line.
                if (
                    out
                    and LLMService._is_coverage_value_fragment(body)
                    and re.match(r"(?i)^\(?\s*(?:or|ya)\b", body)
                ):
                    prev = out[-1]
                    ps = prev.strip()
                    if re.match(_RE_BULLET_MARKER, ps) and "coverage" in ps.lower():
                        pb = re.sub(_RE_BULLET_MARKER, "", ps).strip()
                        out[-1] = f"{prev[: len(prev) - len(prev.lstrip())]}- {pb} {body.lstrip('(')}".rstrip()
                        i += 1
                        continue
            out.append(line)
            i += 1
        return "\n".join(out)

    @staticmethod
    def _normalize_markdown_format(text: str) -> str:
        """Normalize so ReactMarkdown (GFM) parses correctly on our frontend."""
        if not text:
            return text
        text = clip_text_for_regex(text.replace("\r\n", "\n").replace("\r", "\n"))
        aggressive = bool(getattr(settings, "LLM_AGGRESSIVE_MARKDOWN_FIXUP", False))
        # Normalize unicode bullets (• and common variants) to '-' so we can apply consistent indentation rules.
        # Also handle the replacement char "�" which sometimes appears in logs/UI copies.
        text = re.sub(r"(?m)^\s*[‣·▪\u2022\ufffd]\s+", "- ", text)
        # Generic fallback: some UIs copy bullets as a garbled single char; if it looks like a bullet before a bold label, normalize.
        text = re.sub(r"(?m)^\s*[^A-Za-z0-9\s\|\#\-\*]\s+(?=\*\*)", "- ", text)
        # Model glitch: ordered marker + unordered marker on one line (e.g. "1. • Temperature" / "1. - Step") — pick one list style.
        text = re.sub(r"(?m)^(\s*)\d+\.\s+[-*·\u2022]\s+", r"\1- ", text)
        # Bold labels with trailing spaces are common LLM glitches:
        # "**Plaster Curing: ** New masonry..." renders oddly and breaks list readability.
        # Tighten only when the closing ** is preceded by whitespace.
        text = re.sub(r"\*\*([^\n*]{1,12000}?)\s+\*\*", r"**\1**", text)
        # Special-case: bold label ends with ":" but model puts the ":" outside or adds extra spaces.
        text = re.sub(r"\*\*([^\n*]{1,12000}?)\s*:\s*\*\*", r"**\1:**", text)
        # Same-line bullets after ":" / ";" (e.g. "include: - **E10**" or "include: * **E10**") break GFM — split so the list starts on its own line with a blank line before it.
        def _fix_inline_leading_bullets(md: str) -> str:
            lines_out: List[str] = []
            for raw_line in md.split("\n"):
                if raw_line.lstrip().startswith("|"):
                    lines_out.append(raw_line)
                    continue
                split_line = re.sub(
                    r"([:;])\s+([-*])\s+(?=\*\*|[\w(])",
                    r"\1\n\n- ",
                    raw_line,
                )
                lines_out.extend(split_line.split("\n"))
            merged: List[str] = []
            for ln in lines_out:
                if re.match(r"^-\s+", ln) and not ln.lstrip().startswith("|"):
                    if merged:
                        last_nonempty = next((x for x in reversed(merged) if x.strip()), "")
                        if (
                            last_nonempty
                            and not last_nonempty.lstrip().startswith("|")
                            and re.search(r"[:;]\s*$", last_nonempty.rstrip())
                            and merged[-1].strip() != ""
                        ):
                            merged.append("")
                merged.append(ln)
            return "\n".join(merged)

        text = _fix_inline_leading_bullets(text)
        # Fix glued "heading-ish" phrases after links / punctuation (common in web snippets).
        # e.g. "... [Technical Sheet](...)Coverage and Performance" / "warranty.Pricing and Packaging"
        text = re.sub(r"(\])(\()", r"\1\2", text)  # no-op, keeps stable regex ordering
        text = re.sub(r"(\))(?=[A-Z])", r") ", text)
        text = re.sub(r"\.(?=[A-Z])", ". ", text)
        # Restore missing breaks after common link labels.
        text = re.sub(
            r"(?i)(\[\s*Technical\s+Sheet\s*\]\([^)]+\))\s*Coverage\s+and\s+Performance",
            r"\1\n\n**Coverage and Performance**",
            text,
        )
        text = re.sub(r"(?i)\bwarranty\s*\.\s*pricing and packaging\b", "Warranty.\n\n**Pricing and Packaging**", text)
        # If the heading got turned into a bullet, undo it.
        text = re.sub(r"(?m)^\s*-\s+\*\*Pricing and Packaging\*\*\s*$", "**Pricing and Packaging**", text)
        # Unescape bold markers so **text** renders as bold (LLM sometimes outputs \*\*)
        text = text.replace(r"\*\*", "**")
        # Remove stray unmatched bold markers on a line by themselves (common in Coverage blocks)
        # e.g. "**11.15–13.01" (no closing **) -> "11.15–13.01"
        text = re.sub(r"^\*\*([^*\n]+)$", r"\1", text, flags=re.MULTILINE)
        text = re.sub(r"\bThat is\s+\*\*", "That is ", text)
        # Fix misplaced closing bold at end of line (e.g. "terrace.**" -> "terrace.")
        text = re.sub(r"\.\*\*\s*$", ".", text, flags=re.MULTILINE)
        # Remove standalone ** / *** and orphan - lines (LLM artifacts that break bullets/sections)
        lines = text.split("\n")
        cleaned: List[str] = []
        for line in lines:
            s = line.strip()
            if re.match(r"^\*{2,5}\s*$", s):
                continue
            if re.match(r"^\-{1,2}\s*$", s):
                continue
            # Heading that is only a hyphen (e.g. "## -" from model glitch) — drop so we don't get broken section
            if re.match(r"^#+\s+\-+\s*$", s) or re.match(r"^#+\s+\*{2}\-?\*{2}\s*$", s):
                continue
            # Strip only triple+ asterisk / horizontal rule tails; do not strip trailing ** (valid bold closer).
            line = re.sub(r"\s{1,128}(\*{3}|\-{3})\s{0,128}$", "", line)
            cleaned.append(line)
        text = "\n".join(cleaned)

        # Convert "bare lines" after an intro line ending with ":" into bullets.
        # Common in PIS extracts: "The warranty is applicable with:" then product names on new lines.
        lines = text.split("\n")
        out2: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            out2.append(line)
            s = (line or "").rstrip()
            if s.endswith(":") and not s.lstrip().startswith(("#", "|")):
                j = i + 1
                converted_any = False
                while j < len(lines):
                    nxt = lines[j]
                    t = (nxt or "").strip()
                    if not t:
                        break
                    if t.startswith(("#", "|")):
                        break
                    if re.match(r"^([-*]|\d+[\.\)])\s+", t):
                        break
                    # Heuristic: looks like a short item line (e.g. product name)
                    if (
                        len(t) <= 80
                        and t[0].isalpha()
                        and t[0].upper() == t[0]
                        and "." not in t
                        and ":" not in t
                        and len(t.split()) <= 10
                    ):
                        out2.append("- " + t)
                        converted_any = True
                        j += 1
                        continue
                    break
                if converted_any:
                    i = j
                    continue
            i += 1
        text = "\n".join(out2)

        text = LLMService._merge_coverage_fact_bullets(text)

        # Indent sub-bullets under section bullets:
        # "- **Product Variants and Finishes**" then multiple bullets should become nested.
        lines = text.split("\n")
        out: List[str] = []
        section_open = False
        for ln in lines:
            s = ln.strip()
            if not s:
                section_open = False
                out.append(ln)
                continue
            is_bullet = bool(re.match(_RE_BULLET_MARKER, s))
            bullet_body = re.sub(_RE_BULLET_MARKER, "", s).strip() if is_bullet else ""
            # A "section bullet" groups following list rows as nested sub-bullets (2-space indent for GFM).
            # Include short title-ish lines without ':' AND bold-only pricing/pack intros like **Pricing (DPL) for White:**
            # (colon inside ** previously skipped nesting and broke pack lists in the UI).
            is_pure_bold_only = bool(re.match(r"^\*\*[^*]+\*\*\s*$", bullet_body))
            is_bold_header_like = bool(re.match(r"^\*\*[^*]+\*\*:?\s*$", bullet_body))
            is_bold_colon_header = bool(re.match(r"^\*\*[^*]{2,60}\*\*:\s*$", bullet_body))
            is_bold_colon_inside = bool(re.match(r"^\*\*[^*]{2,60}:\*\*\s*$", bullet_body))
            is_short_bold_colon_header = (
                bullet_body.startswith("**")
                and bullet_body.endswith("**")
                and ":" in bullet_body
                and len(bullet_body) <= 80
            )
            # Bold-only headers that group following bullets (pricing, PIS application steps, env checks).
            _nest_header_kw = re.compile(
                r"(?i)\b("
                r"pricing|pack\s+sizes?|\bpack\b|\bmrp\b|\bdpl\b|dealer\s+price|price\s+list|"
                r"dilution|thinning|mixing|stirring|application|recoat|primer|"
                r"surface\s+preparation|surface\s+prep|moisture|\bph\b|temperature|weather|"
                r"monsoon|safety|storage|cleaning|sequence|intervals?|dry\s*time|film\s+formation|"
                r"technical\s+specifications?|technical\s+specs\b"
                r")\b"
            )
            nest_header_intro = bool(_nest_header_kw.search(bullet_body))
            # Avoid treating mapping / catalog lines as empty section headers that swallow following bullets.
            _nest_header_deny = bool(
                re.search(r"(?i)\b(competitor\s+equivalent|base\s+options|key\s+features)\b", bullet_body)
                or _NEST_HEADER_DENY_COVERAGE_RE.search(bullet_body)
            )
            is_section_bullet = is_bullet and len(bullet_body) <= 80 and (
                (
                    (":" not in bullet_body)
                    and (
                        bullet_body.startswith("**")
                        or bool(re.match(r"^[A-Z][A-Za-z0-9 &/+\-]{3,}$", bullet_body))
                    )
                )
                or (is_pure_bold_only and nest_header_intro and not _nest_header_deny)
                or (
                    (is_bold_colon_header or is_bold_colon_inside or is_short_bold_colon_header)
                    and not _nest_header_deny
                )
            )
            if is_section_bullet:
                section_open = True
                out.append("- " + bullet_body)
                continue
            # If we're inside a section and encounter another bold header-like bullet,
            # treat it as a sibling top-level section (not nested under previous brand/header).
            if section_open and is_bullet and is_bold_header_like:
                section_open = True
                out.append("- " + bullet_body)
                continue
            if section_open and is_bullet:
                # Nest bullets under the prior section bullet.
                out.append("  - " + bullet_body)
                continue
            out.append(ln if not is_bullet else "- " + bullet_body)
        text = "\n".join(out)
        # Merge coverage continuation bullets: "- 3.25 (30" and "- 35) for 2 coats." into previous bullet (avoids stray bullets from numeric ranges)
        lines = text.split("\n")
        coverage_merged: List[str] = []
        for line in lines:
            s = line.strip()
            def _is_coverage_continuation(t: str) -> bool:
                if not (t.startswith("- ") or t.startswith("* ")):
                    return False
                rest = t[2:].strip()
                if re.match(r"^\d+\.\s+[a-zA-Z]", rest):
                    return False
                if re.match(r"^\d+\.?\d*\s*\(?\s*\d*\)?", rest):
                    return True
                if re.match(r"^\d+\)", rest):
                    return True
                return False
            def _prev_accepts_continuation(prev_line: str) -> bool:
                if not prev_line:
                    return False
                p = prev_line.strip()
                if not (p.startswith("- ") or p.startswith("* ")):
                    return False
                end = p.rstrip()
                return bool(end and (end[-1].isdigit() or end[-1] == "("))
            if _is_coverage_continuation(s) and coverage_merged and _prev_accepts_continuation(coverage_merged[-1]):
                rest = s[2:].strip()
                coverage_merged[-1] = coverage_merged[-1].rstrip() + " - " + rest
                continue
            coverage_merged.append(line)
        text = "\n".join(coverage_merged)
        # Merge split heading "Warranty Periods by" + "Topcoat" when next line starts with Topcoat (not a table row)
        # Also merge "Exterior Wall Warranty by" + "Topcoat" + "System" (two following lines)
        lines = text.split("\n")
        merged: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if (i + 1) < len(lines) and "|" not in lines[i + 1]:
                next_stripped = lines[i + 1].strip()
                # Previous ends with " by" or " by **"; next starts with "Topcoat" or "**Topcoat**"
                if (stripped.endswith(" by") or stripped.endswith(" by **") or stripped.endswith(" by**")):
                    if next_stripped.startswith(_TOPCOAT_BOLD):
                        line = line.rstrip() + " " + _TOPCOAT_BOLD
                        rest = next_stripped[len(_TOPCOAT_BOLD):].strip()
                        merged.append(line)
                        if rest:
                            merged.append(rest)
                        i += 2
                        continue
                    if next_stripped.lower().startswith("topcoat "):
                        line = line.rstrip() + " Topcoat"
                        merged.append(line)
                        rest = next_stripped[8:].strip()  # skip "Topcoat "
                        if rest:
                            merged.append(rest)
                        i += 2
                        continue
                    if next_stripped == "Topcoat" or next_stripped == _TOPCOAT_BOLD:
                        # Check for "Topcoat" then "System" or "System ..." on next line (e.g. "Exterior Wall Warranty by" + "Topcoat" + "System The warranty...")
                        if (i + 2) < len(lines) and "|" not in lines[i + 2]:
                            third = lines[i + 2].strip()
                            if third.lower().startswith("system"):
                                line = line.rstrip() + " " + (_TOPCOAT_BOLD if next_stripped == _TOPCOAT_BOLD else "Topcoat") + " System"
                                merged.append(line)
                                rest = third[6:].strip()  # skip "System"
                                if rest:
                                    merged.append(rest)
                                i += 3
                                continue
                        line = line.rstrip() + " " + (_TOPCOAT_BOLD if next_stripped == _TOPCOAT_BOLD else "Topcoat")
                        merged.append(line)
                        i += 2
                        continue
            merged.append(line)
            i += 1
        text = "\n".join(merged)
        # Fix headings that wrongly end with " The", " While", etc. — move that word to the start of the next non-empty line
        if aggressive:
            _heading_trailing = re.compile(
                r"\s{1,512}(The|While|This|Here|Here's|Both|Following is|Below is|Of course|I hope|To|As|Our|Your|If|When|In|For|Please|It)\s{0,128}$"
            )
            lines = text.split("\n")
            fixed: List[str] = []
            prepend_next = ""
            for line in lines:
                if prepend_next:
                    stripped = line.strip()
                    if stripped and not re.match(r"^#+\s", stripped):
                        line = prepend_next + stripped
                        prepend_next = ""
                    elif stripped:
                        prepend_next = ""
                s = line.strip()
                if re.match(r"^#+\s+.+", s):
                    mo = _heading_trailing.search(s)
                    if mo:
                        word = mo.group(1)
                        line = _heading_trailing.sub("", line).strip()
                        prepend_next = word + " "
                fixed.append(line)
            text = "\n".join(fixed)
        # Fix "for##" or "for ##" merged onto one line (split so heading is on its own line)
        text = re.sub(r"for\s*##\s*", "for\n\n## ", text)
        # Any ": ## Heading" (e.g. "for this product: ## Warranty Coverage") -> put heading on its own line
        text = re.sub(r":\s*##\s*", ":\n\n## ", text)
        # Any mid-line " ## " (e.g. "capabilities. ## **Style**" or "coat. ## **Calista**") -> put heading on its own line (only when space/tab before ##, not newline)
        text = re.sub(r"(\S)([ \t]+)(##\s*)", r"\1\n\n## ", text)
        # Duplicate heading word "## **Calista** **Calista** is" -> "## **Calista**\n\n**Calista** is" so heading is alone
        text = re.sub(
            r"##\s*\*\*([^*]{1,4096})\*\*\s+\*\*\1\*\*\s+",
            r"## **\1**\n\n**\1** ",
            text,
        )
        # Fix "## # SubbrandName" (model wrote extra #) -> "## SubbrandName"
        text = re.sub(r"##\s+#\s+", "## ", text)
        # Strip leading indentation (4+ spaces or tabs) that would turn content into a code block; keep markdown as block-level
        lines = text.split("\n")
        out_lines = []
        for line in lines:
            # Preserve 2-space indentation for nested bullets; only strip when indentation would create a code block (>=4 spaces or any tab).
            has_tab = "\t" in (line[:4] if line else "")
            leading_spaces = len(line) - len(line.lstrip(" "))
            should_strip = has_tab or leading_spaces >= 4
            stripped = line.lstrip() if should_strip else line
            stripped2 = stripped.lstrip()
            if stripped2 and (
                stripped2.startswith("#")
                or stripped2.startswith("|")
                or stripped2.startswith("- ")
                or stripped2.startswith("* ")
                or (len(stripped2) >= 2 and stripped2[0].isdigit() and stripped2[1:2] in (".", ")"))
            ):
                out_lines.append(stripped2 if should_strip else stripped)
            else:
                out_lines.append(line)
        text = "\n".join(out_lines)
        # Replace literal \n (model sometimes outputs backslash-n as text) with real newlines
        text = text.replace("\\n", "\n")
        # Collapse stray newline between "for" and bold product name (e.g. "details for\n\n**Calista Ever Stay**" -> "details for **Calista Ever Stay**")
        text = re.sub(r"\bfor\s{0,64}\n{1,128}\s{0,64}\*\*", "for **", text)
        # Close value bold before "**Application Conditions:**" on the same line (do not match across newlines).
        text = re.sub(
            r"\.[ \t]{1,128}\*\*([A-Za-z][A-Za-z ]{0,320}):\*\*",
            r".**\n\n**\1:**",
            text,
        )
        # 0t) Tab-separated table rows -> pipe-separated GFM (LLM sometimes uses tabs; UI needs |)
        lines = text.split("\n")
        converted: List[str] = []
        for line in lines:
            if "\t" not in line or line.count("\t") < 2:
                converted.append(line)
                continue
            cells = [c.strip() for c in line.split("\t")]
            # Only convert if it looks like a table row: 2+ cells, no cell absurdly long (avoid prose)
            if len(cells) >= 2 and all(len(c) <= 200 for c in cells):
                converted.append("| " + " | ".join(cells) + " |")
            else:
                converted.append(line)
        text = "\n".join(converted)
        # 0t1) Sanitize pipe-table rows with trailing empty cells.
        # Some generators accidentally emit an extra trailing pipe, e.g. "|---|---||",
        # which creates a phantom column and breaks GFM rendering.
        lines = text.split("\n")
        sanitized: List[str] = []
        for line in lines:
            stripped = line.strip()
            # If the model accidentally prefixes a continuation line with a single leading "|",
            # treat it as prose so the later table-continuation merger can do its job.
            if stripped.startswith("|") and stripped.count("|") == 1:
                sanitized.append(stripped[1:].lstrip())
                continue
            if not (stripped.startswith("|") and stripped.count("|") >= 2):
                sanitized.append(line)
                continue
            # Split into cells, removing leading/trailing pipes. Then drop trailing empty cells.
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            while cells and cells[-1] == "":
                cells.pop()
            if not cells:
                sanitized.append(line)
                continue
            sanitized.append("| " + " | ".join(cells) + " |")
        text = "\n".join(sanitized)
        # 0t2) Collapse consecutive separator-only rows (--- | --- | or ---\t---\t---) to one; drop duplicate placeholders
        lines = text.split("\n")
        out_lines: List[str] = []
        prev_was_sep = False
        for line in lines:
            stripped = line.strip()
            # Tab-separated all-dashes placeholder
            if "\t" in stripped and stripped.count("\t") >= 2:
                parts = [p.strip() for p in stripped.split("\t")]
                if all(p in ("---", "") for p in parts):
                    if not prev_was_sep:
                        n = len([p for p in parts if p == "---"])
                        out_lines.append("| " + " | ".join("---" for _ in range(max(2, n))) + " |")
                    prev_was_sep = True
                    continue
            # Pipe-separated separator row
            is_sep = bool(
                re.match(_RE_TABLE_SEP_ROW, stripped)
                or (stripped.startswith("|") and "---" in stripped and stripped.count("|") >= 2)
            )
            if is_sep:
                if not prev_was_sep:
                    n = max(2, stripped.count("|") - 1)
                    out_lines.append("| " + " | ".join("---" for _ in range(n)) + " |")
                prev_was_sep = True
                continue
            prev_was_sep = False
            out_lines.append(line)
        text = "\n".join(out_lines)
        # 0t2b) Remove redundant separator row after the last table data row (avoids stray horizontal rule)
        lines = text.split("\n")
        out_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            is_sep = bool(
                re.match(_RE_TABLE_SEP_ROW, stripped)
                or (stripped.startswith("|") and "---" in stripped and re.match(_RE_TABLE_SEP_ALL, stripped))
            )
            if is_sep and out_lines:
                prev_non_empty = None
                for j in range(len(out_lines) - 1, -1, -1):
                    if out_lines[j].strip():
                        prev_non_empty = out_lines[j].strip()
                        break
                next_non_empty = None
                for k in range(i + 1, len(lines)):
                    if lines[k].strip():
                        next_non_empty = lines[k].strip()
                        break
                # Drop this sep if it follows a data row and is followed by non-table content
                prev_is_data = prev_non_empty and prev_non_empty.startswith("|") and "---" not in prev_non_empty
                next_not_table = next_non_empty is None or not next_non_empty.startswith("|")
                if prev_is_data and next_not_table:
                    i += 1
                    continue
            out_lines.append(line)
            i += 1
        text = "\n".join(out_lines)
        # 0pipe) LLM often outputs table rows without leading/trailing | — fix so GFM parses (every row must start and end with |)
        def _is_sep(ln: str) -> bool:
            s = ln.strip()
            return bool(
                re.match(_RE_TABLE_SEP_ROW, s)
                or (s.startswith("|") and "---" in s and s.count("|") >= 2)
            )
        def _looks_like_sep(ln: str) -> bool:
            s = ln.strip()
            return bool("---" in s and s.count("|") >= 2 and re.match(_RE_TABLE_SEP_ALL, s))
        lines = text.split("\n")
        pipe_fixed: List[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            has_pipes = stripped.count("|") >= 2
            is_separator = _is_sep(stripped)
            looks_sep = _looks_like_sep(stripped)
            prev_ok = pipe_fixed and (pipe_fixed[-1].strip().startswith("|") or _is_sep(pipe_fixed[-1].strip()))
            next_ok = idx + 1 < len(lines) and (_is_sep(lines[idx + 1].strip()) or _looks_like_sep(lines[idx + 1].strip()))
            if looks_sep and not is_separator:
                # Separator-like but missing leading/trailing | — normalize to proper GFM separator
                parts = [p for p in stripped.split("|") if "-" in p or not p.strip()]
                n = max(2, len(parts)) if parts else max(2, stripped.count("|") - 1)
                stripped = "| " + " | ".join("---" for _ in range(n)) + " |"
                pipe_fixed.append(stripped)
            elif has_pipes and not is_separator and (prev_ok or next_ok):
                if not stripped.startswith("|"):
                    stripped = "| " + stripped
                if not stripped.rstrip().endswith("|"):
                    stripped = stripped.rstrip() + " |"
                pipe_fixed.append(stripped)
            else:
                pipe_fixed.append(line)
        text = "\n".join(pipe_fixed)
        # 0caption) If first table row has one more column than the separator, treat first cell as table title -> heading above table
        lines = text.split("\n")
        caption_fixed: List[str] = []
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
                # Parse cells: split by | and strip; filter empty from pipe boundaries
                parts = [p.strip() for p in stripped.split("|")]
                cells = [p for p in parts if p]
                if len(cells) >= 3 and idx + 1 < len(lines):
                    next_stripped = lines[idx + 1].strip()
                    is_sep = bool(
                        re.match(r"^\|[\s\-:]{1,768}\|?\s{0,128}$", next_stripped)
                        or (next_stripped.startswith("|") and "---" in next_stripped)
                    )
                    if is_sep:
                        sep_cols = max(2, next_stripped.count("|") - 1)
                        if len(cells) == sep_cols + 1:
                            caption_fixed.append("## " + cells[0])
                            caption_fixed.append("")
                            caption_fixed.append("| " + " | ".join(cells[1:]) + " |")
                            idx += 1
                            continue
            caption_fixed.append(line)
            idx += 1
        text = "\n".join(caption_fixed)
        # 0sep) Separator row must match header column count (e.g. |---| with 2 cols after 3-col header -> | --- | --- | --- |)
        lines = text.split("\n")
        fixed: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            is_sep = bool(
                re.match(r"^\|[\s\-:]{1,768}\|?\s{0,128}$", stripped)
                or (stripped.startswith("|") and "---" in stripped and re.match(r"^[\s\-:|]{1,4096}$", stripped))
            )
            if is_sep and fixed:
                # Find last non-blank line (table header)
                header_line = None
                for j in range(len(fixed) - 1, -1, -1):
                    if fixed[j].strip():
                        header_line = fixed[j].strip()
                        break
                if header_line and header_line.startswith("|") and "---" not in header_line:
                    header_cols = max(2, header_line.count("|") - 1)
                    sep_cols = max(2, stripped.count("|") - 1) if "|" in stripped else 2
                    if sep_cols < header_cols:
                        line = "| " + " | ".join("---" for _ in range(header_cols)) + " |"
            fixed.append(line)
            i += 1
        text = "\n".join(fixed)
        # 0close) Last table row with closing prose in last cell -> end row with placeholder, then paragraph
        _closing_phrase = r"(?:Please note that|Is there a specific|I'm here to help|For a complete (?:list|listing)|You can explore|just a glimpse|This is just a glimpse)"
        def _split_closing_prose(ln: str) -> str:
            if not ln.strip().startswith("|") or ln.count("|") < 2:
                return ln
            parts = ln.split("|")
            if len(parts) < 3:
                return ln
            last_cell = (parts[-2] or parts[-1] or "").strip()
            if not re.search(_closing_phrase, last_cell, re.IGNORECASE):
                return ln
            new_cells = parts[:-2] + [" — ", ""]
            return "|".join(new_cells).rstrip() + "\n\n" + last_cell
        text = "\n".join(_split_closing_prose(ln) for ln in text.split("\n"))
        # 0) HTML line breaks -> newlines (UI does not render HTML; <br> shows literally)
        text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
        # 0a) AGGRESSIVE: any line with ATX heading then pipe table on same line -> split (no $ anchor so we always catch)
        text = re.sub(
            rf"(^#{{2,6}}\s+{_MD_NO_PIPE})\s{{1,128}}(\|{_MD_NO_NL})",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0b) Table boundaries: ensure blank line before table when preceding text runs into header (e.g. "**4 years**. | Warranty |")
        text = re.sub(r"([.!?])\s+(\|)", _REPL_G1_DBL_NL_G2, text)
        # 0b1) Intro sentence then table on same line: "...comparison of the two paints: | Feature |" -> split so table on new line (skip lines that start with |)
        text = re.sub(
            r"(^[^|\n]{1,65536}:\s{1,128})(\|[^\n]{1,65536})$",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0b2) Table rows concatenated on one line: "| A | B | | --- |" or "| A | B | | **Feature** |" -> split so each row on its own line
        text = re.sub(r" \|\s*\|(\s*---)", r" |\n|\1", text)
        text = re.sub(r" \|\s*\|(\s*\*\*)", r" |\n|\1", text)
        # 0c) Last table row merged with next section (e.g. "| 3 years | **Replacement Cost Coverage:**") -> end row, blank line, then section
        text = re.sub(
            r"\s{0,128}\|\s{0,128}\*\*([^*]{1,8192})\*\*:\s{0,128}$",
            r" |\n\n**\1:**",
            text,
            flags=re.MULTILINE,
        )
        # 0c1) Last table row merged with ATX heading on same line (e.g. "| A | B | ### Key Highlights #### Sub") -> end row, blank line, then heading
        text = re.sub(
            rf"\|\s{{1,128}}(#{{2,6}}\s+{_MD_NO_NL})$",
            r" |\n\n\1",
            text,
            flags=re.MULTILINE,
        )
        # 0c2) Heading and table on same line: "## Product Comparison | Feature | ..." or "### ... | Feature |" -> split so heading and table parse
        text = re.sub(
            rf"(^#{{2,4}}\s+{_MD_NO_NL_PIPE})\s{{1,128}}(\|{_MD_NO_NL})$",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0c3) Heading and bold subheading on same line: "### Key Highlights **Calista Ever Clear**" -> "### Key Highlights\n\n**Calista Ever Clear**"
        text = re.sub(
            rf"(^#{{2,4}}\s+{_MD_NO_NL_STAR})\s{{1,128}}(\*\*[^*]{{1,8192}}\*\*)",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0c4) Two ATX headings on same line: "### Key Highlights #### One Pure Elegance (Interior)" -> split so each heading on its own line
        text = re.sub(
            rf"(^#{{2,4}}\s+{_MD_NO_NL_HASH})\s{{1,128}}(#{{3,6}}\s+{_MD_NO_NL})$",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0c5) Heading + bold then body on same line: "#### **One True Vision (Exterior)** This paint is..." -> split so body on next line
        text = re.sub(
            r"(^#{2,6}\s+\*\*[^*]{1,8192}\*\*)\s{1,128}([A-Z][^\n]{0,65535})$",
            lambda m: f"{m.group(1)}\n\n{m.group(2)}",
            text,
            flags=re.MULTILINE,
        )
        # 0d) Heading and body on same line — can split valid titles that contain "The …" etc.; opt-in only.
        if aggressive:
            _split_prefixes = (
                "here",
                "here's",
                "both",
                "this",
                "the",
                "while",
                "i hope",
                "of course",
                "below is",
                "following is",
                "to",
                "as",
                "our",
                "your",
                "if",
                "when",
                "in",
                "for",
                "please",
                "it",
                "provides",
                "offers",
            )

            def _split_heading_body_same_line(m: re.Match) -> str:
                head, body = m.group(1), m.group(2)
                b = (body or "").lstrip()
                low = b.lower()
                if any(low.startswith(p) for p in _split_prefixes):
                    return head + "\n\n" + b
                return m.group(0)

            text = re.sub(
                r"(^#{2,4}\s+[^\n]{1,65536}?)\s{1,128}([^\n]{1,65536})$",
                _split_heading_body_same_line,
                text,
                flags=re.MULTILINE,
            )
        # 0d1) Body text followed by a heading on the same line: "...source. ## Product Variants" -> split
        text = re.sub(r"([a-z0-9.!?])\s{1,128}(#{1,6}\s{1,64}[A-Z])", _REPL_G1_DBL_NL_G2, text)
        # 0d1a) "--- ## Heading" on one line (start or mid-line) -> put ## Heading on its own line (avoid --- and ## concatenated)
        text = re.sub(
            r"^---\s{0,64}##\s{1,128}([^\n]{1,8000})$",
            "\n\n## \\1",
            text,
            flags=re.MULTILINE,
        )
        # 0d1a2) Mid-line " --- ## Heading" (e.g. after a sentence) -> new paragraph + ## Heading
        text = re.sub(
            r"([.!)])\s{1,128}---\s{0,64}##\s{1,128}",
            r"\1\n\n## ",
            text,
        )
        text = re.sub(
            r"\s{1,128}---\s{0,64}##\s{1,128}",
            r"\n\n## ",
            text,
        )
        # 0d1b) List item (or any line) ending with " ### Heading" -> put heading on its own line so it renders
        text = re.sub(
            r"^([^#\n][^\n]{0,16000}?)\s{1,128}(###\s{1,128}[^\n]{1,8000})\s{0,128}$",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )
        # 0d1c) Heading with repeated phrase at end (e.g. "## Calista Ever Clear (Interior Emulsion) Calista Ever Clear") -> remove duplicate
        def _dedupe_heading_trailing(txt: str) -> str:
            out_lines = []
            for line in txt.split("\n"):
                m = re.match(r"^(#+\s{1,64})(.{1,16000})$", line.strip())
                if not m:
                    out_lines.append(line)
                    continue
                prefix, content = m.group(1), m.group(2).strip()
                words = content.split()
                if len(words) < 4:
                    out_lines.append(line)
                    continue
                # If last 2–5 words exactly match the first 2–5 words, remove the trailing duplicate
                for n in range(2, min(6, len(words) // 2 + 1)):
                    if len(words) <= n:
                        break
                    trailing = " ".join(words[-n:])
                    start_phrase = " ".join(words[:n])
                    if trailing == start_phrase:
                        content = " ".join(words[:-n]).strip()
                        break
                out_lines.append(prefix + content)
            return "\n".join(out_lines)
        text = _dedupe_heading_trailing(text)
        # 0d2) Over-long headings that read like full sentences (e.g. "### Why Choose X? Brand provides ..."):
        # split after first ?, :, or . so only the short phrase stays in the heading and the rest becomes a paragraph.
        def _split_long_heading_sentences(txt: str) -> str:
            lines_local = txt.split("\n")
            out_local: List[str] = []
            for ln in lines_local:
                stripped_ln = ln.strip()
                m = re.match(r"^(#{2,4}\s{1,64})(.{1,16000})$", stripped_ln)
                if not m:
                    out_local.append(ln)
                    continue
                prefix, content = m.group(1), m.group(2).strip()
                # Heuristic: treat as over-long heading when very long OR has a clear sentence break
                has_break = re.search(r"(\?|:|\.)\s+[A-Z]", content)
                if not has_break or len(content) <= 90:
                    out_local.append(ln)
                    continue
                br = has_break
                cut_idx = br.start(1) + 1  # include the punctuation
                heading_text = content[:cut_idx].strip()
                rest_first = br.group(0)[-1]
                rest_tail = content[br.end(0):]
                rest_text = (rest_first + rest_tail).strip()
                out_local.append(prefix + heading_text)
                if rest_text:
                    out_local.append("")
                    out_local.append(rest_text)
            return "\n".join(out_local)

        text = _split_long_heading_sentences(text)
        # 0e) Table rows broken across lines: GFM requires one line per row; merge continuation lines (line starting with | but prev row line doesn't end with |)
        lines = text.split("\n")
        sep_pattern = re.compile(_RE_TABLE_SEP_PREFIX)
        merged: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if stripped.startswith("|") and merged:
                if stripped == "|":
                    # Standalone | = close the previous row
                    for j in range(len(merged) - 1, -1, -1):
                        p = merged[j].strip()
                        if not p:
                            continue
                        if p.startswith("|") and not p.endswith("|") and not sep_pattern.match(p):
                            merged[j] = merged[j].rstrip() + " |"
                        break
                    i += 1
                    continue
                if not sep_pattern.match(stripped):
                    # Find the last line that looks like an incomplete table row (starts with |, doesn't end with |)
                    last_row_idx = None
                    for j in range(len(merged) - 1, -1, -1):
                        p = merged[j].strip()
                        if not p:
                            continue
                        if p.startswith("|") and not sep_pattern.match(p):
                            if not p.endswith("|"):
                                last_row_idx = j
                            break
                    if last_row_idx is not None:
                        rest = stripped[1:].strip()
                        # Do not merge a line that already has cell boundaries — it is a new table row.
                        # Merging it into the previous incomplete row glues coverage/dilution into the
                        # prior column and shifts all following columns (common with exterior primer tables).
                        if "|" in rest:
                            merged[last_row_idx] = merged[last_row_idx].rstrip() + " |"
                            merged.append(line)
                            i += 1
                            continue
                        # Next line starts like a new cell (coverage / dilution / warranty), not mid-sentence prose.
                        rest_st = rest.lstrip()
                        if rest_st and (
                            rest_st[0].isdigit()
                            or (rest_st[0] == "(" and len(rest_st) > 1 and rest_st[1].isdigit())
                        ):
                            merged[last_row_idx] = merged[last_row_idx].rstrip() + " |"
                            merged.append(line)
                            i += 1
                            continue
                        merged[last_row_idx] = merged[last_row_idx].rstrip() + " " + rest
                        i += 1
                        continue
            merged.append(line)
            i += 1
        text = "\n".join(merged)

        # 0e2) Orphan lines inside tables: sometimes the model breaks a cell onto the next line without a leading '|'.
        # Example (broken):
        # | Coverage | Surface ... |
        # 130-150 (2 coats)
        # | Next feature | ... |
        # Fix by merging the orphan line into the previous table row's last cell when we are clearly inside a table block.
        lines = text.split("\n")
        fixed: List[str] = []
        i = 0
        sep_re = re.compile(r"^\|[\s\-:]{1,768}\|")
        def _is_table_row(ln: str) -> bool:
            s = (ln or "").strip()
            return s.startswith("|") and s.count("|") >= 2
        def _is_sep(ln: str) -> bool:
            return bool(sep_re.match((ln or "").strip()))
        def _is_data_row(ln: str) -> bool:
            s = (ln or "").strip()
            return _is_table_row(s) and not _is_sep(s) and "---" not in s
        def _in_table_context(prev_idx: int) -> bool:
            # Look back a few lines for a separator row, indicating an active table.
            for j in range(prev_idx, max(-1, prev_idx - 6), -1):
                if j < 0:
                    break
                if _is_sep(lines[j]):
                    return True
            return False
        def _looks_like_cell_continuation(s: str) -> bool:
            t = (s or "").strip()
            if not t or t.startswith(("#", "|", "- ", "* ")):
                return False
            # Do not merge section headings into table rows.
            if re.match(r"(?i)^(pricing|pack listing|comparison)\b", t):
                return False
            if len(t) > 90:
                return False
            # Common continuation patterns: numeric ranges, units, parentheses.
            if re.search(r"\b\d", t) and any(x in t.lower() for x in ("coat", "coats", "sq", "sq.", "ft", "l/", "ltr", "%")):
                return True
            if t.startswith(("(", "₹")):
                return True
            if re.match(r"^\d+\s*[-–]\s*\d+", t):
                return True
            return False
        while i < len(lines):
            ln = lines[i]
            s = (ln or "").strip()
            next_is_table = False
            if i + 1 < len(lines):
                nxt = lines[i + 1]
                next_is_table = _is_table_row(nxt)
            if (
                fixed
                and _is_data_row(fixed[-1])
                and not _is_table_row(ln)
                and (_looks_like_cell_continuation(s) or (next_is_table and _in_table_context(i - 1)))
                and _in_table_context(i - 1)
            ):
                # Merge into the most-likely cell in the previous row.
                # Heuristic: append to the longest non-placeholder cell (avoids appending to trailing "—" columns).
                prev = fixed[-1].strip()
                parts = [p.strip() for p in prev.split("|")]
                cells = [p for p in parts if p != ""]
                if len(cells) >= 2:
                    placeholders = {"—", "-", "na", "n/a", "not specified", "not available"}
                    best_i = 0
                    best_len = -1
                    for ci, c in enumerate(cells):
                        cl = (c or "").strip().lower()
                        if cl in placeholders:
                            continue
                        ln_c = len(c.strip())
                        if ln_c > best_len:
                            best_len = ln_c
                            best_i = ci
                    cells[best_i] = (cells[best_i].rstrip() + " " + s).strip()
                    fixed[-1] = "| " + " | ".join(cells) + " |"
                else:
                    # Fallback: tack onto end before closing pipe
                    prev2 = fixed[-1].rstrip()
                    if prev2.endswith("|"):
                        prev2 = prev2[:-1].rstrip()
                        fixed[-1] = prev2 + " " + s + " |"
                    else:
                        fixed[-1] = prev2 + " " + s
                i += 1
                continue
            fixed.append(ln)
            i += 1
        text = "\n".join(fixed)

        # 1) Headings: ensure space after ##, ###, or #### (GFM requires it)
        text = re.sub(r"^(#{2,4})([^\s#])", _REPL_G1_SPACE_G2, text, flags=re.MULTILINE)
        # Preserve ### and #### so frontend can style h2 vs h3 (no flattening to ##)
        lines = text.splitlines()
        out: list[str] = []
        for line in lines:
            stripped = line.strip()
            # Blank line before heading so GFM parses as block
            if stripped.startswith("##") and out and out[-1].strip() != "":
                out.append("")
            # Normalize * bullets to - (frontend supports both; numbered lists 1. 2. 3. are preserved for <ol>)
            if stripped.startswith("* ") and not stripped.startswith("**"):
                indent = line[: len(line) - len(line.lstrip())]
                line = indent + "- " + stripped[2:]
            out.append(line)
        text = "\n".join(out)
        # Split multiple bullets on one line only when the line already starts as a list item.
        # The old global split turned "30 - 40%", "50 - 60", and hyphenated prose into broken lines.
        def _split_bullet_line(match: re.Match) -> str:
            prefix, rest = match.group(1), match.group(2)
            if "|" in rest:
                return match.group(0)
            stripped = rest.lstrip()
            if not (stripped.startswith("- ") or stripped.startswith("* ")):
                return match.group(0)

            def _bullet_space_repl(m: re.Match) -> str:
                full = m.string
                start = m.start()
                if start > 0 and full[start - 1].isdigit():
                    end = m.end()
                    if end < len(full) and full[end].isdigit():
                        return m.group(0)
                return "\n" + m.group(1) + " "

            rest = re.sub(r"\s{1,128}([*\-])\s{1,128}", _bullet_space_repl, rest)
            return prefix + rest

        text = re.sub(r"^(\s*)([^\n]{1,32000})$", _split_bullet_line, text, flags=re.MULTILINE)
        # Heading + bullet on same line / colon + bullet — can break prose; opt-in only.
        if aggressive:
            text = re.sub(
                r"(^#{2,3}\s+[^\n]{1,65536}?)(\s{1,128})([-*])\s",
                r"\1\n\n\3 ",
                text,
                flags=re.MULTILINE,
            )
            text = re.sub(r"(:\s+)([*\-]\s+)", r":\n\n\2", text)
        # Final cleanup: remove any stray lines that are only asterisks or lone dashes
        final_lines = []
        for ln in text.split("\n"):
            s = ln.strip()
            if re.match(r"^\*{2,5}\s*$", s):
                continue
            if re.match(r"^\-{1,2}\s*$", s):
                continue
            final_lines.append(ln)
        text = "\n".join(final_lines)
        text = re.sub(_RE_TRIPLE_PLUS_NL, "\n\n", text)
        
        # 2) Numbered items appended to end of paragraphs: "...paragraph. 1. Heading" -> "...paragraph.\n\n1. Heading"
        text = re.sub(r"([.!:?])\s{1,128}(\d{1,4}\.\s{1,64}[A-Z])", _REPL_G1_DBL_NL_G2, text)
        # Same as above but step title begins with bold: "...hours. 2. **Primer application**" -> newline
        text = re.sub(r"([.!:?])\s{1,128}(\d{1,4}\.\s{1,128}\*\*)", _REPL_G1_DBL_NL_G2, text)
        # Also split when the model omits punctuation before the step marker: "... I30 1. Primer ..." (avoid decimals)
        text = re.sub(r"([A-Za-z0-9])\s{1,128}(\d{1,4})\.\s{1,128}(?=[A-Z])", r"\1\n\n\2. ", text)
        # Also split when the step title begins with bold and punctuation is missing: "... I30 1. **Surface prep**"
        text = re.sub(r"([A-Za-z0-9])\s{1,128}(\d{1,4})\.\s{1,128}(?=\*\*)", r"\1\n\n\2. ", text)
        # Headings that accidentally end with a trailing step marker: "## Steps for Applying I30 1." -> heading + "1."
        text = re.sub(
            r"^(#{2,4}\s{1,128}[^\n]{1,16000}?)\s{1,128}(\d{1,4})\.\s*$",
            r"\1\n\n\2.",
            text,
            flags=re.MULTILINE,
        )
        # Headings that contain body text after a hyphen: "## Post-painting care - Dust ..." -> split so heading renders cleanly
        # Keep "## X - Y" titles only when it's clearly a title (short) — here we assume heading + " - " + sentence.
        text = re.sub(
            r"^(#{2,4})\s{1,128}([^\n]{1,16000}?)\s{1,128}-\s{1,128}([A-Z][^\n]{0,16000})$",
            r"\1 \2\n\n\3",
            text,
            flags=re.MULTILINE,
        )

        # Promote nested bullets when a bullet ends with ":" (common in guidelines sections).
        # Example:
        # - **Do not apply** if:
        # - Ambient temperature ...
        # becomes:
        # - **Do not apply** if:
        #   - Ambient temperature ...
        lines = text.split("\n")
        nested: List[str] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            nested.append(ln)
            # A list item that is a "parent" cue
            if re.match(r"^[-*]\s{1,128}[^\n]{1,2000}:\s*$", s) and not s.startswith("|"):
                j = i + 1
                # Indent immediate following bullets until we hit a blank, heading, table row, or a non-bullet line.
                while j < len(lines):
                    nxt = lines[j]
                    ns = nxt.strip()
                    if not ns:
                        break
                    if ns.startswith("#") or ns.startswith("|"):
                        break
                    if re.match(_RE_BULLET_MARKER, ns):
                        # Only indent bullets that are not already indented.
                        if not nxt.startswith("  "):
                            lines[j] = "  " + ns
                        j += 1
                        continue
                    break
                i = j
                continue
            i += 1
        text = "\n".join(lines)

        # Promote nested bullets for common section bullets that often appear without a colon.
        # Example:
        # - Key Features
        # - **Washability**: ...
        # becomes nested under "Key Features" so the UI shows a proper hierarchy.
        lines = text.split("\n")
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            # Parent cue: "- Key Features" / "- Technical Specifications" (optionally bolded)
            if (
                re.match(r"^[-*]\s+(?:\*\*)?(key features|technical specifications)(?:\*\*)?\s*$", s, re.IGNORECASE)
                and not s.startswith("|")
            ):
                j = i + 1
                while j < len(lines):
                    nxt = lines[j]
                    ns = nxt.strip()
                    if not ns:
                        break
                    if ns.startswith("#") or ns.startswith("|"):
                        break
                    if re.match(_RE_BULLET_MARKER, ns):
                        if not nxt.startswith("  "):
                            lines[j] = "  " + ns
                        j += 1
                        continue
                    break
                i = j
                continue
            i += 1
        text = "\n".join(lines)

        # Enforce strict sibling brand/category headers with nested item bullets.
        # If a top-level bold header bullet (often brand/category) is followed by plain bullets,
        # keep the header at level 0 and indent only its detail rows until next header/section break.
        lines = text.split("\n")
        normalized_levels: List[str] = []
        in_header_block = False
        for ln in lines:
            s = ln.strip()
            if not s:
                in_header_block = False
                normalized_levels.append(ln)
                continue
            if s.startswith("#") or s.startswith("|"):
                in_header_block = False
                normalized_levels.append(ln)
                continue
            if re.match(r"^-\s+\*\*[^*\n]{2,80}(?::)?\*\*:?$", s) and not _NEST_HEADER_DENY_COVERAGE_RE.search(s):
                in_header_block = True
                normalized_levels.append("- " + re.sub(_RE_BULLET_MARKER, "", s))
                continue
            if in_header_block and re.match(r"^-\s+", s) and not re.match(r"^-\s+\*\*", s):
                normalized_levels.append("  " + s)
                continue
            if re.match(r"^-\s+\*\*", s):
                in_header_block = False
            normalized_levels.append(ln)
        text = "\n".join(normalized_levels)
        
        # 3) Heading text that has body text right after it on the same line: "1. Cleaning: Ensure..." -> "1. Cleaning:\n\nEnsure..."
        text = re.sub(
            r"(^\d{1,4}\.\s{1,64}[A-Za-z\s]{1,400}:)\s{0,128}([A-Z][a-z])",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE,
        )

        # 4) Ordered lists split across lines: "2.**" / "3.**" alone, or "follow karein: 1." + body on next line
        text = LLMService._merge_broken_ordered_list_markdown(text)

        # Last: fix common LLM markdown glitches that break the chat renderer (do after all other line rewrites).
        # Headings like "## Compare X and Y -" (decorative trailing dash) — strip so UI does not show " -" in the title.
        text = re.sub(
            r"(^#{2,6}\s{1,128}[^\n]{1,16000}?)\s{1,128}-\s*$",
            r"\1",
            text,
            flags=re.MULTILINE,
        )
        text = re.sub(r"(\bat least)\s{0,64}\n{1,128}\s{0,64}(\*\*)", r"\1 \2", text, flags=re.IGNORECASE)
        # "…from the\n\n**date of purchase**" — model inserts a paragraph break before bold mid-sentence (looks broken in UI).
        text = re.sub(r"(?i)\b(the|a|an)\s{0,64}\n{1,128}(\*\*[a-z])", r"\1 \2", text)
        # Same class: "If you mean\n\n**inside walls**" / "When you say\n\n**exterior**" (lead-in + bold, not a real paragraph).
        text = re.sub(
            r"(?i)\b("
            r"if you mean|when you mean|if you say|when you say|"
            r"if you refer to|when you refer to|if you're talking about|when you're talking about|"
            r"if you are talking about|when you are talking about"
            r")\s{0,64}\n{1,128}(\*\*)",
            r"\1 \2",
            text,
        )
        # Orphan ATX line with no title text before another heading (e.g. "##\n\n## Warranty coverage").
        text = re.sub(
            r"^#{1,6}\s{0,64}\n{1,128}(?=^#{1,6}\s{1,128}\S)",
            "",
            text,
            flags=re.MULTILINE,
        )
        # "## Warranty … Pure Elegance The warranty document…" — body glued into the heading line (GFM treats trailing "- " oddly).
        text = re.sub(
            r"(^#{2,4}\s{1,128}[^\n]{1,16000}?)\s{1,128}(The\s{1,128}(?:warranty|document|context|following|table|chart|list|information|"
            r"answer|answers|below|above|provided|available|user|product|warranty\s{1,64}document|information\s{1,64}sheet)[^\n]{0,16000})$",
            _REPL_G1_DBL_NL_G2,
            text,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        # "…lists these exclusions: -\n\n**Efflorescence**" — stray hyphen before list; first item missing "-".
        text = re.sub(r":\s{0,64}-\s{0,64}\n{1,128}(\*\*)", r":\n\n- \1", text)
        # Standalone **Item** line immediately before a "- " bullet line (first list item forgot the marker).
        text = re.sub(r"(\n\n)(\*\*[^*\n]+\*\*)\n(-\s)", r"\1- \2\n\3", text)
        # "## …\n\n**First point** …\n- **Second point**" — first paragraph is a list item but missing "- ".
        # Use \n+ between heading and body (other normalizers sometimes collapse \n\n to \n before this runs).
        text = re.sub(
            r"(^#{2,6}\s{1,128}[^\n]{1,16000})\n{1,128}(\*\*[^\n]{1,8000})\n(-\s)",
            r"\1\n\n- \2\n\3",
            text,
            flags=re.MULTILINE,
        )
        # Missing space before bold (opening **): "aapko**E50**" / "hai**Premium**" /
        # "approximately**₹1,260**" -> add a space so markdown parses emphasis.
        # Restrict to likely opening-bold starts (alnum/currency/paren) to avoid touching closing "**:".
        text = re.sub(r"([^\s\*(])(?=\*\*[\w₹$€£(])", r"\1 ", text)

        # Auto-link bare URLs so they render as clickable links in the UI.
        # Use angle-bracket autolink form: <https://example.com>
        # Avoid touching URLs already inside markdown links (...) or already wrapped in <>.
        def _autolink_urls(md: str) -> str:
            pat = re.compile(r"(?<![\(<])\bhttps?://[^\s)>\]]+")
            def repl(m: re.Match) -> str:
                url = m.group(0)
                # If it's already part of a markdown link destination like ](https://...), skip.
                if m.start() >= 2 and md[m.start()-2:m.start()] == "](":
                    return url
                return f"<{url}>"
            return pat.sub(repl, md)

        text = _autolink_urls(text)

        # Final table repair: merge non-pipe continuation lines that appear between two table rows.
        # This catches cases that earlier passes miss after other formatting rewrites.
        lines = text.split("\n")
        out_lines: List[str] = []
        sep_re = re.compile(r"^\|[\s\-:]{1,768}\|")
        def _is_table(ln: str) -> bool:
            s = (ln or "").strip()
            return s.startswith("|") and s.count("|") >= 2
        def _is_sep(ln: str) -> bool:
            return bool(sep_re.match((ln or "").strip()))
        def _is_data(ln: str) -> bool:
            s = (ln or "").strip()
            return _is_table(s) and not _is_sep(s)
        i = 0
        while i < len(lines):
            ln = lines[i]
            if out_lines and _is_data(out_lines[-1]) and not _is_table(ln):
                # Collect continuation block until next table row or blank break.
                cont: List[str] = []
                j = i
                while j < len(lines):
                    t = (lines[j] or "").strip()
                    if _is_table(lines[j]):
                        break
                    # Allow blank lines between wrapped cell fragments (normalizers may insert them).
                    if not t:
                        j += 1
                        continue
                    # Never treat a new section heading as a cell continuation.
                    if re.match(r"(?i)^(pricing|pack listing|comparison)\b", t):
                        break
                    if t.startswith(("#", "- ", "* ")):
                        break
                    cont.append(t)
                    j += 1
                if cont and j < len(lines) and _is_table(lines[j]):
                    prev = out_lines[-1].strip()
                    parts = [p.strip() for p in prev.split("|")]
                    cells = [p for p in parts if p != ""]
                    if len(cells) >= 2:
                        placeholders = {"—", "-", "na", "n/a", "not specified", "not available"}
                        best_i = 0
                        best_len = -1
                        for ci, c in enumerate(cells):
                            cl = (c or "").strip().lower()
                            if cl in placeholders:
                                continue
                            ln_c = len(c.strip())
                            if ln_c > best_len:
                                best_len = ln_c
                                best_i = ci
                        cells[best_i] = (cells[best_i].rstrip() + " " + " ".join(cont)).strip()
                        out_lines[-1] = "| " + " | ".join(cells) + " |"
                        i = j
                        continue
            out_lines.append(ln)
            i += 1
        text = "\n".join(out_lines)
        text = LLMService._balance_gfm_bold_lines(text)
        # Fix common broken bold pattern from Hinglish alternatives, e.g. "**47.5 (ya **4.41)**"
        # and normalize it to plain numeric text before unit enrichment.
        _md_num = r"\d+(?:\.\d+)?"
        text = re.sub(
            rf"\*\*({_md_num})\s*\(\s*(?:ya|or)\s*\*\*({_md_num})\s*\)",
            r"\1 (ya \2)",
            text,
            flags=re.IGNORECASE,
        )
        # Coverage/dilution unit enrichment (non-destructive, only when obvious units are missing).
        lines_u = text.split("\n")
        fixed_u: List[str] = []
        for ln in lines_u:
            s = ln
            low = s.lower()
            if "coverage" in low:
                has_cov_unit = bool(_COVERAGE_AREA_UNITS_RE.search(s))
                has_per_l = bool(re.search(r"(?i)/\s*l\b|\bper\s*(?:litre|liter|l)\b", s))
                nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", s)]
                # Common pair: 47.5 and 4.41 without units -> likely sq ft/L and sq m/L representation.
                if (not has_cov_unit or not has_per_l) and len(nums) >= 2:
                    a, b = nums[0], nums[1]
                    big = a if a >= b else b
                    small = b if a >= b else a
                    if big >= 10 and small <= 10 and re.search(r"(?i)\b(ya|or)\b", s):
                        s = re.sub(
                            r"(?i)(coverage[^:\n]{0,200}:\s{0,64})(.{1,2000})$",
                            rf"\1{big:g} sq ft/L (ya {small:g} sq m/L)",
                            s,
                        )
                elif not has_cov_unit and re.search(r"(?i)\bcoverage\s{0,64}:\s{0,64}\d", s):
                    # Fallback when we have one number and no visible unit token.
                    s = re.sub(
                        r"(?i)\bcoverage\s{0,64}:\s{0,64}([^\n]{1,2000})$",
                        r"Coverage: \1 (units as per source)",
                        s,
                    )
            if "dilution" in low:
                if re.search(r"(?i)\bdilution\b", s) and not re.search(r"(?i)\b\d{1,6}\s{0,16}%", s):
                    # "0 dilution" -> "0% dilution" (safe and explicit)
                    s = re.sub(r"(?i)\b0\s*dilution\b", "0% dilution", s)
            fixed_u.append(s)
        text = "\n".join(fixed_u)

        return text

    @staticmethod
    def _parse_and_strip_sources_used(text: str) -> tuple[str, set[int], bool]:
        """Strip trailing SOURCES_USED line; return (cleaned_text, indices, had_explicit_line).

        had_explicit_line is True when a SOURCES_USED line was present (even if "none").
        If no line was found, had_explicit_line is False (caller may treat citations as unparsed).
        """
        if not text:
            return text, set(), False
        text = clip_text_for_regex(text)
        used: set[int] = set()
        pattern = re.compile(
            r"\n?\s{0,128}SOURCES_USED\s{0,128}:\s{0,128}([^\n]{1,4096}?)\s{0,128}$",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        if not match:
            return text, used, False
        raw = (match.group(1) or "").strip()
        low = raw.lower()
        if low in ("none", "n/a", "-", "nil", "null"):
            text = pattern.sub("", text).strip()
            text = re.sub(_RE_TRIPLE_PLUS_NL, "\n\n", text)
            return text, set(), True
        for part in re.split(r"[\s,]{1,128}", raw):
            if part.isdigit():
                used.add(int(part))
        text = pattern.sub("", text).strip()
        text = re.sub(_RE_TRIPLE_PLUS_NL, "\n\n", text)
        return text, used, True

    @staticmethod
    def _is_measurement_slash_fragment(fragment: str) -> bool:
        """True when a slash-separated token is a paint coverage UoM, not a file path."""
        raw = (fragment or "").strip()
        if not raw:
            return False
        body = raw.lstrip("/\\")
        parts = [p for p in re.split(r"[\\/]", body) if p]
        if len(parts) < 2:
            return False
        if all(_MEASUREMENT_SLASH_DENY_RE.fullmatch(p.strip()) for p in parts[:2]):
            return True
        if _MEASUREMENT_SLASH_DENY_RE.search(parts[0]) and _MEASUREMENT_SLASH_DENY_RE.search(parts[-1]):
            return True
        return False

    @staticmethod
    def _strip_paths_from_response(text: str) -> str:
        """Remove file paths and @path references so they never leak to the user."""
        if not text:
            return text
        # Windows path (e.g. c:\Users\... or C:/path)
        text = re.sub(r"\b[A-Za-z]:[\\/][^\s\]\)\}\"]*", "", text)
        # @path including Windows paths (e.g. @c:\Users\...\file.txt:938-1179)
        text = re.sub(r"@[A-Za-z]:\\[^\s]*", "", text)
        text = re.sub(r"@[^\s\]\)\}\"]*(?::\d+(?:-\d+)?)?", "", text)
        # Trailing path-like segments (path/with/slashes) — keep coverage UoM (sq.ft/kg, ft/L).
        def _strip_pathlike(m: re.Match[str]) -> str:
            if LLMService._is_measurement_slash_fragment(m.group(0)):
                return m.group(0)
            return ""

        text = _PATHLIKE_SLASH_RE.sub(_strip_pathlike, text)
        # Collapse horizontal whitespace only. Do not merge newlines (\s{2,} used to
        # destroy blank lines and glued headings to body — breaks GFM lists/tables).
        lines = text.split("\n")
        collapsed = [re.sub(r"[ \t]{2,}", " ", line) for line in lines]
        return "\n".join(collapsed).strip()

    @staticmethod
    def _strip_inline_citations(text: str) -> str:
        """Remove inline citation markers and trailing source sections from LLM output."""
        if not text:
            return text

        # Remove bracketed citations like: [Product - DOC, Page 1] — bounded inner spans (S5852).
        cleaned = re.sub(
            r"\s{0,128}\[[^\[\]]{1,512} - [^\[\]]{1,512}, Page \d{1,4}\]\s{0,128}",
            " ",
            text,
        )

        # Drop any trailing "Sources"/"Citations"/"References" section
        lines = cleaned.splitlines()
        kept_lines: list[str] = []
        _src_hdr = re.compile(
            r"^\s{0,128}(sources|source|citations|references)\s{0,128}:?\s{0,128}$",
            re.IGNORECASE,
        )
        for line in lines:
            probe = line if len(line) <= 4096 else line[:4096]
            if _src_hdr.match(probe):
                break
            kept_lines.append(line)
        cleaned = "\n".join(kept_lines).strip()

        # Normalize whitespace and punctuation after removals
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t\r\n\f\v]{1,256}([.,;:])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{1,256},", ",", cleaned)

        return cleaned.strip()

    def _format_response(self, response: str, confidence: float) -> str:
        """Format response based on confidence level.

        Args:
            response: Raw response text.
            confidence: Confidence score.

        Returns:
            Formatted response with appropriate disclaimers.
        """
        # Round to avoid floating-point precision issues (0.5999 vs 0.60)
        confidence_rounded = round(confidence, 2)

        if confidence_rounded >= settings.COMBINED_CONFIDENCE_HIGH:
            # High confidence - return as-is
            return response
        elif confidence_rounded >= settings.COMBINED_CONFIDENCE_LOW:
            # Medium confidence - add disclaimer
            return f"Based on available information (confidence: {confidence_rounded:.0%}):\n\n{response}"
        else:
            # Low confidence - refuse to answer
            return "Oops, it seems like I don't have information about that. Please reach out to your respective ASM / RTM / AT or head on to Acme FLEX (https://api.example.com/) for more information."

    def rewrite_in_simple_language(self, previous_response: str) -> dict:
        """Rewrite the given text in simple, easy-to-understand language.

        Used when the user asks to explain the previous answer in simpler terms
        (e.g. 'write in simple language'). Keeps all facts and structure; only simplifies wording.

        Args:
            previous_response: The assistant's previous reply to simplify.

        Returns:
            Dict with response (simplified text), citations (empty), confidence.
        """
        if not (previous_response or previous_response.strip()):
            return {"response": "", "citations": [], "confidence": 0.75}
        prompt = f"""Rewrite the following Acme Paints product answer in simple, easy-to-understand language. 
Rules:
- Keep ALL the same information, facts, numbers, product names, and structure (headings, table, bullets).
- Use shorter sentences and everyday words. Avoid jargon where possible.
- Do not add new information or remove any details.
- Do not change warranty years, coverage, or product names.
- Return markdown (headings, bullets, tables). No code block.

Previous answer to simplify:

{previous_response[:12000]}"""
        try:
            from backend.src.generation.llm_throughput import llm_global_slot

            _cap = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_MED", 3072))
            with llm_global_slot():
                response_text = self._generate_full_text_google_direct(
                    prompt, max_output_tokens=min(4096, max(1536, _cap))
                )
            if not response_text or not response_text.strip():
                with llm_global_slot():
                    response_text = self._extract_full_content(self.llm.invoke(prompt))
            if response_text and response_text.strip():
                return {
                    "response": response_text.strip(),
                    "citations": [],
                    "confidence": 0.75,
                }
        except Exception as e:
            logger.warning("rewrite_in_simple_language failed: %s", e)
        return {"response": previous_response[:2000], "citations": [], "confidence": 0.5}

    def reformat_previous_response(self, previous_content: str, user_request: str) -> dict:
        """Reformat the previous answer according to the user's request (language, length, or format).

        Used when the user asks for the same answer in another language (e.g. "give in hindi"),
        shorter (e.g. "summarize", "in two lines"), or in a different format (e.g. "in a table").
        The LLM interprets the request and applies the appropriate transformation.

        Args:
            previous_content: The assistant's previous reply.
            user_request: The user's current message (e.g. "give in hindi", "summarize", "in a table").

        Returns:
            Dict with response (reformatted text), citations (empty), confidence.
        """
        if not (previous_content or previous_content.strip()):
            return {"response": "", "citations": [], "confidence": 0.75}
        prompt = f"""The user previously received this answer from you. They are now asking: "{user_request.strip()}"

Your task: Produce the SAME information in the form they requested.
- If they asked for Hindi or Hinglish: translate the answer into Hindi/Hinglish (conversational mix of Hindi and English where appropriate). Keep product names and numbers as-is where standard.
- If they asked for short/summary/two lines/brief: condense the answer to the requested length while keeping the main facts and product names.
- If they asked for a table or tabular format: restructure the key points into a clear markdown table; keep all important facts.

TABLE FORMAT (when user asked for "table" / "table mein" / "tabular"):
- One row per product or per logical row. Each row MUST be a single line: | Col1 | Col2 | Col3 |
- Do NOT put the product name on one line and its feature on the next line. Both must be in the SAME row, e.g. | Interior | Calista Ever Stay | Peel protection aur smooth finish. |
- Header row first, then a separator row (| --- | --- | --- |), then one data row per item. No blank lines between rows. No line breaks inside a cell.
- Keep cell text short (one line per cell) so the table stays readable and logical.

Rules:
- Do NOT say you don't have information or that you cannot do it. Do the transformation.
- Keep all product names, warranty years, and factual details accurate.
- Output plain markdown (headings, bullets, or table as appropriate). No code block wrapper.

Previous answer:

{previous_content[:14000]}"""
        try:
            from backend.src.generation.llm_throughput import llm_global_slot

            _cap = int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS_MED", 3072))
            with llm_global_slot():
                response_text = self._generate_full_text_google_direct(
                    prompt, max_output_tokens=min(4096, max(1536, _cap))
                )
            if not response_text or not response_text.strip():
                with llm_global_slot():
                    response_text = self._extract_full_content(self.llm.invoke(prompt))
            if response_text and response_text.strip():
                try:
                    response_text = self._normalize_markdown_format(response_text.strip())
                except Exception:
                    response_text = response_text.strip()
                return {
                    "response": response_text,
                    "citations": [],
                    "confidence": 0.75,
                }
        except Exception as e:
            logger.warning("reformat_previous_response failed: %s", e)
        return {"response": previous_content[:2000], "citations": [], "confidence": 0.5}

    def generate_fallback_response(
        self, chunks: list[SearchResult]
    ) -> dict:
        """Generate fallback response when LLM is unavailable.

        Shows retrieved chunks directly without LLM processing.

        Args:
            chunks: Retrieved context chunks.

        Returns:
            Fallback response dictionary.
        """
        if not chunks:
            return {
                "response": "I'm having trouble connecting to the AI service and couldn't find relevant documents.",
                "confidence": 0.0,
                "citations": [],
                "is_fallback": True,
            }

        # Format chunks as response
        parts = ["AI response temporarily unavailable. Here are relevant documents:\n"]

        for i, chunk in enumerate(chunks, 1):
            citation = chunk.to_citation()
            preview = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            parts.append(f"\n**{i}. {citation}**\n{preview}")

        return {
            "response": "\n".join(parts),
            "confidence": 0.5,
            "citations": [chunk.to_citation() for chunk in chunks],
            "is_fallback": True,
        }


# Singleton instance for LLM service (avoids re-initializing on every call)
_llm_instance: Optional[LLMService] = None
_llm_lock = threading.Lock()


def get_llm_service() -> LLMService:
    """Get or create singleton LLMService instance.

    This avoids re-initializing the LLM client on every generation call.
    """
    global _llm_instance
    if _llm_instance is None:
        with _llm_lock:
            if _llm_instance is None:
                _llm_instance = LLMService()
    return _llm_instance
