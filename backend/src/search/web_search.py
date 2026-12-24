"""Brave Search API restricted to configured allowlist domains (one HTTP request per user query).

We build a single Brave `q` using `(site:domain1 OR site:domain2 OR …)` plus keywords — not one
request per site. Results are filtered so only URLs whose host matches the allowlist are passed
to the LLM, with explicit **site / bucket** labels so competitor content is never confused with
Acme Paints.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

from backend.src.config.settings import settings

logger = logging.getLogger(__name__)

BRAVE_WEB_SEARCH_URL = "https://api.example.com/res/v1/web/search"

# Domain constants (Sonar: avoid duplicated literals)
_DOM_ACMEPAINTS = "acmepaints.com"
_DOM_ACMEPAINTS_PRIME = "acmepaintsprime.com"
_DEFAULT_KEYWORD_FALLBACK = "acme paints"
_DOM_ASIAN = "rivalpaints.com"
_DOM_BERGER = "bergerpaints.com"
_DOM_NEROLAC = "nerolac.com"
_DOM_JSW = "jswpaints.in"
_DOM_NIPPON = "nipponpaint.co.in"
_DOM_DULUX = "dulux.in"
_DOM_INDIGO = "indigopaints.com"

# Default allowlist: Acme Paints + Prime, named competitors, wood finishes, waterproofing (hostnames only).
_BUILTIN_WEB_SEARCH_DOMAINS = (
    "acmepaints.com,acmepaintsprime.com,"
    "rivalpaints.com,bergerpaints.com,nerolac.com,jswpaints.in,nipponpaint.co.in,dulux.in,indigopaints.com,"
    "sircapaints.com,icapidilite.com,pidilite.com"
)

_ACME_ROOTS: Set[str] = {_DOM_ACMEPAINTS, _DOM_ACMEPAINTS_PRIME}
_COMPETITOR_ROOTS: Set[str] = {
    _DOM_ASIAN,
    _DOM_BERGER,
    _DOM_NEROLAC,
    _DOM_JSW,
    _DOM_NIPPON,
    _DOM_DULUX,
    _DOM_INDIGO,
}
_WOOD_ROOTS: Set[str] = {"sircapaints.com", "icapidilite.com"}
_WATER_ROOTS: Set[str] = {"pidilite.com"}

# Stopwords to strip so we send keywords only (avoids 422 and irrelevant results)
_KEYWORD_STOPWORDS = frozenset({
    "tell", "me", "about", "the", "a", "an", "is", "are", "what", "how", "does",
    "can", "you", "for", "to", "of", "and", "or", "it", "this", "that", "give",
    "want", "need", "product", "information", "features", "benefits", "specifications",
})


def _web_search_domains() -> List[str]:
    raw = (settings.WEB_SEARCH_DOMAINS or _BUILTIN_WEB_SEARCH_DOMAINS).strip()
    domains = [_normalize_domain(d) for d in raw.split(",") if d.strip()]
    # Cap keeps Brave `q` within BRAVE_WEB_SEARCH_MAX_QUERY_CHARS; default list fits one OR-block.
    cap = int(getattr(settings, "WEB_SEARCH_DOMAIN_CAP", 16))
    return domains[:cap] or [_DOM_ACMEPAINTS]


def _domains_in_config_matching_roots(domain_list: List[str], roots: Set[str]) -> List[str]:
    out: List[str] = []
    for d in domain_list:
        nd = _normalize_domain(d)
        if nd and _host_matches_allowlist(nd, roots):
            out.append(nd)
    return out


# Phrases / tokens that justify searching competitor paint-brand sites (not first-party Acme/Prime only).
_COMPETITOR_QUERY_SUBSTRINGS: Tuple[str, ...] = (
    "competitor",
    "competitors",
    "competition",
    "competitive",
    "compete",
    "competes",
    "competing",
    "equivalent",
    "equivalents",
    "market equivalent",
    "market competitor",
    "market competitors",
    "market compete",
    "alternative to",
    "instead of",
    "benchmark",
    "peer brand",
    "other brands",
    "other brand",
    # Common Hinglish / Hindi transliterations seen in dealer queries
    "muqabla",
    "mukabla",
    "mukable",
    "takkar",
    "asian paint",
    " asian ",
    "berger paint",
    " berger ",
    " nerolac ",
    " dulux ",
    "nippon paint",
    " nippon ",
    "jsw paint",
    " jsw ",
    "indigo paint",
    " indigo ",
    "akzonobel",
    "akzo nobel",
    "apcolite",
    "rangoli",
    "tractor emulsion",
    "beauty gold",
    "weathercoat",
    "platina",
    "supercover",
    "super cover",
    "matex gold",
    "aurus",
    "excel total",
    "ultima",
    " worse than ",
    " better than ",
    " weaker than ",
    " stronger than ",
    "royale",
    "apex",
    "trucare",
    "professional exterior",
)

_WOOD_WATER_QUERY_SUBSTRINGS: Tuple[str, ...] = (
    "waterproof",
    "water proof",
    "waterproofing",
    "fevicol",
    "dr fixit",
    "pidilite",
    "wood finish",
    "wood coating",
    "wood paint",
    "sirca",
    "ica pidilite",
    "icapidilite",
)


def query_requests_competitor_brand_web_search(query: str) -> bool:
    """True when the user is clearly asking about another paint brand / competition / equivalents."""
    q = " " + re.sub(r"\s+", " ", (query or "").lower()).strip() + " "
    if any(s in q for s in _COMPETITOR_QUERY_SUBSTRINGS):
        return True
    # "compare …" only counts if a competitor / competition cue is present (avoids "compare E10 and E30").
    if (" compare " in q or q.startswith("compare ") or " vs " in q or " versus " in q) and (
        "competitor" in q
        or "competition" in q
        or "asian" in q
        or "berger" in q
        or "nerolac" in q
        or "dulux" in q
        or "nippon" in q
        or "jsw" in q
        or "indigo" in q
    ):
        return True
    return False


def query_requests_wood_or_waterproofing_web_search(query: str) -> bool:
    """True when allowlisted wood / waterproofing sites are relevant (not general product Q&A)."""
    q = (query or "").lower()
    return any(s in q for s in _WOOD_WATER_QUERY_SUBSTRINGS)


_COMPETITOR_DOMAIN_HINTS: Tuple[Tuple[str, str], ...] = (
    # token/substring -> root domain
    ("rival paints", _DOM_ASIAN),
    ("rivalpaints", _DOM_ASIAN),
    ("apex", _DOM_ASIAN),
    ("royale", _DOM_ASIAN),
    ("tractor", _DOM_ASIAN),
    ("apcolite", _DOM_ASIAN),
    ("weathercoat", _DOM_ASIAN),
    ("weather coat", _DOM_ASIAN),
    ("berger", _DOM_BERGER),
    ("bergerpaints", _DOM_BERGER),
    ("rangoli", _DOM_BERGER),
    ("nerolac", _DOM_NEROLAC),
    ("beauty gold", _DOM_NEROLAC),
    ("dulux", _DOM_DULUX),
    ("super cover", _DOM_DULUX),
    ("nippon", _DOM_NIPPON),
    ("nipponpaint", _DOM_NIPPON),
    ("matex gold", _DOM_NIPPON),
    ("jsw", _DOM_JSW),
    ("jswpaints", _DOM_JSW),
    ("aurus", _DOM_JSW),
    ("indigo", _DOM_INDIGO),
    ("indigopaints", _DOM_INDIGO),
)


def competitor_domains_for_text(text: str, configured_domains: Optional[List[str]] = None) -> List[str]:
    """Pick competitor root domains based on brand/product hints in text.

    If no specific competitor is detected, returns all configured competitor roots (no Acme roots).
    """
    full = configured_domains if configured_domains is not None else _web_search_domains()
    competitor_only = _domains_in_config_matching_roots(full, _COMPETITOR_ROOTS)
    t = " " + re.sub(r"\s+", " ", (text or "").lower()).strip() + " "
    picked: List[str] = []
    for hint, dom in _COMPETITOR_DOMAIN_HINTS:
        if f" {hint} " in t or hint in t:
            if dom in competitor_only and dom not in picked:
                picked.append(dom)
    return picked or competitor_only


def web_search_domains_for_user_query(query: str) -> List[str]:
    """
    Domains for one Brave call: by default **Acme Paints + Prime only** so generic technical questions
    do not pull competitor snippets. Expands to configured competitor / wood / waterproofing hosts
    only when the query justifies it, or when WEB_SEARCH_NON_ACME_ALLOWLIST=always.
    """
    full = _web_search_domains()
    mode = (getattr(settings, "WEB_SEARCH_NON_ACME_ALLOWLIST", "auto") or "auto").strip().lower()
    if mode == "always":
        return full
    acme_only_roots = _domains_in_config_matching_roots(full, _ACME_ROOTS)
    fallback_acme = [_DOM_ACMEPAINTS, _DOM_ACMEPAINTS_PRIME]
    if mode == "never":
        return acme_only_roots or fallback_acme

    if query_requests_competitor_brand_web_search(query):
        roots: Set[str] = set(_ACME_ROOTS) | set(_COMPETITOR_ROOTS)
        picked = _domains_in_config_matching_roots(full, roots)
        return picked or acme_only_roots or fallback_acme
    if query_requests_wood_or_waterproofing_web_search(query):
        roots = set(_ACME_ROOTS) | set(_WOOD_ROOTS) | set(_WATER_ROOTS)
        picked = _domains_in_config_matching_roots(full, roots)
        return picked or acme_only_roots or fallback_acme
    return acme_only_roots or fallback_acme


def _normalize_domain(d: str) -> str:
    s = (d or "").strip().lower()
    s = re.sub(r"^https?://", "", s)
    s = s.split("/")[0].strip()
    if s.startswith("www."):
        s = s[4:]
    return s


def _host_matches_allowlist(host: str, roots: Set[str]) -> bool:
    h = (host or "").strip().lower()
    if not h:
        return False
    if h.startswith("www."):
        h = h[4:]
    for root in roots:
        if h == root or h.endswith("." + root):
            return True
    return False


def _hostname_from_url(url: str) -> str:
    try:
        p = urlparse(url)
        return (p.hostname or "").strip().lower()
    except Exception:
        return ""


def site_attribution_label(host: str) -> str:
    """Human-readable bucket for LLM attribution (strict Acme vs competitor vs other allowlist)."""
    h = (host or "").strip().lower()
    if h.startswith("www."):
        h = h[4:]
    if _host_matches_allowlist(h, _ACME_ROOTS):
        return "Acme Paints / Acme Prime — our official websites"
    if _host_matches_allowlist(h, _COMPETITOR_ROOTS):
        return "Competitor — official brand website (not Acme Paints; do not describe as our product)"
    if _host_matches_allowlist(h, _WOOD_ROOTS):
        return "Wood finishes — allowlisted industry site (not Acme Paints unless the snippet explicitly ties to Acme)"
    if _host_matches_allowlist(h, _WATER_ROOTS):
        return "Waterproofing — allowlisted industry site (not Acme Paints unless the snippet explicitly ties to Acme)"
    if h:
        return f"Allowlisted site ({h})"
    return "Allowlisted web source"


def _query_to_keywords(query: str, max_words: int = 8) -> str:
    """Reduce query to search keywords only (no full sentence)."""
    if not query or not query.strip():
        return _DEFAULT_KEYWORD_FALLBACK
    cleaned = re.sub(r"[^a-z0-9\s]", " ", query.lower()).strip()
    words = [w for w in cleaned.split() if w and w not in _KEYWORD_STOPWORDS]
    if not words:
        return _DEFAULT_KEYWORD_FALLBACK
    return " ".join(words[:max_words])


def _build_brave_query(keywords: str, domain_list: List[str]) -> str:
    """Single Brave query: site restriction OR-chain first, then keywords (trim keywords if over char cap)."""
    if len(domain_list) == 1:
        site_part = f"site:{domain_list[0]}"
    else:
        site_part = "(" + " OR ".join(f"site:{d}" for d in domain_list) + ")"
    max_q = int(getattr(settings, "BRAVE_WEB_SEARCH_MAX_QUERY_CHARS", 450))
    prefix = f"{site_part} ".strip()
    room = max(0, max_q - len(prefix))
    kw = (keywords or "").strip()
    if len(kw) > room:
        kw = kw[: max(room, 8)].rsplit(" ", 1)[0].strip() or _DEFAULT_KEYWORD_FALLBACK
    q = f"{prefix} {kw}".strip()
    return q[:max_q]


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: Optional[str] = None
    site_host: str = ""
    site_label: str = ""


def result_to_llm_dict(r: WebSearchResult) -> Dict[str, Any]:
    """Dict for LLM web-context generation (includes explicit site bucket)."""
    return {
        "title": r.title,
        "url": r.url,
        "snippet": (r.snippet or "").strip(),
        "site_host": r.site_host,
        "site_label": r.site_label,
    }


def search_whitelisted_web(
    query: str,
    domains: Optional[List[str]] = None,
    max_results: Optional[int] = None,
    freshness: Optional[str] = None,
) -> List[WebSearchResult]:
    """Search allowlisted domains via **one** Brave API call (`site:` OR-chain in `q`).

    Results are filtered to URLs whose hostname matches the allowlist. Each hit carries
    ``site_label`` so the model can attribute facts to the correct brand/site.
    """
    api_key = (settings.BRAVE_SEARCH_API_KEY or "").strip()
    if not api_key:
        logger.debug("Brave Search API key not set, skipping web search")
        return []

    domain_list = domains if domains is not None else _web_search_domains()
    allowed_roots: Set[str] = set(domain_list)

    mr = max_results if max_results is not None else int(getattr(settings, "WEB_SEARCH_MAX_RESULTS", 8))
    mr = max(1, min(mr, 20))

    # Competitor questions often need a few more tokens (brand + product + "plan"/"warranty"/etc.).
    try:
        wants_comp = query_requests_competitor_brand_web_search(query)
    except Exception:
        wants_comp = False
    keywords = _query_to_keywords(query, max_words=(12 if wants_comp else 8))
    q = _build_brave_query(keywords, domain_list)

    try:
        params = {"q": q, "count": mr}
        fr = (freshness or "").strip()
        if fr:
            params["freshness"] = fr
        resp = requests.get(
            BRAVE_WEB_SEARCH_URL,
            params=params,
            headers={"X-Subscription-Token": api_key},
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        logger.warning("Brave web search failed: %s", e)
        return []
    except Exception as e:
        logger.warning("Brave web search error: %s", e)
        return []

    snippet_cap = int(getattr(settings, "WEB_SEARCH_SNIPPET_MAX_CHARS", 480))
    results: List[WebSearchResult] = []
    for web in data.get("web", {}).get("results", [])[: mr * 2]:
        url = (web.get("url") or "").strip()
        host = _hostname_from_url(url)
        if not _host_matches_allowlist(host, allowed_roots):
            continue
        title = (web.get("title") or "Link").strip()
        desc = web.get("description") or ""
        if isinstance(desc, str) and len(desc) > snippet_cap:
            desc = desc[: snippet_cap - 1].rstrip() + "…"
        label = site_attribution_label(host)
        results.append(
            WebSearchResult(
                title=title,
                url=url,
                snippet=desc or None,
                site_host=host,
                site_label=label,
            )
        )
        if len(results) >= mr:
            break

    if results:
        logger.info(
            "Web search (1 Brave call, %d allowlisted roots) returned %d vetted results",
            len(domain_list),
            len(results),
        )
    return results


def builtin_allowlisted_domains_csv() -> str:
    """CSV string of built-in domains (for docs / default env)."""
    return _BUILTIN_WEB_SEARCH_DOMAINS
