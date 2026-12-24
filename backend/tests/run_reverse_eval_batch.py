#!/usr/bin/env python3
"""Batch-check reverse eval questions (route + compose vs expected product hints)."""
from __future__ import annotations

import re
import sys

from backend.app.answer.composer import compose
from backend.app.kb.json_store import get_json_store, is_reverse_product_lookup_query
from backend.app.memory import ConversationState
from backend.app.router import route

CASES = [
    ("Which product offers superior dust pick-up resistance?", ["Neo Star", "Both"]),
    ("Which economy enamel offers superior brightness and whiteness?", ["Super Bright", "Cover Max", "Style"]),
    ("Which economy product provides 2 years warranty?", ["Color Fresh", "Color Smart", "Style Color"]),
    ("Which product offers superior brightness, whiteness and 6 month warranty?", ["Super Bright", "Style Super"]),
    ("Which waterproofing product bridges cracks up to 2mm?", ["Wall n Roof 10", "Wall N Roof 10", "ALLDRY"]),
    ("Which premium enamel offers long lasting shine with higher coverage?", ["Sparkle", "Calista", "Cover Max"]),
    ("Which product has 40% higher scrub cycles?", ["Wallfix", "ALLDRY"]),
    ("Which product resists up to 5 bars of positive hydrostatic pressure?", ["Total 2K", "Total Stop", "ALLDRY"]),
    ("Which product is a 2-in-1 putty and primer?", ["Pro Putty", "Putty+Primer", "One Pro"]),
    ("Which Acme Paints product offers a 9-year warranty?", ["Pure Elegance", "One Pure Elegance"]),
    ("Name the waterproofing product providing decade-long warranty", ["Wall", "ALLDRY", "10 year", "decade"]),
    ("Which product offers the highest crack bridging capability?", ["Total 2K Flex", "Total 2k Flex"]),
    ("Which product provides the highest UV resistance in exterior range?", ["True Look", "One True Look"]),
    ("Which product offers the best adhesion on chalky surfaces?", ["True Flex", "One True"]),
    ("Which product provides the highest gloss retention in wood finishes?", ["Italian PU", "Italian PU Clear Gloss"]),
    ("Which waterproofing product has the fastest curing time?", ["Wallfix", "Wall Fix 4", "ALLDRY"]),
    ("Which product offers the best resistance to algae and fungus?", ["True Life", "One True Life"]),
    ("Which product has the highest resistance to chemical fumes?", ["Pure Legend", "One Pure Legend"]),
    ("Which product has the highest solid content in wood finishes?", ["Italian PU", "Italian PU Clear Gloss"]),
    (
        "Burnish Resistance property can be seen in which of these Interior Emulsion.",
        ["Ever Clear", "Calista Ever Clear"],
    ),
    ("Which Acme Paints paint is best suited for luxury interior walls?", ["Pure Elegance", "One Pure"]),
    ("Which product from the ALLDRY range is best for wall dampness protection?", ["Wallfix", "ALLDRY"]),
    ("Which Acme Paints product provides decorative finishes with a pearl effect?", ["Dream Glow", "One Dream"]),
    (
        "Which interior paint from Acme Paints is known for high washability and rich sheen?",
        ["Pure Legend", "One Pure Legend"],
    ),
    ("Which roller type is ideal for achieving deep texture impressions?", ["Long nap", "roller"]),
    ("Which texture is inspired by the natural look of stone?", ["Inspire", "Concrete", "stone"]),
    ("Which category primarily focuses on highly durable, high-sheen applications?", ["Enamel"]),
    (
        "Scuff Resistance aur Burnish Resistance wale dono gun kis ek akele product mein milte hain.",
        ["Pure Elegance", "One Pure"],
    ),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    store = get_json_store()
    ok = fail = 0
    for q, expected in CASES:
        rev = is_reverse_product_lookup_query(q)
        state = ConversationState()
        state, resolved = route(q, state)
        composed = compose(resolved, state)
        resp = composed.get("response") or ""
        top_rows = store.search_products_by_feature_query(q, max_results=3) if rev else []
        top_name = (top_rows[0].get("product_name") if top_rows else "") or ""
        m = re.search(r"\*\*([^*]+)\*\*", resp)
        ans = m.group(1).strip() if m else resp[:80].replace("\n", " ")
        hay = (ans + " " + top_name + " " + resp).lower()
        matched = any(e.lower() in hay for e in expected)
        status = "PASS" if matched else "FAIL"
        if matched:
            ok += 1
        else:
            fail += 1
        print(f"{status} rev={rev} | got={ans[:55]!r} | top={top_name[:40]!r}")
        if not matched:
            print(f"     expect any of: {expected}")
            print(f"     snippet: {resp[:140].replace(chr(10), ' ')}")
    print(f"--- {ok} pass, {fail} fail, of {len(CASES)}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
