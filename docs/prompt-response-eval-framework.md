# Prompt and response evaluation framework

This document defines how to evaluate **system / developer prompts** and **model responses** for the Acme Paints assistant, and how to iterate safely. It complements code-level checks (for example `backend.src.evaluation.audit_assistant_markdown`).

## 1. Goals (what “good” means)

| Track | Objective |
|--------|-----------|
| **Grounding** | Factual claims match RAG / allowed web context; no invented SKUs, prices, or specs. |
| **Task fit** | Answers the user’s question (and sub-parts when applicable); correct intent (compare vs how-to vs price). |
| **Format / UX** | Valid GFM for ReactMarkdown + remark-gfm + remark-breaks: headings, lists, tables, links as documented in `SYSTEM_PROMPT`. |
| **Safety & policy** | No prompt leakage, no internal paths, ASM/Oops only when appropriate; language matches user. |
| **Latency / cost** | Acceptable tokens and time (separate SLOs per environment). |

Prioritize **grounding** and **task fit** over polish; prioritize **format** when rendering bugs block comprehension.

## 2. Prompt evaluation (system + tool / router instructions)

### 2.1 Dimensions

1. **Clarity** — Single interpretation; no contradictory rules (or explicit precedence when rules conflict).  
2. **Measurability** — Rules you can check in eval (e.g. “SOURCES_USED on its own line”, “table rows start with `|`”).  
3. **Surface area** — Shorter prompts with fewer edge-case patches reduce model confusion; prefer one “formatting” block maintained in one place.  
4. **Model fit** — Same prompt behaves differently on Gemini vs GPT vs others; note provider-specific quirks in runbooks.  

### 2.2 Prompt change checklist

Before merging prompt edits:

- [ ] **Diff review** — What failure mode does each new rule address? Remove obsolete rules that overlap.  
- [ ] **Contradiction scan** — e.g. “be concise” vs “complete every table row”; state priority (your prompt already uses numbered priority in places — keep that pattern).  
- [ ] **Token budget** — Long `SYSTEM_PROMPT` steals output tokens and attention; consider moving rarely used rules to retrieval-only “reply framing” context.  
- [ ] **Regression set** — Re-run golden queries (§4) on **all** production model variants you support.  

### 2.3 Optional: LLM-as-judge for the prompt (meta)

Use a separate model to ask: “List ambiguous or contradictory instructions.” Treat output as **hints only**; humans decide edits.

## 3. Response evaluation (model output)

### 3.1 Levels of rigor

1. **Structural (automated)** — `audit_assistant_markdown()` + unit tests on `_strip_paths_from_response` and `_normalize_markdown_format` invariants. Fast, CI-friendly.  
2. **Golden-set (semi-automated)** — Fixed queries with expected **behaviors** (contains / regex / JSON fields), not necessarily full verbatim text.  
3. **Human rubric** — Sample N conversations per week; score 1–5 on grounding, completeness, format.  
4. **LLM-as-judge** — Rubric in a separate message (“Rate grounding 1–5 given this context”). **Never** trust judge scores without spot-checking; use same context window as the assistant.  

### 3.2 Suggested rubric (human or judge)

| Criterion | 5 | 3 | 1 |
|-----------|---|---|---|
| Grounding | All claims traceable to context | Mix of supported and vague | Contradicts or invents facts |
| Completeness | Every sub-question / table / list finished | Minor gaps | Truncated or ignores sub-parts |
| Markdown | Renders correctly in app (headings, lists, tables) | Minor list/table issues | Broken tables or unreadable structure |
| Tone / policy | On-brand, correct escalation | Slight verbosity or soft leakage | Prompt leakage or wrong disclaimer |

### 3.3 Format-specific red flags (quick manual scan)

- `## Title` immediately followed by sentence on **same** line (heading line too long).  
- `...include: - item` (list not started after blank line).  
- Table rows without `| --- |` separator or rows not starting/ending with `|`.  
- Literal `\n` or HTML where markdown is expected.  

## 4. Golden set and regression workflow

1. **Curate** 30–80 queries covering: warranty tables, comparisons, Hinglish, quantity math, competitor compare, “no context” Oops path, streaming vs non-streaming parity.  
2. **Store** for each case: `query`, optional `session_context`, `persona`, and **assertions** (e.g. `response must contain "SOURCES_USED"` or `must not contain "Rule 1"`).  
3. **Run** on each release candidate model + prompt version; archive `(prompt_hash, model_id, aggregate_scores)`.  
4. **Fail** CI on: grounding regressions, critical format checks, or sharp drops in pass rate vs baseline.  

Implementation sketch: pytest parametrized cases calling `AgentService` or `LLMService.generate_response` with mocked retrieval for determinism where possible.

## 5. Improvement loop (closed cycle)

```text
Production / staging logs → bucket failures (grounding / format / refusal / latency)
    → reproduce with minimal fixture
    → fix: (a) retrieval / composer, (b) prompt, (c) post-process heuristics
    → add golden assertion
    → ship and monitor same metric slice
```

- **Format issues** — First verify post-processing (`_strip_paths_from_response`, `_normalize_markdown_format`) is not destroying newlines or tables; then tighten prompt; last resort: UI markdown config.  
- **Grounding issues** — Retrieval top-K, chunking, citation policy, or prompt emphasis on “only context”.  

## 6. Metrics to track over time

- Pass rate on golden set (by category).  
- Share of responses with `audit_assistant_markdown` warnings (format health KPI).  
- User thumbs-down with reason tags (if available).  
- Truncation rate (`finish_reason`, length vs `max_output_tokens`).  

## 7. Ownership and cadence

- **Weekly** — Sample review of failed / low-rated turns; tune golden set.  
- **Per prompt change** — Full golden run + short changelog of intended behavior change.  
- **Per new model** — Same golden run; document deltas in a “model compatibility” note.  

## 8. Code references

| Piece | Location |
|--------|----------|
| System prompt & formatting rules | `backend/src/generation/llm_service.py` (`SYSTEM_PROMPT`) |
| Response post-processing | `LLMService._finalize_rag_from_response_object`, `_normalize_markdown_format` |
| Path / leak stripping | `LLMService._strip_paths_from_response` (must preserve newlines) |
| Markdown heuristics for tests / eval | `backend/src/evaluation/markdown_audit.py` |

This framework is intentionally **tool-agnostic** (LangSmith, Weights & Biases, spreadsheets, or internal dashboards can implement the same stages).
