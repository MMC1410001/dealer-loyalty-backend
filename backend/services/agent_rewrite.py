import logging
import time
from typing import Any, Dict, Optional


_REWRITE_SIMPLE_LANGUAGE_PHRASES = (
    "simple language",
    "simple words",
    "easy language",
    "easier language",
    "simple terms",
    "easy terms",
    "simplify",
    "simpler",
    "in simple",
    "write in simple",
    "explain in simple",
    "explain in easy",
    "easy to understand",
    "simple explanation",
    "dumb it down",
    "layman",
    "plain language",
    "in layman",
)

_REFORMAT_PREVIOUS_CUES = (
    "hindi",
    "hinglish",
    "translate",
    "summarize",
    "summary",
    " in table",
    "tabular",
    "two lines",
    "briefly",
    "give in hindi",
    "hindi mein",
    "hindi me",
    "short version",
    "in 2 lines",
    "in one line",
    "table me",
    "table mein",
    "summarise",
    "short me",
    "brief ",
)


def _source_labels(prev_sources: list[dict]) -> list[str]:
    labels: list[str] = []
    for source in prev_sources:
        name = source.get("doc_type") or "document"
        if name.endswith(".pdf") or name.endswith(".json"):
            name = name.rsplit(".", 1)[0]
        labels.append(name)
    return labels


def _persist_rewritten_response(
    *,
    session_store: Any,
    session_id: str,
    user_id: str,
    persona: str,
    query: str,
    response_text: str,
    prev_sources: list[dict],
    query_type: str,
) -> Optional[str]:
    if not session_id:
        return None
    qa_pair = session_store.add_qa_pair(
        session_id=session_id,
        user_id=user_id,
        persona=persona,
        question_content=query,
        response_content=response_text,
        sources=prev_sources,
        analytics={"query_type": query_type, "final_confidence": 0.75},
    )
    return qa_pair.id


def try_handle_previous_answer_transform(
    *,
    query: str,
    user_id: str,
    persona: str,
    session_id: Optional[str],
    session_store: Any,
    logger: Optional[logging.Logger] = None,
) -> Optional[Dict[str, Any]]:
    """
    Handle short follow-up requests that only rewrite/reformat the previous answer.
    Returns final API response dict when handled, otherwise None.
    """
    if not session_id:
        return None

    log = logger or logging.getLogger(__name__)
    q_lower = (query or "").lower().strip()
    is_rewrite_simple = (
        any(phrase in q_lower for phrase in _REWRITE_SIMPLE_LANGUAGE_PHRASES)
        and len(q_lower.split()) <= 12
    )
    is_reformat_request = (
        len(q_lower.split()) <= 15
        and any(cue in q_lower for cue in _REFORMAT_PREVIOUS_CUES)
    )
    if not is_rewrite_simple and not is_reformat_request:
        return None

    last = session_store.get_last_assistant_response(session_id)
    if not last:
        return None
    prev_content, prev_sources = last
    min_len = 50 if is_rewrite_simple else 30
    if not prev_content or len(prev_content) <= min_len:
        return None

    try:
        from backend.src.generation.llm_service import LLMService, get_llm_service
    except Exception as e:
        log.warning("Rewrite path unavailable (LLM import failed): %s", e)
        return None

    llm = get_llm_service()
    query_type = "rewrite_simple" if is_rewrite_simple else "reformat_previous"
    t_llm = time.perf_counter()
    try:
        if is_rewrite_simple:
            result = llm.rewrite_in_simple_language(prev_content)
        else:
            result = llm.reformat_previous_response(prev_content, query.strip())
    except Exception as e:
        log.warning("%s path failed, falling back to normal flow: %s", query_type, e)
        return None
    llm_ms = int((time.perf_counter() - t_llm) * 1000)

    if not result or not (result.get("response") or "").strip():
        return None

    try:
        response_text = LLMService._normalize_markdown_format(result["response"].strip())
    except Exception:
        response_text = result["response"].strip()

    message_id = _persist_rewritten_response(
        session_store=session_store,
        session_id=session_id,
        user_id=user_id,
        persona=persona,
        query=query,
        response_text=response_text,
        prev_sources=prev_sources,
        query_type=query_type,
    )
    return {
        "response": response_text,
        "confidence": float(result.get("confidence", 0.75)),
        "citations": _source_labels(prev_sources),
        "message_id": message_id,
        "metadata": {"query_type": query_type, "intents": ["GENERAL"]},
        "_timing": {"llm_ms": llm_ms},
    }
