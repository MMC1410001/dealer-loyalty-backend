"""Web search support (Brave) for when RAG has no information."""

from backend.src.search.web_search import (
    result_to_llm_dict,
    search_whitelisted_web,
    web_search_domains_for_user_query,
)

__all__ = ["search_whitelisted_web", "result_to_llm_dict", "web_search_domains_for_user_query"]
