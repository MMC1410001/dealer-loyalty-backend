"""Memory module for contextual conversation tracking.

Provides:
- Entity memory for product context tracking
- Coreference resolution for follow-up questions (regex-based, fast)
- Query rewriting for follow-up questions (LLM-based, accurate)
- Conversation summarization for long-term memory
"""

from backend.src.agent.memory.coreference import CoreferenceResolver, ResolvedQuery
from backend.src.agent.memory.summarizer import ConversationSummarizer, get_summarizer
from backend.src.agent.memory.query_rewriter import QueryRewriter, RewriteResult, get_query_rewriter

__all__ = [
    "CoreferenceResolver",
    "ResolvedQuery",
    "ConversationSummarizer",
    "get_summarizer",
    "QueryRewriter",
    "RewriteResult",
    "get_query_rewriter",
]
