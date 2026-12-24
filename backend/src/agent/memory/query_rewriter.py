"""LLM-based query rewriting for follow-up questions.

Enterprise-grade approach to handle conversational context:
- Uses lightweight LLM call (Gemini Flash) to rewrite follow-up queries
- Converts context-dependent queries into standalone queries
- Cost-efficient: ~$0.00005 per rewrite call

Based on industry best practices from:
- LangChain Query Transformations (WebLangChain approach)
- SELF-multi-RAG (conversation summarization for retrieval)
- InfoCQR (Informative Conversational Query Rewriting)

Examples:
    Input: "can u also tell me the MRP?"
    Context: Previously discussed Style Power Bright
    Output: "What is the MRP of Style Power Bright?"

    Input: "what about its warranty?"
    Context: Previously discussed Calista Ever Clear
    Output: "What is the warranty of Calista Ever Clear?"
"""

import json
import logging
import time
from typing import Optional, Dict, List
from dataclasses import dataclass

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.src.config.settings import settings
from backend.src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)

# Gemini Flash pricing (Jan 2025) - very cheap for short queries
REWRITE_PRICING = {
    "input": 0.000000075,   # $0.075 per 1M tokens
    "output": 0.0000003,    # $0.30 per 1M tokens
}


@dataclass
class RewriteResult:
    """Result of query rewriting."""
    original_query: str
    rewritten_query: str
    was_rewritten: bool
    detected_product: Optional[str]
    rewrite_reason: str
    cost_usd: float
    latency_ms: int


# System prompt for query rewriting - VOICE-TO-TEXT READY
REWRITE_SYSTEM_PROMPT = """You are a query rewriter for a Acme Paints paint products chatbot.

Your task: Convert follow-up questions into standalone, self-contained queries that include all necessary context from the conversation.

## CRITICAL: Voice Input Handling
Queries may come from voice-to-text transcription, so expect:
- Natural speech patterns and filler words ("um", "so", "like", "you know")
- Unconventional phrasing and grammar
- Incomplete sentences
- Casual/colloquial language
- Questions that seem unrelated but ARE follow-ups

## Rules
1. If the query already contains a Acme Paints product name (Calista, Style, One, Alwood, etc.), return it UNCHANGED
2. If the query is ANY kind of follow-up without a product name, ADD the current product from context
3. Follow-ups include: "what about", "and", "also", "but", "okay so", "then", questions about price/warranty/pitch/etc.
4. For voice input, assume it's a follow-up unless it clearly starts a NEW topic with a NEW product
5. Keep the rewritten query natural and concise
6. Preserve the user's intent exactly

## Output Format (JSON)
{
  "rewritten_query": "the rewritten query or original if no rewrite needed",
  "was_rewritten": true/false,
  "detected_product": "product name if found in query or context, else null",
  "reason": "brief explanation"
}

## Examples

Context: Current product is "Style Power Bright"
Query: "can you also tell me the MRP?"
Output: {"rewritten_query": "What is the MRP of Style Power Bright?", "was_rewritten": true, "detected_product": "Style Power Bright", "reason": "Added product context for pricing query"}

Context: Current product is "Calista Ever Clear"
Query: "what about its warranty?"
Output: {"rewritten_query": "What is the warranty of Calista Ever Clear?", "was_rewritten": true, "detected_product": "Calista Ever Clear", "reason": "Resolved 'its' to current product"}

Context: Current product is "One True Vision"
Query: "What is the warranty of Calista Neo Star?"
Output: {"rewritten_query": "What is the warranty of Calista Neo Star?", "was_rewritten": false, "detected_product": "Calista Neo Star", "reason": "Query already contains product name"}

Context: No current product
Query: "What is the warranty period?"
Output: {"rewritten_query": "What is the warranty period?", "was_rewritten": false, "detected_product": null, "reason": "No product context available"}

## VOICE INPUT EXAMPLES (Natural Speech)

Context: Current product is "Calista Ever Clear", Last topic: pitch
Query: "okay so what if like i want to pitch this to a contractor instead"
Output: {"rewritten_query": "How do I pitch Calista Ever Clear to a contractor?", "was_rewritten": true, "detected_product": "Calista Ever Clear", "reason": "Voice follow-up about pitching - maintained product context"}

Context: Current product is "Style Color Smart", Last topic: features
Query: "and um what should i tell the dealer about this"
Output: {"rewritten_query": "What should I tell the dealer about Style Color Smart?", "was_rewritten": true, "detected_product": "Style Color Smart", "reason": "Voice follow-up with filler words - added product context"}

Context: Current product is "One True Vision"
Query: "you know like how do i convince them"
Output: {"rewritten_query": "How do I convince customers about One True Vision?", "was_rewritten": true, "detected_product": "One True Vision", "reason": "Casual voice query - added product context"}

Context: Current product is "Calista Neo Star", Last topic: pricing
Query: "okay then what about the discount"
Output: {"rewritten_query": "What is the discount for Calista Neo Star?", "was_rewritten": true, "detected_product": "Calista Neo Star", "reason": "Follow-up pricing query - added product context"}

Context: Current product is "Style Premium Emulsion"
Query: "so basically the main points i should remember"
Output: {"rewritten_query": "What are the main points to remember about Style Premium Emulsion?", "was_rewritten": true, "detected_product": "Style Premium Emulsion", "reason": "Casual voice query about features - added product context"}

Context: Current product is "Calista Ever Clear", Last topic: comparison
Query: "but wait which one is better for exteriors"
Output: {"rewritten_query": "Is Calista Ever Clear good for exteriors?", "was_rewritten": true, "detected_product": "Calista Ever Clear", "reason": "Interrupted follow-up - maintained product context"}
"""


class QueryRewriter:
    """LLM-based query rewriter for follow-up questions.

    Uses Gemini Flash for cost-efficient, fast query rewriting.
    Only called when query doesn't contain a product name but memory has context.
    """

    def __init__(self, model: Optional[str] = None):
        """Initialize query rewriter with Gemini Flash.

        Args:
            model: Gemini model to use (default: settings.SMALLTALK_LLM_MODEL)
        """
        self.model_name = model or settings.SMALLTALK_LLM_MODEL
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,  # Deterministic for consistent rewrites
            max_output_tokens=150,  # Short output needed
        )
        logger.info("Initialized QueryRewriter with model: %s", self.model_name)

    def should_rewrite(
        self,
        query: str,
        detected_product: Optional[str],
        memory: Optional[ConversationMemory],
        pattern_resolution_method: Optional[str] = None,
    ) -> bool:
        """Determine if query needs LLM rewriting.

        Pattern-based coreference runs first in classify_node; LLM is only used
        when that pass could not attach a product (~$0.00005/call on Gemini Flash).

        Args:
            query: User's query (may be from voice transcription)
            detected_product: Product detected by classifier or pattern resolver
            memory: Conversation memory with product context
            pattern_resolution_method: Resolution method from CoreferenceResolver

        Returns:
            True if LLM rewriting should be attempted
        """
        if detected_product:
            return False
        if not memory or not memory.current_product:
            return False
        if pattern_resolution_method and pattern_resolution_method not in (
            "no_memory",
            "no_match",
        ):
            return False
        return True

    def rewrite(
        self,
        query: str,
        memory: Optional[ConversationMemory],
        conversation_history: Optional[List[Dict]] = None,
    ) -> RewriteResult:
        """Rewrite a follow-up query to be standalone.

        Uses LLM to intelligently inject context from memory.

        Args:
            query: User's original query
            memory: Conversation memory with product context
            conversation_history: Recent conversation turns (optional, for richer context)

        Returns:
            RewriteResult with rewritten query and metadata
        """
        start_time = time.time()

        # Build context string from memory
        context_parts = []
        if memory:
            if memory.current_product:
                context_parts.append(f"Current product: {memory.current_product}")
            if memory.current_product_family:
                context_parts.append(f"Product family: {memory.current_product_family}")
            if memory.product_history and len(memory.product_history) > 1:
                recent = memory.product_history[-3:]
                context_parts.append(f"Recently discussed: {', '.join(recent)}")
            if memory.last_intent:
                context_parts.append(f"Last topic: {memory.last_intent}")

        context_str = "\n".join(context_parts) if context_parts else "No prior context"

        # Add recent conversation if available
        history_str = ""
        if conversation_history and len(conversation_history) > 0:
            recent_turns = conversation_history[-4:]  # Last 2 Q&A pairs
            history_parts = []
            for turn in recent_turns:
                role = "User" if turn.get("role") == "user" else "Assistant"
                content = turn.get("content", "")[:200]  # Truncate
                history_parts.append(f"{role}: {content}")
            history_str = f"\n\nRecent conversation:\n" + "\n".join(history_parts)

        # Build prompt
        user_prompt = f"""## Context
{context_str}{history_str}

## Current Query
{query}

Analyze the query and rewrite if needed. Return JSON only."""

        try:
            # Call LLM
            messages = [
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            response = self.llm.invoke(messages)
            response_text = response.content.strip()

            # Calculate cost
            usage = getattr(response, 'usage_metadata', None)
            if usage:
                prompt_tokens = usage.get('input_tokens', 0)
                completion_tokens = usage.get('output_tokens', 0)
            else:
                # Estimate if not available
                prompt_tokens = len(user_prompt) // 4
                completion_tokens = len(response_text) // 4

            cost_usd = (
                prompt_tokens * REWRITE_PRICING["input"] +
                completion_tokens * REWRITE_PRICING["output"]
            )

            latency_ms = int((time.time() - start_time) * 1000)

            # Parse JSON response
            # Handle potential markdown code blocks
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            result_data = json.loads(response_text)

            rewritten = result_data.get("rewritten_query", query)
            was_rewritten = result_data.get("was_rewritten", False)
            detected = result_data.get("detected_product")
            reason = result_data.get("reason", "")

            logger.info(
                "Query rewrite: '%s' -> '%s' (rewritten=%s, product=%s, cost=$%.6f, latency=%dms)",
                query[:40],
                rewritten[:40],
                was_rewritten,
                detected,
                cost_usd,
                latency_ms,
            )

            return RewriteResult(
                original_query=query,
                rewritten_query=rewritten,
                was_rewritten=was_rewritten,
                detected_product=detected,
                rewrite_reason=reason,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )

        except Exception as e:
            logger.error("Query rewrite failed: %s", e)
            latency_ms = int((time.time() - start_time) * 1000)

            # Return original query on failure
            return RewriteResult(
                original_query=query,
                rewritten_query=query,
                was_rewritten=False,
                detected_product=None,
                rewrite_reason=f"Error: {e}",
                cost_usd=0.0,
                latency_ms=latency_ms,
            )


# Singleton instance
_rewriter_instance: Optional[QueryRewriter] = None


def get_query_rewriter() -> QueryRewriter:
    """Get or create singleton QueryRewriter instance."""
    global _rewriter_instance
    if _rewriter_instance is None:
        _rewriter_instance = QueryRewriter()
    return _rewriter_instance
