"""Conversation summarization service for long-term memory.

Uses Gemini Flash for cost-efficient summarization with industry-level
prompt engineering techniques based on research from:
- Chain of Density (MIT/Salesforce)
- ConversationSummaryBufferMemory (LangChain)
- Entity-centric memory (Mem0)

Triggers summarization after 5 turns to compress history while preserving
critical product context. Cost: ~$0.00016 per summarization.
"""

import logging
import time
from typing import Optional, List, Dict, Any

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.src.config.settings import settings
from backend.src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)

# Gemini Flash pricing (Jan 2025)
SUMMARIZATION_PRICING = {
    "input": 0.0000001,   # $0.10 per 1M tokens
    "output": 0.0000004,  # $0.40 per 1M tokens
}

# Summarization system prompt - Entity-centric with structured output
# Based on Chain of Density + Mem0 best practices
SUMMARIZATION_SYSTEM_PROMPT = """You are a specialized memory summarizer for a Acme Paints paint products chatbot.

Your task is to compress conversation history into a concise, entity-rich summary that preserves
critical context for future questions. Focus on FACTS and ENTITIES, not conversation flow.

## Output Format (STRICT - follow exactly)
Return a structured summary with these sections:

### Products Discussed
- List each product with topics discussed (e.g., "Calista Ever Clear - warranty 5 years, pricing ₹400/L")
- Mark most recent with [CURRENT]
- Include product family if known (e.g., "Calista family - premium emulsions")

### Key Facts Extracted
- Specific data points: prices, warranty periods, coverage rates, features
- User preferences: quality vs budget, interior vs exterior, specific needs
- Comparisons made and conclusions

### User Context
- User type: homeowner, contractor, dealer
- Project type if mentioned: residential, commercial
- Budget or quality tier preference

### Open Items
- Unanswered questions
- Topics user showed interest in but didn't fully explore

## Constraints
- Maximum 120 words
- Use bullet points only
- Extract FACTS not conversation narrative
- Preserve exact product names (e.g., "Acme Paints Style Power Bright" not just "Style")
- Preserve exact numbers (warranty years, prices, coverage)
- If products were compared, note which one user preferred
"""

SUMMARIZATION_USER_PROMPT = """## Previous Summary
{previous_summary}

## Recent Conversation to Summarize
{conversation_turns}

## Current Entity Memory
- Current Product: {current_product}
- Product History: {product_history}
- Last Topic: {last_intent}

Generate a compressed memory summary following the exact format above. Be concise but preserve all key facts."""


class ConversationSummarizer:
    """Summarizes conversation history to reduce token usage.

    Uses Gemini Flash for cost-efficient summarization with entity-centric
    prompt engineering. Designed for product-focused chatbot use cases.

    Cost Analysis:
    - ~800 input tokens per summarization
    - ~200 output tokens per summarization
    - Total: ~$0.00016 per summarization
    - Monthly (3000 users, 2 summaries each): ~$0.96
    """

    # Trigger summarization after this many turns (Q&A pairs)
    SUMMARIZATION_THRESHOLD = 5

    def __init__(self, model: str = "gemini-2.5-flash"):
        """Initialize summarizer with Gemini Flash.

        Args:
            model: Gemini model to use for summarization.
        """
        self.model_name = model
        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.1,  # Low temperature for factual extraction
            max_output_tokens=300,  # Keep summaries concise
        )
        logger.info("Initialized ConversationSummarizer with model: %s", model)

    def should_summarize(
        self,
        memory: ConversationMemory,
        turn_count: int,
    ) -> bool:
        """Check if summarization should be triggered.

        Summarization is triggered when:
        - Turn count exceeds threshold (5)
        - AND no recent summary exists OR last summary is old

        Args:
            memory: Current conversation memory
            turn_count: Number of Q&A turns in conversation

        Returns:
            True if summarization should be performed
        """
        # Check if we've crossed the threshold
        if turn_count < self.SUMMARIZATION_THRESHOLD:
            return False

        # Check if we already have a recent summary
        if memory.conversation_summary:
            # Re-summarize every 5 turns after initial summary
            turns_since_summary = turn_count - memory.last_summary_turn
            return turns_since_summary >= self.SUMMARIZATION_THRESHOLD

        # No summary yet and past threshold
        return True

    def summarize(
        self,
        memory: ConversationMemory,
        conversation_history: List[Dict[str, Any]],
        turn_count: int,
    ) -> Dict[str, Any]:
        """Generate a summary of the conversation history.

        Uses entity-centric summarization to preserve product context
        while compressing the conversation into a concise format.

        Args:
            memory: Current conversation memory with entity context
            conversation_history: List of message dicts with role/content
            turn_count: Current turn count

        Returns:
            Dictionary with:
            - summary: Generated summary text
            - tokens: Token usage dict
            - cost_usd: Cost of summarization
            - latency_ms: Generation time
        """
        start_time = time.time()

        # Format conversation turns for summarization
        conversation_text = self._format_conversation(conversation_history)

        # Get previous summary if exists
        previous_summary = memory.conversation_summary or "None (first summarization)"

        # Build prompt
        prompt = SUMMARIZATION_USER_PROMPT.format(
            previous_summary=previous_summary,
            conversation_turns=conversation_text,
            current_product=memory.current_product or "None",
            product_history=", ".join(memory.product_history) if memory.product_history else "None",
            last_intent=memory.last_intent or "general",
        )

        full_prompt = f"{SUMMARIZATION_SYSTEM_PROMPT}\n\n{prompt}"

        try:
            # Generate summary
            response = self.llm.invoke(full_prompt)
            summary_text = response.content

            latency_ms = int((time.time() - start_time) * 1000)

            # Extract token usage
            usage_metadata = getattr(response, 'usage_metadata', None)
            if usage_metadata:
                prompt_tokens = usage_metadata.get('input_tokens', 0)
                completion_tokens = usage_metadata.get('output_tokens', 0)
                total_tokens = usage_metadata.get('total_tokens', prompt_tokens + completion_tokens)
            else:
                # Estimate if not available
                prompt_tokens = len(full_prompt.split()) * 1.3  # Rough estimate
                completion_tokens = len(summary_text.split()) * 1.3
                total_tokens = prompt_tokens + completion_tokens

            # Calculate cost
            cost_usd = (
                prompt_tokens * SUMMARIZATION_PRICING["input"] +
                completion_tokens * SUMMARIZATION_PRICING["output"]
            )

            logger.info(
                "Summarization completed: tokens=%d, cost=$%.6f, latency=%dms",
                total_tokens,
                cost_usd,
                latency_ms,
            )

            return {
                "summary": summary_text,
                "tokens": {
                    "prompt": int(prompt_tokens),
                    "completion": int(completion_tokens),
                    "total": int(total_tokens),
                },
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
                "turn_count": turn_count,
            }

        except Exception as e:
            logger.error("Summarization failed: %s", e)
            # Return lightweight fallback summary from entity memory
            return {
                "summary": memory.get_context_summary(),
                "tokens": {"prompt": 0, "completion": 0, "total": 0},
                "cost_usd": 0.0,
                "latency_ms": int((time.time() - start_time) * 1000),
                "turn_count": turn_count,
                "error": str(e),
            }

    def _format_conversation(
        self,
        history: List[Dict[str, Any]],
        max_turns: Optional[int] = None,
    ) -> str:
        """Format conversation history for summarization prompt.

        Args:
            history: List of message dicts
            max_turns: Maximum turns to include

        Returns:
            Formatted conversation string
        """
        mt = max_turns
        if mt is None:
            mt = max(2, int(getattr(settings, "SUMMARIZATION_PROMPT_MAX_TURNS", 8) or 8))
        msg_cap = max(120, int(getattr(settings, "SUMMARIZATION_TURN_MESSAGE_MAX_CHARS", 420) or 420))

        # Take last N turns (user + assistant per turn)
        recent = history[-(mt * 2):]

        parts = []
        for i, msg in enumerate(recent):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            detected_product = msg.get("detected_product")

            if len(content) > msg_cap:
                content = content[:msg_cap] + "..."

            role_label = "User" if role == "user" else "Assistant"

            if detected_product and role == "assistant":
                parts.append(f"{role_label} (re: {detected_product}): {content}")
            else:
                parts.append(f"{role_label}: {content}")

        return "\n\n".join(parts)

    def create_context_for_llm(
        self,
        memory: ConversationMemory,
        recent_history: List[Dict[str, Any]],
    ) -> str:
        """Create optimized context string for LLM prompt.

        Combines conversation summary with recent verbatim messages
        for optimal context with minimal tokens.

        Strategy (ConversationSummaryBufferMemory pattern):
        - If summary exists: Summary + last 2 turns verbatim
        - If no summary: Last 3 turns verbatim

        Args:
            memory: Conversation memory with optional summary
            recent_history: Recent conversation messages

        Returns:
            Formatted context string for LLM prompt
        """
        parts = []

        summary_cap = max(400, int(getattr(settings, "SESSION_MEMORY_SUMMARY_IN_PROMPT_MAX_CHARS", 1400) or 1400))
        verbatim_cap = max(120, int(getattr(settings, "SESSION_VERBATIM_MESSAGE_MAX_CHARS", 320) or 320))

        # Add summary if available
        if memory.conversation_summary:
            parts.append("=== Conversation Summary (older context) ===")
            sm = memory.conversation_summary or ""
            if len(sm) > summary_cap:
                sm = sm[:summary_cap] + "..."
            parts.append(sm)
            parts.append("")

            # Add last 2 turns verbatim for immediate context
            recent_turns = recent_history[-4:]  # 2 Q&A pairs
        else:
            # No summary - use last 3 turns
            recent_turns = recent_history[-6:]  # 3 Q&A pairs

        if recent_turns:
            parts.append("=== Recent Messages (verbatim) ===")
            for msg in recent_turns:
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get("content", "")
                if len(content) > verbatim_cap:
                    content = content[:verbatim_cap] + "..."
                parts.append(f"{role}: {content}")
            parts.append("")

        # Add current entity context
        if memory.current_product:
            parts.append(f"[Current focus: {memory.current_product}]")

        return "\n".join(parts) if parts else ""


# Singleton instance
_summarizer_instance: Optional[ConversationSummarizer] = None


def get_summarizer() -> ConversationSummarizer:
    """Get or create singleton ConversationSummarizer instance."""
    global _summarizer_instance
    if _summarizer_instance is None:
        _summarizer_instance = ConversationSummarizer()
    return _summarizer_instance
