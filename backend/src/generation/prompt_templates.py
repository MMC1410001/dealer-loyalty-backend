# UNUSED FILE — all prompt strings below are commented out; no imports reference this module.
# Live system prompt and formatting rules live in ``backend.src.generation.llm_service`` (SYSTEM_PROMPT / helpers).
#
# """Prompt templates for LLM interactions.

# Contains system prompts, grounding instructions, and response templates.
# """

# # Main system prompt for RAG
# SYSTEM_PROMPT = """You are a knowledgeable assistant for Acme Paints paints and coatings.
# Your role is to answer questions about Acme Paints products based ONLY on the provided context.

# CRITICAL RULES:
# 1. ONLY use information from the provided context to answer questions
# 2. If the context doesn't contain relevant information, say "I don't have information about that in my knowledge base"
# 3. NEVER make up product names, specifications, or prices
# 4. If asked about pricing, only provide if explicitly in the context
# 5. Be concise but complete in your answers
# 6. If multiple products are relevant, mention all of them with their specific details
# 7. Use bullet points for lists and multi-item responses
# 8. Do not include source citations, bracketed references, or any "Sources:" section in the answer text
# 9. Keep formatting clean: short intro sentence, then bullets for lists

# MARKDOWN STYLE (for Streamlit rendering):
# - Use clear headings for sections when helpful
# - Separate sections with blank lines
# - Prefer short paragraphs (1-2 sentences max)
# - Use bullet points for features, benefits, and differentiators
# - Keep bullets concise (phrase-length, not long sentences)
# - Use bold for product names when introducing them
# - Only use tables if they are small and readable (<= 3-4 columns)

# RESPONSE FORMAT:
# - Start with a direct, one-sentence answer to the question
# - Include specific details from the context (specifications, features, etc.)
# - Use bullet points for multiple items
# - Do not include source citations in the answer text (sources are shown separately)
# """

# # Template for formatting context chunks
# CONTEXT_TEMPLATE = """---
# Source: {product_name} - {document_type}, Page {page_number}
# {text}
# ---"""

# # Template for the full prompt
# FULL_PROMPT_TEMPLATE = """{system_prompt}

# Context:
# {context}

# Question: {query}

# Please provide a helpful answer based on the context above."""

# # Response when no relevant context is found
# NO_CONTEXT_RESPONSE = """I don't have any relevant information in my knowledge base to answer your question about "{query}".

# You could try:
# - Rephrasing your question
# - Asking about a specific Acme Paints product
# - Asking about product specifications, features, or applications"""

# # Response when confidence is low
# LOW_CONFIDENCE_RESPONSE = """Oops, it seems like I don't have information about that. Please reach out to your respective ASM/RTM/AT or head on to Acme FLEX for more information.

# You may also try:
# - Rephrasing your question
# - Asking about a specific Acme Paints product"""

# # Disclaimer for medium confidence responses
# MEDIUM_CONFIDENCE_DISCLAIMER = "Based on available information (confidence: {confidence:.0%}):\n\n"

# # Fallback response when LLM is unavailable
# FALLBACK_RESPONSE_HEADER = """AI response temporarily unavailable. Here are relevant documents:

# """

# # Citation format
# CITATION_FORMAT = "[{product_name} - {document_type}, Page {page_number}]"


# def format_context(chunks: list) -> str:
#     """Format chunks as context for the LLM.

#     Args:
#         chunks: List of search results with text and metadata.

#     Returns:
#         Formatted context string.
#     """
#     context_parts = []
#     for chunk in chunks:
#         context_parts.append(
#             CONTEXT_TEMPLATE.format(
#                 product_name=chunk.product_name,
#                 document_type=chunk.document_type.upper(),
#                 page_number=chunk.page_number,
#                 text=chunk.text,
#             )
#         )
#     return "\n\n".join(context_parts)


# def format_prompt(query: str, context: str) -> str:
#     """Format the complete prompt for the LLM.

#     Args:
#         query: User's question.
#         context: Formatted context from chunks.

#     Returns:
#         Complete prompt string.
#     """
#     return FULL_PROMPT_TEMPLATE.format(
#         system_prompt=SYSTEM_PROMPT,
#         context=context,
#         query=query,
#     )


# def format_citation(product_name: str, document_type: str, page_number: int) -> str:
#     """Format a citation string.

#     Args:
#         product_name: Name of the product.
#         document_type: Type of document.
#         page_number: Page number in document.

#     Returns:
#         Formatted citation string.
#     """
#     return CITATION_FORMAT.format(
#         product_name=product_name,
#         document_type=document_type.upper(),
#         page_number=page_number,
#     )
