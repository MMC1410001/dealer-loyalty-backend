"""Custom exception hierarchy for Acme Paints Product Bot.

All exceptions MUST be typed. Never use bare `Exception`.
Use these exceptions throughout the codebase for consistent error handling.
"""


class AcmepaintsBotError(Exception):
    """Base exception for all application errors."""

    pass


class IngestionError(AcmepaintsBotError):
    """Errors during document ingestion."""

    pass


class PDFProcessingError(IngestionError):
    """Errors during PDF text extraction."""

    pass


class OCRError(IngestionError):
    """Errors during OCR processing."""

    pass


class ChunkingError(IngestionError):
    """Errors during document chunking."""

    pass


class IndexingError(IngestionError):
    """Errors during vector database indexing."""

    pass


class RetrievalError(AcmepaintsBotError):
    """Errors during query retrieval."""

    pass


class RBACViolationError(RetrievalError):
    """Access control violation - user lacks permission."""

    pass


class SearchError(RetrievalError):
    """Errors during vector/keyword search."""

    pass


class GenerationError(AcmepaintsBotError):
    """Errors during LLM response generation."""

    pass


class LowConfidenceError(GenerationError):
    """Response confidence is below threshold."""

    def __init__(self, confidence: float, threshold: float, message: str = ""):
        self.confidence = confidence
        self.threshold = threshold
        super().__init__(
            message or f"Confidence {confidence:.2f} below threshold {threshold:.2f}"
        )


class CitationError(GenerationError):
    """Errors in citation validation."""

    pass


class ExternalServiceError(AcmepaintsBotError):
    """External API failures (Gemini, etc.)."""

    pass


class GeminiAPIError(ExternalServiceError):
    """Errors from Google Gemini API."""

    pass


class QdrantConnectionError(ExternalServiceError):
    """Errors connecting to Qdrant."""

    pass


class AuthenticationError(AcmepaintsBotError):
    """Authentication failures."""

    pass


class SessionError(AuthenticationError):
    """Session management errors."""

    pass
