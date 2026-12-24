"""Document chunking for RAG pipeline.

Splits documents into semantic chunks optimized for embedding and retrieval.
"""

import logging
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.src.config.settings import settings
from backend.src.config.exceptions import ChunkingError
from backend.src.ingestion.pdf_processor import DocumentContent

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single chunk of document content with metadata.

    This follows the standard payload schema defined in architecture.
    """

    # Required fields (architecture-specified)
    chunk_id: str  # Format: {doc_id}_chunk_{seq:03d}
    document_id: str
    product_name: str
    document_type: str  # tds|msds|brochure|pricing|warranty|pis|flipbook
    access_level: str  # public|dealer_restricted|internal_only
    page_number: int  # 1-indexed source page
    chunk_sequence: int  # Position in document
    text: str  # Chunk content

    # Metadata fields
    product_family: str = "unknown"  # allwood|calista|style|one|alldry|speak|impressions
    version: str = "1.0"  # Document version from filename
    file_name: Optional[str] = None  # Display name for citations
    ingested_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ocr_confidence: float = 1.0
    superseded: bool = False

    def to_payload(self) -> dict:
        """Convert chunk to Qdrant payload format.

        Returns:
            Dictionary with snake_case keys per architecture spec.
        """
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "product_name": self.product_name,
            "product_family": self.product_family,
            "document_type": self.document_type,
            "access_level": self.access_level,
            "page_number": self.page_number,
            "page_start": self.page_number,
            "page_end": self.page_number,
            "file_name": getattr(self, "file_name", None) or self.document_id,
            "chunk_sequence": self.chunk_sequence,
            "version": self.version,
            "ingested_at": self.ingested_at,
            "ocr_confidence": self.ocr_confidence,
            "superseded": self.superseded,
        }


class DocumentChunker:
    """Split documents into chunks for embedding."""

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
    ):
        """Initialize chunker with size parameters.

        Args:
            chunk_size: Target chunk size in characters.
            chunk_overlap: Overlap between chunks for context preservation.
        """
        # Convert token counts to approximate character counts
        # Assuming ~4 characters per token
        char_size = chunk_size * 4
        char_overlap = chunk_overlap * 4

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=char_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        logger.info(
            "Initialized chunker: size=%d chars, overlap=%d chars",
            char_size,
            char_overlap,
        )

    def chunk_document(self, document: DocumentContent) -> list[Chunk]:
        """Split a document into chunks.

        Args:
            document: Processed PDF document content.

        Returns:
            List of Chunk objects with metadata.

        Raises:
            ChunkingError: If chunking fails.
        """
        if not document.pages:
            raise ChunkingError(f"Document has no pages: {document.document_id}")

        chunks: list[Chunk] = []
        chunk_sequence = 0

        for page in document.pages:
            if not page.text.strip():
                continue

            # Split page text into chunks
            page_chunks = self.splitter.split_text(page.text)

            for chunk_text in page_chunks:
                if not chunk_text.strip():
                    continue

                chunk = Chunk(
                    chunk_id=f"{document.document_id}_chunk_{chunk_sequence:03d}",
                    document_id=document.document_id,
                    product_name=document.product_name,
                    document_type=document.document_type,
                    access_level=document.access_level,
                    page_number=page.page_number,
                    chunk_sequence=chunk_sequence,
                    text=chunk_text.strip(),
                    product_family=document.product_family,
                    version=document.version,
                    file_name=document.file_path.name,
                    ocr_confidence=page.ocr_confidence,
                )

                chunks.append(chunk)
                chunk_sequence += 1

        logger.info(
            "Chunked document %s: %d chunks from %d pages",
            document.document_id,
            len(chunks),
            len(document.pages),
        )

        return chunks

    def chunk_documents(self, documents: list[DocumentContent]) -> list[Chunk]:
        """Chunk multiple documents.

        Args:
            documents: List of processed documents.

        Returns:
            Flat list of all chunks from all documents.
        """
        all_chunks: list[Chunk] = []

        for document in documents:
            try:
                chunks = self.chunk_document(document)
                all_chunks.extend(chunks)
            except ChunkingError as e:
                logger.error("Failed to chunk %s: %s", document.document_id, e)
                continue

        logger.info(
            "Total chunks created: %d from %d documents",
            len(all_chunks),
            len(documents),
        )

        return all_chunks
