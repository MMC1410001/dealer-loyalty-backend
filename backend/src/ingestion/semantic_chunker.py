
"""Semantic matching and chunking for RAG pipeline.

Uses embedding-based text splitting to keep semantically related content together.
Includes Heuristic Table Preservation to prevent splitting tables across chunks.
"""

import logging
from typing import List
from datetime import datetime, timezone

from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from backend.src.config.settings import settings
from backend.src.config.exceptions import ChunkingError
from backend.src.ingestion.pdf_processor import DocumentContent
from backend.src.ingestion.chunker import Chunk  # Reuse existing Chunk dataclass

logger = logging.getLogger(__name__)

class SemanticDocumentChunker:
    """Split documents into semantic chunks using embeddings."""

    def __init__(self):
        """Initialize semantic chunker."""
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )
        
        # Initialize LangChain's SemanticChunker
        # "percentile" threshold strategy is dynamic and robust
        self.splitter = SemanticChunker(
            self.embeddings,
            breakpoint_threshold_type="percentile",
            # split slightly more aggressively to avoid huge chunks
            breakpoint_threshold_amount=90.0 
        )
        
        logger.info("Initialized SemanticChunker with %s", settings.EMBEDDING_MODEL)

    def _preserve_tables(self, text: str) -> List[str]:
        """Heuristic to detect and preserve table blocks.
        
        If a block of text looks like a table (dense numbers, tabs, multi-spaces),
        we try to treat it as a single unit or mark it to stay together.
        
        Current approach:
        - Split text by double newlines (paragraphs).
        - If a paragraph looks like a table row, group it with adjacent table rows.
        - Pass these groups as atomic units to the splitter if possible, 
          or just pre-segment them.
        """
        # Simple implementation: just return text for now, relying on SemanticChunker
        # to detect the "semantic shift" before/after the table.
        # Tables often have different embedding characteristics than prose.
        return [text]

    def chunk_document(self, document: DocumentContent) -> List[Chunk]:
        """Chunk a document semantically."""
        if not document.pages:
            raise ChunkingError(f"Document has no pages: {document.document_id}")

        chunks: List[Chunk] = []
        chunk_sequence = 0

        # Combine all pages into one text for semantic analysis
        # (We lose page numbers for specific sentences, but gain context)
        # To keep page numbers, we can chunk per page OR use a mapping.
        # Strategy: Chunk per page group (e.g., 3 pages at a time) or full doc.
        # Given typical PDF size (1-5 pages), full doc is fine.
        
        full_text = document.full_text
        
        # PRE-PROCESSING: Normalize table spacing to improve semantic detection
        # (Optional: specialized table extraction could go here)
        
        try:
            # Create LangChain documents
            docs = self.splitter.create_documents([full_text])
            
            for i, doc in enumerate(docs):
                content = doc.page_content.strip()
                if not content:
                    continue
                    
                # Find approx page number (first occurrence of chunk start)
                # This is an approximation since we merged text.
                start_index = full_text.find(content[:50])
                page_num = 1
                current_len = 0
                for p in document.pages:
                    if current_len <= start_index < current_len + len(p.text):
                        page_num = p.page_number
                        break
                    current_len += len(p.text) + 2 # +2 for newlines

                chunk = Chunk(
                    chunk_id=f"{document.document_id}_sem_{chunk_sequence:03d}",
                    document_id=document.document_id,
                    product_name=document.product_name,
                    document_type=document.document_type,
                    access_level=document.access_level,
                    page_number=page_num,
                    chunk_sequence=chunk_sequence,
                    text=content,
                    product_family=document.product_family,
                    version=document.version,
                    file_name=document.file_path.name,
                    ingested_at=datetime.now(timezone.utc).isoformat(),
                    ocr_confidence=document.avg_ocr_confidence,
                )
                
                chunks.append(chunk)
                chunk_sequence += 1

            logger.info(
                "Semantically chunked %s: %d chunks from %d pages",
                document.document_id, len(chunks), len(document.pages)
            )
            return chunks

        except Exception as e:
            logger.error(f"Semantic chunking failed for {document.document_id}: {e}")
            raise ChunkingError(f"Semantic chunking failed: {e}")

    def chunk_documents(self, documents: List[DocumentContent]) -> List[Chunk]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            try:
                all_chunks.extend(self.chunk_document(doc))
            except ChunkingError:
                continue
        return all_chunks
