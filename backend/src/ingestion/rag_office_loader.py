"""Load DOCX / Excel under RAG into DocumentContent (same shape as PDFProcessor)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from backend.src.config.settings import settings
from backend.src.ingestion.pdf_processor import (
    DocumentContent,
    PageContent,
    PDFProcessor,
    rag_relative_document_id,
)

logger = logging.getLogger(__name__)


def _metadata_from_path(
    file_path: Path, rag_root: Path, sample_text: str
) -> tuple[str, str, str, str, str, str]:
    proc = PDFProcessor()
    document_id = rag_relative_document_id(file_path, rag_root)
    product_name = proc._extract_product_name(file_path)
    document_type = proc._detect_document_type(file_path, sample_text)
    product_family = proc._extract_product_family(file_path)
    version = proc._extract_version(file_path)
    access_level = proc.ACCESS_LEVELS.get(
        document_type, settings.ACCESS_LEVEL_PUBLIC
    )
    return (
        document_id,
        product_name,
        document_type,
        product_family,
        version,
        access_level,
    )


def _extract_docx_plain_text(doc: Any) -> str:
    """Paragraphs + table rows (same idea as legacy ingest_docs_only.extract_docx_text)."""
    lines: list[str] = []
    for para in doc.paragraphs:
        t = (para.text or "").strip()
        if t:
            lines.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells]
            if any(row_text):
                lines.append(" | ".join(row_text))
    return "\n".join(lines).strip()


def load_rag_docx(file_path: Path, rag_root: Path) -> DocumentContent:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    text = _extract_docx_plain_text(doc)
    if not text.strip():
        logger.warning("DOCX has no extractable paragraph or table text: %s", file_path)
    sample = (text[:4000] if text else "") + "\n"
    (
        document_id,
        product_name,
        doc_type,
        family,
        version,
        access,
    ) = _metadata_from_path(file_path, rag_root, sample)
    pages = [PageContent(page_number=1, text=text or " ", ocr_confidence=1.0)]
    return DocumentContent(
        file_path=file_path,
        document_id=document_id,
        product_name=product_name,
        document_type=doc_type,
        pages=pages,
        total_pages=1,
        access_level=access,
        product_family=family,
        version=version,
    )


def load_rag_excel(file_path: Path, rag_root: Path) -> DocumentContent:
    path = file_path
    sheets: dict | None = None
    last_err: Exception | None = None
    for engine in ("openpyxl", "xlrd", None):
        try:
            kw: dict = {"sheet_name": None}
            if engine is not None:
                kw["engine"] = engine
            sheets = pd.read_excel(path, **kw)
            break
        except Exception as e:
            last_err = e
            sheets = None
    if sheets is None:
        raise ValueError(f"Could not read Excel {path}: {last_err}") from last_err

    pages: list[PageContent] = []
    sample_parts: list[str] = []
    for i, (sheet_name, df) in enumerate(sheets.items(), start=1):
        body = df.fillna("").astype(str)
        csv_like = body.to_csv(index=False)
        text = f"Sheet: {sheet_name}\n\n{csv_like}"
        pages.append(PageContent(page_number=i, text=text, ocr_confidence=1.0))
        sample_parts.append(text[:800])
    if not pages:
        pages = [PageContent(page_number=1, text=" ", ocr_confidence=1.0)]
    sample = "\n".join(sample_parts)[:4000]
    (
        document_id,
        product_name,
        doc_type,
        family,
        version,
        access,
    ) = _metadata_from_path(file_path, rag_root, sample)
    return DocumentContent(
        file_path=file_path,
        document_id=document_id,
        product_name=product_name,
        document_type=doc_type,
        pages=pages,
        total_pages=len(pages),
        access_level=access,
        product_family=family,
        version=version,
    )
