"""PDF text extraction with OCR fallback.

Uses PyMuPDF for text extraction and Tesseract OCR for image-heavy pages.
"""

import logging
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import fitz  # PyMuPDF

from backend.src.config.settings import settings
from backend.src.config.exceptions import PDFProcessingError

logger = logging.getLogger(__name__)

# Native extract shorter than this may be image-only / scanned pages; try Tesseract when OCR is on.
_MIN_NATIVE_TEXT_CHARS_FOR_OCR_SKIP = 50


def _filename_stem_to_document_id_segment(stem: str) -> str:
    """Normalize a file stem to snake_case (same rules as PDFProcessor._generate_document_id)."""
    name = re.sub(r"^\d{1,8}\.?\d{0,8}\s{0,64}", "", stem)
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_") or "doc"


def _dir_name_to_document_id_segment(dirname: str) -> str:
    """Normalize a directory name to snake_case (no leading-version strip)."""
    name = dirname.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def rag_relative_document_id(file_path: Path, rag_root: Path) -> str:
    """Stable Qdrant document_id from path under rag_root (unique per folder + file).

    Basename-only IDs collide when the same filename exists in different folders; this
    encodes the full relative path so each PDF is distinct.
    """
    fp = file_path.resolve()
    root = rag_root.resolve()
    try:
        rel = fp.relative_to(root)
    except ValueError:
        proc = PDFProcessor()
        return proc._generate_document_id(file_path)

    segments: list[str] = []
    parts = rel.parts
    for i, part in enumerate(parts):
        is_last = i == len(parts) - 1
        if is_last:
            raw = Path(part).stem
            seg = _filename_stem_to_document_id_segment(raw)
        else:
            seg = _dir_name_to_document_id_segment(part)
        if seg:
            segments.append(seg)
    return "_".join(segments) if segments else "unknown"


@dataclass
class PageContent:
    """Content extracted from a single PDF page."""

    page_number: int  # 1-indexed
    text: str
    ocr_confidence: float = 1.0  # 1.0 for native text, 0-1 for OCR
    is_ocr: bool = False


@dataclass
class DocumentContent:
    """Content extracted from an entire PDF document."""

    file_path: Path
    document_id: str
    product_name: str
    document_type: str
    pages: list[PageContent] = field(default_factory=list)
    total_pages: int = 0
    access_level: str = "public"
    product_family: str = "unknown"  # allwood, calista, style, one, alldry, etc.
    version: str = "1.0"  # Document version from filename (e.g., "1.1", "2.1")

    @property
    def full_text(self) -> str:
        """Get concatenated text from all pages."""
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def avg_ocr_confidence(self) -> float:
        """Get average OCR confidence across all pages."""
        if not self.pages:
            return 0.0
        return sum(p.ocr_confidence for p in self.pages) / len(self.pages)


class PDFProcessor:
    """Extract text content from PDF documents."""

    # Document type patterns for classification
    # Priority order matters: check filename patterns first, then content
    DOC_TYPE_PATTERNS = {
        # Flipbook must be detected before PIS/brochure to avoid mis-classification
        "flipbook": [r"flip\s{0,12}book", r"flipbook"],
        "pis": [r"information[-_\s]?sheet", r"pis"],  # Product Information Sheet
        "warranty": [r"warranty", r"guarantee"],
        "brochure": [r"brochure", r"catalogue", r"catalog"],
        "pricing": [r"price[-_\s]?list", r"pricing", r"mrp", r"dealer[-_\s]?price"],
        "tds": [r"technical[-_\s]?data[-_\s]?sheet", r"tds", r"specification"],
        "msds": [r"material[-_\s]?safety", r"msds", r"sds", r"safety[-_\s]?data"],
    }

    # Product family patterns for classification
    PRODUCT_FAMILIES = {
        "allwood": [r"allwood"],
        "calista": [r"calista"],
        "style": [r"style"],
        "one": [r"\bone\b"],  # Word boundary to avoid matching "one" in other words
        "alldry": [r"alldry", r"all[-_\s]{0,4}dry"],
        "speak": [r"speak"],
        "impressions": [r"impressions?"],
    }

    # Access level mapping by document type
    ACCESS_LEVELS = {
        "pricing": settings.ACCESS_LEVEL_INTERNAL_ONLY,
        "tds": settings.ACCESS_LEVEL_PUBLIC,
        "msds": settings.ACCESS_LEVEL_PUBLIC,
        "warranty": settings.ACCESS_LEVEL_PUBLIC,
        "pis": settings.ACCESS_LEVEL_PUBLIC,
        "brochure": settings.ACCESS_LEVEL_PUBLIC,
        "flipbook": settings.ACCESS_LEVEL_DEALER_RESTRICTED,
    }

    def __init__(self, ocr_enabled: bool = False):
        """Initialize PDF processor.

        Args:
            ocr_enabled: When True, runs Tesseract OCR on pages where PyMuPDF extracts
                fewer than ~50 characters (typical for scanned PDFs). Requires the
                ``tesseract`` binary on PATH (see pytesseract docs).
        """
        self.ocr_enabled = ocr_enabled

    @staticmethod
    def _try_ocr_page_text(page: fitz.Page) -> tuple[str, float]:
        """Render a page to a bitmap and OCR with Tesseract.

        Returns:
            (text, confidence) where confidence is a coarse 0..1 when text is non-empty.
        """
        try:
            import pytesseract
            from PIL import Image
        except ImportError as e:
            logger.warning("OCR dependencies missing (pytesseract/PIL): %s", e)
            return "", 0.0

        try:
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            raw = pytesseract.image_to_string(img) or ""
            text = raw.strip()
            if not text:
                return "", 0.0
            return raw, 0.82
        except Exception as e:
            logger.warning("Tesseract OCR failed for a page (is tesseract on PATH?): %s", e)
            return "", 0.0

    def process_pdf(
        self,
        file_path: Path,
        rag_document_root: Optional[Path] = None,
    ) -> DocumentContent:
        """Extract text content from a PDF file.

        Args:
            file_path: Path to the PDF file.
            rag_document_root: If set and file_path is under this directory, document_id
                includes the full relative path (avoids basename collisions across folders).

        Returns:
            DocumentContent with extracted text and metadata.

        Raises:
            PDFProcessingError: If PDF cannot be processed.
        """
        if not file_path.exists():
            raise PDFProcessingError(f"PDF file not found: {file_path}")

        try:
            doc = fitz.open(file_path)
        except Exception as e:
            raise PDFProcessingError(f"Failed to open PDF {file_path}: {e}")

        # Extract metadata from filename / path under RAG
        if rag_document_root is not None:
            document_id = rag_relative_document_id(file_path, rag_document_root)
        else:
            document_id = self._generate_document_id(file_path)
        product_name = self._extract_product_name(file_path)
        document_type = self._detect_document_type(file_path, "")
        product_family = self._extract_product_family(file_path)
        version = self._extract_version(file_path)

        pages: list[PageContent] = []

        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                stripped = text.strip()
                ocr_confidence = 1.0
                is_ocr = False

                if self.ocr_enabled and len(stripped) < _MIN_NATIVE_TEXT_CHARS_FOR_OCR_SKIP:
                    ocr_text, ocr_c = self._try_ocr_page_text(page)
                    ocr_stripped = ocr_text.strip()
                    if len(ocr_stripped) > len(stripped) or (not stripped and ocr_stripped):
                        text = ocr_text
                        stripped = ocr_stripped
                        ocr_confidence = ocr_c if ocr_c > 0 else 0.75
                        is_ocr = True

                pages.append(
                    PageContent(
                        page_number=page_num + 1,
                        text=text,
                        ocr_confidence=ocr_confidence,
                        is_ocr=is_ocr,
                    )
                )

            # Re-detect document type with full text
            full_text = "\n".join(p.text for p in pages[:3])  # First 3 pages
            document_type = self._detect_document_type(file_path, full_text)
            access_level = self.ACCESS_LEVELS.get(
                document_type, settings.ACCESS_LEVEL_PUBLIC
            )

            content = DocumentContent(
                file_path=file_path,
                document_id=document_id,
                product_name=product_name,
                document_type=document_type,
                pages=pages,
                total_pages=len(doc),
                access_level=access_level,
                product_family=product_family,
                version=version,
            )

            logger.info(
                "Processed PDF: %s (%d pages, type=%s, access=%s)",
                file_path.name,
                len(pages),
                document_type,
                access_level,
            )

            return content

        finally:
            doc.close()

    def _generate_document_id(self, file_path: Path) -> str:
        """Generate a document ID from filename.

        Format: snake_case from filename without extension.
        Example: "1.1 allwood-pu-interior.pdf" -> "allwood_pu_interior"
        """
        return _filename_stem_to_document_id_segment(file_path.stem)

    def _extract_product_name(self, file_path: Path) -> str:
        """Extract product name from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf"
                -> "Allwood PU Interior"
        """
        name = file_path.stem

        # Remove leading numbers and dots (e.g., "1.1 ", "2.1 ")
        name = re.sub(r"^\d{1,8}\.?\d{0,8}\s{0,64}", "", name)

        # Remove document type suffixes (comprehensive list)
        suffixes = [
            r"[-_\s]information[-_\s]?sheet",
            r"[-_\s]warranty[-_\s]?document",
            r"[-_\s]warranty",
            r"[-_\s]tds",
            r"[-_\s]msds",
            r"[-_\s]brochure",
            r"[-_\s]price[-_\s]?list",
            r"[-_\s]pricing",
            r"[-_\s]flipbook",
            r"[-_\s]flip\s{0,12}book",
            r"[-_\s]catalogue",
            r"[-_\s]catalog",
        ]
        for suffix in suffixes:
            name = re.sub(f"{suffix}$", "", name, flags=re.IGNORECASE)

        # Convert to title case
        name = name.replace("-", " ").replace("_", " ")
        name = " ".join(word.capitalize() for word in name.split())

        # Fix common abbreviations
        name = name.replace(" Pu ", " PU ")
        name = name.replace(" Nc ", " NC ")
        name = name.replace(" Hb ", " HB ")
        name = name.replace(" Acmesales ", " ACMESALES ")

        return name.strip()

    def _detect_document_type(self, file_path: Path, text: str) -> str:
        """Detect document type from filename and content.

        Args:
            file_path: Path to the PDF file.
            text: Extracted text content for analysis.

        Returns:
            Document type string.
        """
        filename_lower = file_path.name.lower()[:2048]
        text_lower = text.lower()[:80_000]

        # Path-aware certificate detection (Prime certificates are stored under:
        # backend/data/improved/RAG/Certifications - Prime Products/**)
        # These files often look like "Prime E70.pdf" and won't match tds/msds patterns.
        # We only apply this if the filename/content doesn't already indicate a stronger type.
        path_lower = "/".join(p.lower() for p in file_path.parts)
        in_cert_folder = (
            "certifications - prime products" in path_lower
            or "/certifications/" in path_lower
            or "\\certifications\\" in str(file_path).lower()
        )

        # Check filename first (priority order in DOC_TYPE_PATTERNS matters)
        for doc_type, patterns in self.DOC_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower):
                    return doc_type

        if in_cert_folder:
            return "certification"

        # Check content only if filename doesn't match
        for doc_type, patterns in self.DOC_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return doc_type

        if in_cert_folder:
            return "certification"

        # Default to pis (product information sheet)
        return "pis"

    def _extract_product_family(self, file_path: Path) -> str:
        """Extract product family from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf" -> "allwood"

        Args:
            file_path: Path to the PDF file.

        Returns:
            Product family string or "unknown".
        """
        filename_lower = file_path.name.lower()
        path_lower = "/".join(p.lower() for p in file_path.parts)

        # Prime certificates and PIS collateral live in dedicated folders; set family explicitly.
        if "certifications - prime products" in path_lower or "insti prime" in path_lower:
            return "prime"

        for family, patterns in self.PRODUCT_FAMILIES.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower):
                    return family

        return "unknown"

    def _extract_version(self, file_path: Path) -> str:
        """Extract document version from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf" -> "1.1"
                 "2.1 calista-warranty-document.pdf" -> "2.1"

        Args:
            file_path: Path to the PDF file.

        Returns:
            Version string or "1.0" as default.
        """
        filename = file_path.name

        # Match version pattern at start of filename (e.g., "1.1 ", "2.1 ", "10.2 ")
        match = re.match(r"^(\d{1,8}\.?\d{0,8})\s{0,64}", filename)
        if match:
            return match.group(1)

        return "1.0"

    def process_directory(
        self, directory: Path, limit: Optional[int] = None
    ) -> list[DocumentContent]:
        """Process all PDFs in a directory.

        Args:
            directory: Path to directory containing PDFs.
            limit: Maximum number of PDFs to process (for testing).

        Returns:
            List of DocumentContent objects.
        """
        if not directory.exists():
            raise PDFProcessingError(f"Directory not found: {directory}")

        pdf_files = sorted(directory.glob("*.pdf"))

        if limit:
            pdf_files = pdf_files[:limit]

        logger.info("Processing %d PDF files from %s", len(pdf_files), directory)

        results = []
        for pdf_file in pdf_files:
            try:
                content = self.process_pdf(pdf_file)
                results.append(content)
            except PDFProcessingError as e:
                logger.error("Failed to process %s: %s", pdf_file.name, e)
                continue

        return results
