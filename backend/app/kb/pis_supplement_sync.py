"""Incremental sync of pis_warranty_supplement.json from RAG PIS / warranty PDFs.

Paired with Qdrant RAG sync: when PIS or warranty PDFs are added, replaced, or removed,
structured facts are extracted (LLM + regex fallback) into pis_warranty_supplement.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from backend.app.kb.pis_supplement_extractor import (
    build_supplement_doc,
    offering_from_document,
)
from backend.app.kb.pis_supplement_llm_extractor import llm_offering_from_document
from backend.src.ingestion.pdf_processor import PDFProcessor, rag_relative_document_id

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
IMPROVED_ROOT = _REPO_ROOT / "backend" / "data" / "improved"
RAG_DIR = IMPROVED_ROOT / "RAG"
SUPPLEMENT_JSON_PATH = IMPROVED_ROOT / "json_files" / "pis_warranty_supplement.json"
DEFAULT_MANIFEST_PATH = IMPROVED_ROOT / ".pis_supplement_sync_state.json"

_PIS_PREFIX = "product information sheets/"
_WARRANTY_PREFIX = "warranty/"


def supplement_json_path() -> Path:
    return SUPPLEMENT_JSON_PATH


def is_pis_or_warranty_pdf(path: Path, rag_root: Path = RAG_DIR) -> bool:
    """True when path is a PDF under RAG/Product Information Sheets or RAG/Warranty."""
    if path.suffix.lower() != ".pdf":
        return False
    try:
        rel = path.resolve().relative_to(rag_root.resolve()).as_posix().lower()
    except ValueError:
        return False
    return rel.startswith(_PIS_PREFIX) or rel.startswith(_WARRANTY_PREFIX)


def iter_pis_warranty_pdfs(rag_dir: Path = RAG_DIR) -> Iterator[Tuple[Path, str]]:
    if not rag_dir.is_dir():
        return
    for path in sorted(rag_dir.rglob("*.pdf")):
        if is_pis_or_warranty_pdf(path, rag_dir):
            yield path, rag_relative_document_id(path, rag_dir)


def load_supplement_doc() -> Dict[str, Any]:
    fp = supplement_json_path()
    if not fp.is_file():
        return {}
    return json.loads(fp.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff"))


def save_supplement_doc(doc: Dict[str, Any]) -> None:
    fp = supplement_json_path()
    fp.parent.mkdir(parents=True, exist_ok=True)
    with fp.open("w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    invalidate_supplement_cache()


def invalidate_supplement_cache() -> None:
    try:
        from backend.app.kb.json_store import get_json_store

        store = get_json_store()
        store._improved_json_doc_cache.pop("pis_warranty_supplement", None)
    except Exception:
        pass


def _offerings_index(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for page in doc.get("pages") or []:
        for sec in page.get("sections") or []:
            for off in sec.get("offerings") or []:
                eid = off.get("entity_id")
                if eid:
                    index[str(eid)] = off
    return index


def _entity_id_for_document(document_id: str) -> str:
    return f"supplement_{document_id}"


def _remove_document_ids(index: Dict[str, Dict[str, Any]], document_ids: Set[str]) -> int:
    removed = 0
    for did in document_ids:
        eid = _entity_id_for_document(did)
        if eid in index:
            del index[eid]
            removed += 1
            continue
        for eid2, off in list(index.items()):
            if off.get("source_document_id") == did:
                del index[eid2]
                removed += 1
    return removed


def _merge_llm_into_offering(base: Dict[str, Any], llm_fields: Dict[str, Any], *, llm_ok: bool) -> Dict[str, Any]:
    out = dict(base)
    if not llm_ok:
        return out
    method = str(base.get("extract_method") or "native")
    out["extract_method"] = f"llm+{method}" if method else "llm"
    if llm_fields.get("product_name"):
        out["product_name"] = llm_fields["product_name"]
    for key in ("specs", "warranty", "features", "painting_system_steps", "bases", "shades"):
        if llm_fields.get(key):
            out[key] = llm_fields[key]
    if llm_fields.get("extraction_snippet"):
        out["llm_evidence"] = llm_fields["extraction_snippet"]
    return out


def extract_offering_for_pdf(
    path: Path,
    processor: Optional[PDFProcessor] = None,
    *,
    use_llm: bool = True,
    use_ocr: bool = True,
    llm: Any = None,
    rag_root: Path = RAG_DIR,
) -> Optional[Dict[str, Any]]:
    """Process one PIS/warranty PDF into a supplement offering dict."""
    proc = processor or PDFProcessor(ocr_enabled=use_ocr)
    doc = proc.process_pdf(path, rag_document_root=rag_root)
    if not doc or not doc.pages:
        logger.warning("No text extracted from %s", path.name)
        return None

    regex_off = offering_from_document(doc, use_ocr=use_ocr)
    if not use_llm:
        return regex_off

    if llm is None:
        from backend.src.generation.llm_service import LLMService

        llm = LLMService()

    llm_fields, stats = llm_offering_from_document(doc, llm=llm)
    merged = _merge_llm_into_offering(regex_off, llm_fields, llm_ok=stats.parse_ok)
    if stats.error and not stats.parse_ok:
        logger.warning("LLM extract fell back to regex for %s: %s", path.name, stats.error)
    return merged


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if not manifest_path.is_file():
        return {"files": {}}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"files": {}}
    except Exception:
        return {"files": {}}


def _save_manifest(manifest_path: Path, files: Dict[str, Dict[str, int]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8")


def _disk_pis_warranty_index(rag_dir: Path = RAG_DIR) -> Dict[str, Tuple[Path, str, int, int]]:
    """rel_path -> (path, document_id, mtime_ns, size)."""
    out: Dict[str, Tuple[Path, str, int, int]] = {}
    root = rag_dir.resolve()
    for path, doc_id in iter_pis_warranty_pdfs(rag_dir):
        pr = path.resolve()
        rel = pr.relative_to(root).as_posix()
        st = pr.stat()
        out[rel] = (pr, doc_id, int(st.st_mtime_ns), st.st_size)
    return out


def plan_supplement_sync(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    reindex_all: bool = False,
) -> Tuple[Set[str], List[Path], Dict[str, Dict[str, int]]]:
    """Plan deletes and ingests from disk vs supplement manifest (PIS/warranty only)."""
    disk = _disk_pis_warranty_index()
    disk_doc_ids = {t[1] for t in disk.values()}
    existing = load_supplement_doc()
    existing_ids = {
        str(off.get("source_document_id"))
        for off in _offerings_index(existing).values()
        if off.get("source_document_id")
    }
    prev_files = _load_manifest(manifest_path).get("files") or {}

    to_delete: Set[str] = set(existing_ids - disk_doc_ids)
    to_ingest: List[Path] = []

    if reindex_all:
        to_delete = set(disk_doc_ids)
        to_ingest = [t[0] for t in disk.values()]
    else:
        for rel, (path, doc_id, mtime_ns, size) in disk.items():
            prev = prev_files.get(rel)
            missing = doc_id not in existing_ids
            changed = prev is not None and (prev.get("mtime_ns") != mtime_ns or prev.get("size") != size)
            if missing:
                to_delete.add(doc_id)
                to_ingest.append(path)
            elif changed:
                to_delete.add(doc_id)
                to_ingest.append(path)

    new_manifest = {rel: {"mtime_ns": mtime, "size": size} for rel, (_, _, mtime, size) in disk.items()}
    return to_delete, to_ingest, new_manifest


def sync_supplement_for_rag_changes(
    *,
    paths_to_ingest: List[Path],
    document_ids_to_delete: Set[str],
    dry_run: bool = False,
    use_llm: bool = True,
    use_ocr: bool = True,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Update supplement JSON for PIS/warranty paths touched by a RAG/Qdrant sync."""
    pis_ingest = [p.resolve() for p in paths_to_ingest if is_pis_or_warranty_pdf(p)]
    pis_delete = set(document_ids_to_delete)

    disk_ids = {doc_id for _, doc_id in iter_pis_warranty_pdfs()}
    existing = load_supplement_doc()
    index = _offerings_index(existing)
    orphan_ids = {
        str(off.get("source_document_id"))
        for off in index.values()
        if off.get("source_document_id") and str(off.get("source_document_id")) not in disk_ids
    }
    pis_delete |= orphan_ids

    if not pis_ingest and not pis_delete:
        return {
            "skipped": True,
            "reason": "no_pis_warranty_changes",
            "offerings_removed": 0,
            "offerings_written": 0,
        }

    return _apply_supplement_sync(
        index=index,
        existing_doc=existing,
        document_ids_to_delete=pis_delete,
        paths_to_ingest=pis_ingest,
        dry_run=dry_run,
        use_llm=use_llm,
        use_ocr=use_ocr,
        manifest_path=manifest_path,
    )


def run_supplement_sync(
    *,
    dry_run: bool = False,
    use_llm: bool = True,
    use_ocr: bool = True,
    reindex_all: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Standalone supplement sync (filesystem + manifest)."""
    to_delete, to_ingest, new_manifest = plan_supplement_sync(
        manifest_path=manifest_path,
        reindex_all=reindex_all,
    )
    if limit is not None:
        to_ingest = to_ingest[: max(0, limit)]

    existing = load_supplement_doc()
    index = _offerings_index(existing)

    stats = _apply_supplement_sync(
        index=index,
        existing_doc=existing,
        document_ids_to_delete=to_delete,
        paths_to_ingest=to_ingest,
        dry_run=dry_run,
        use_llm=use_llm,
        use_ocr=use_ocr,
        manifest_path=manifest_path,
        new_manifest_files=new_manifest,
    )
    stats["planned_delete_ids"] = len(to_delete)
    stats["planned_ingest_files"] = len(to_ingest)
    return stats


def _apply_supplement_sync(
    *,
    index: Dict[str, Dict[str, Any]],
    existing_doc: Dict[str, Any],
    document_ids_to_delete: Set[str],
    paths_to_ingest: List[Path],
    dry_run: bool,
    use_llm: bool,
    use_ocr: bool,
    manifest_path: Path,
    new_manifest_files: Optional[Dict[str, Dict[str, int]]] = None,
) -> Dict[str, Any]:
    removed = _remove_document_ids(index, document_ids_to_delete)

    if dry_run:
        return {
            "dry_run": True,
            "offerings_removed": removed,
            "paths_to_ingest": [str(p) for p in paths_to_ingest],
            "document_ids_to_delete": sorted(document_ids_to_delete),
            "offerings_after": len(index) + len(paths_to_ingest),
        }

    processor = PDFProcessor(ocr_enabled=use_ocr)
    llm = None
    if use_llm:
        from backend.src.generation.llm_service import LLMService

        llm = LLMService()

    written = 0
    failed: List[str] = []
    for path in paths_to_ingest:
        try:
            offering = extract_offering_for_pdf(
                path, processor, use_llm=use_llm, use_ocr=use_ocr, llm=llm
            )
            if offering and offering.get("entity_id"):
                index[str(offering["entity_id"])] = offering
                written += 1
            else:
                failed.append(path.name)
        except Exception as exc:
            logger.exception("Failed to extract supplement for %s: %s", path, exc)
            failed.append(path.name)

    if paths_to_ingest and written == 0:
        raise RuntimeError(
            f"All {len(paths_to_ingest)} supplement extractions failed; "
            f"pis_warranty_supplement.json was not updated."
        )

    source_dirs = sorted({str(RAG_DIR / "Product Information Sheets"), str(RAG_DIR / "Warranty")})
    built_from = ", ".join(source_dirs)
    new_doc = build_supplement_doc(list(index.values()), built_from=built_from)

    prev_meta = existing_doc.get("doc_meta") if isinstance(existing_doc.get("doc_meta"), dict) else {}
    meta = dict(new_doc.get("doc_meta") or {})
    meta["source_directories"] = source_dirs
    meta["build_stats"] = {
        "pdfs_scanned": len(index),
        "offerings_written": len(index),
        "pdfs_skipped": len(failed),
        "ocr_enabled": use_ocr,
        "llm_enabled": use_llm,
        "merged_with_existing": bool(existing_doc),
        "incremental_ingest": len(paths_to_ingest),
        "incremental_removed": removed,
    }
    if prev_meta.get("purpose"):
        meta["purpose"] = prev_meta["purpose"]
    new_doc["doc_meta"] = meta

    save_supplement_doc(new_doc)

    if new_manifest_files is None:
        new_manifest_files = {
            rel: {"mtime_ns": mtime, "size": size}
            for rel, (_, _, mtime, size) in _disk_pis_warranty_index().items()
        }
    _save_manifest(manifest_path, new_manifest_files)

    logger.info(
        "pis_warranty_supplement updated: %d offerings (%d removed, %d ingested, %d failed)",
        len(index),
        removed,
        written,
        len(failed),
    )
    return {
        "offerings_total": len(index),
        "offerings_removed": removed,
        "offerings_written": written,
        "failed_files": failed,
        "output": str(supplement_json_path()),
        "manifest": str(manifest_path),
    }
