"""Background case document ingestion processor, retry, and OCR review (FR-27, FR-28, NFR-10)."""

from __future__ import annotations

import json
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Sequence

from backend.cases.chunker import index_case_document
from backend.cases.errors import CaseClosedError, CaseNotFoundError, DocumentNotFoundError
from backend.cases.intake import (
    PreExtractedPage,
    extract_document_pages,
    list_document_pages,
    save_page_correction,
)
from backend.cases.ocr import OCRBackend
from backend.cases.repository import CaseRepository
from backend.cases.schemas import CaseDocumentPageRecord, CaseDocumentRecord
from backend.rag.chunking.config import ChunkingConfig

logger = logging.getLogger("justitia.cases.worker")


def _log_event(event: str, **fields: Any) -> None:
    """Emit structured metadata-only logs (zero case text, NFR-05)."""
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def _compute_ocr_summary(pages: Sequence[CaseDocumentPageRecord]) -> dict[str, Any]:
    ocr_confs = [p.ocr_confidence for p in pages if p.source_mode == "ocr" and p.ocr_confidence is not None]
    avg_conf = round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None
    has_hw = any(p.is_handwritten for p in pages)
    has_low = any(p.needs_review and not p.is_handwritten for p in pages)
    any_review = any(p.needs_review for p in pages)
    return {
        "page_count": len(pages),
        "ocr_avg_confidence": avg_conf,
        "has_handwriting": has_hw,
        "has_low_confidence_pages": has_low,
        "any_needs_review": any_review,
    }


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc).replace("\n", " ").strip()
    if len(msg) > 240:
        msg = msg[:237] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


class CaseDocumentProcessor:
    """Coordinates intake -> OCR -> chunking -> embedding -> review status transitions."""

    def __init__(
        self,
        repo: CaseRepository | None = None,
        *,
        ocr_backend: OCRBackend | None = None,
        embedder: Any | None = None,
        confidence_threshold: float | None = None,
        render_dpi: int | None = None,
        min_text_chars: int | None = None,
        chunk_config: ChunkingConfig | None = None,
        user_id: str | None = None,
    ) -> None:
        self.repo = repo or CaseRepository(user_id=user_id)
        self._user_id = user_id if user_id is not None else getattr(self.repo, "_user_id", None)
        self.ocr_backend = ocr_backend
        self.embedder = embedder
        self.confidence_threshold = confidence_threshold
        self.render_dpi = render_dpi
        self.min_text_chars = min_text_chars
        self.chunk_config = chunk_config

    def process_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        pre_extracted_pages: Sequence[PreExtractedPage] | None = None,
        raise_on_error: bool = True,
    ) -> CaseDocumentRecord:
        """Process a queued document end to end into searchable case passages."""
        case_rec = self.repo.get_case(case_id)
        if case_rec is None:
            raise CaseNotFoundError(f"Case not found: {case_id}")
        if case_rec.status == "closed":
            raise CaseClosedError(f"Case {case_id} is closed and read-only.")
        if self.repo.get_document(case_id, doc_id) is None:
            raise DocumentNotFoundError(f"Document not found: {doc_id}")

        self.repo.update_document_status(case_id, doc_id, "processing", error_message=None)
        try:
            pages = extract_document_pages(
                self.repo,
                case_id,
                doc_id,
                ocr_backend=self.ocr_backend,
                pre_extracted_pages=pre_extracted_pages,
                confidence_threshold=self.confidence_threshold,
                render_dpi=self.render_dpi,
                min_text_chars=self.min_text_chars,
                user_id=self._user_id,
            )
            stats = _compute_ocr_summary(pages)
            # Persist OCR stats before indexing so legal_documents.ocr_quality matches.
            self.repo.update_document_status(
                case_id,
                doc_id,
                "processing",
                error_message=None,
                page_count=stats["page_count"],
                ocr_avg_confidence=stats["ocr_avg_confidence"],
                has_handwriting=stats["has_handwriting"],
                has_low_confidence_pages=stats["has_low_confidence_pages"],
            )
            index_case_document(
                self.repo,
                case_id,
                doc_id,
                embedder=self.embedder,
                cfg=self.chunk_config,
                user_id=self._user_id,
            )
            final_status = "needs_review" if stats["any_needs_review"] else "done"
            updated = self.repo.update_document_status(
                case_id,
                doc_id,
                final_status,
                error_message=None,
                page_count=stats["page_count"],
                ocr_avg_confidence=stats["ocr_avg_confidence"],
                has_handwriting=stats["has_handwriting"],
                has_low_confidence_pages=stats["has_low_confidence_pages"],
            )
            _log_event(
                "case_document_processed",
                case_id=case_id,
                doc_id=doc_id,
                status=final_status,
                pages=stats["page_count"],
                ocr_avg_confidence=stats["ocr_avg_confidence"],
            )
            return updated
        except Exception as exc:
            err_text = _sanitize_error(exc)
            failed = self.repo.update_document_status(
                case_id,
                doc_id,
                "failed",
                error_message=err_text,
            )
            _log_event(
                "case_document_failed",
                case_id=case_id,
                doc_id=doc_id,
                error_type=type(exc).__name__,
            )
            if raise_on_error:
                raise
            return failed

    def retry_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        pre_extracted_pages: Sequence[PreExtractedPage] | None = None,
        raise_on_error: bool = True,
    ) -> CaseDocumentRecord:
        """Reset a failed document to queued and re-run processing (FR-27)."""
        self.repo.update_document_status(case_id, doc_id, "queued", error_message=None)
        return self.process_document(
            case_id,
            doc_id,
            pre_extracted_pages=pre_extracted_pages,
            raise_on_error=raise_on_error,
        )

    def correct_page_and_reindex(
        self,
        case_id: str,
        doc_id: str,
        page_number: int,
        corrected_text: str,
        *,
        corrected_by: str | None = None,
        clear_review_flag: bool = True,
    ) -> tuple[CaseDocumentPageRecord, CaseDocumentRecord]:
        """Save human OCR correction, re-index passages, and update review status (FR-28)."""
        page = save_page_correction(
            self.repo,
            case_id,
            doc_id,
            page_number,
            corrected_text,
            corrected_by=corrected_by,
            clear_review_flag=clear_review_flag,
            user_id=self._user_id,
        )
        index_case_document(
            self.repo,
            case_id,
            doc_id,
            embedder=self.embedder,
            cfg=self.chunk_config,
            user_id=self._user_id,
        )
        all_pages = list_document_pages(case_id, doc_id, user_id=self._user_id)
        stats = _compute_ocr_summary(all_pages)
        new_status = "needs_review" if stats["any_needs_review"] else "done"
        doc = self.repo.update_document_status(
            case_id,
            doc_id,
            new_status,
            error_message=None,
            page_count=stats["page_count"],
            ocr_avg_confidence=stats["ocr_avg_confidence"],
            has_handwriting=stats["has_handwriting"],
            has_low_confidence_pages=stats["has_low_confidence_pages"],
        )
        _log_event(
            "case_page_corrected_and_reindexed",
            case_id=case_id,
            doc_id=doc_id,
            page_number=page_number,
            doc_status=new_status,
        )
        return page, doc


class BackgroundIngestionQueue:
    """Single-worker background thread queue so OCR/embedding never blocks callers (NFR-10)."""

    def __init__(self, processor: CaseDocumentProcessor, *, max_workers: int = 1) -> None:
        self.processor = processor
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="justitia-ingest")
        self._futures: list[Future[CaseDocumentRecord]] = []

    def enqueue(
        self,
        case_id: str,
        doc_id: str,
        *,
        pre_extracted_pages: Sequence[PreExtractedPage] | None = None,
    ) -> Future[CaseDocumentRecord]:
        fut = self._executor.submit(
            self.processor.process_document,
            case_id,
            doc_id,
            pre_extracted_pages=pre_extracted_pages,
            raise_on_error=False,
        )
        self._futures.append(fut)
        return fut

    def wait_all(self, timeout: float | None = None) -> list[CaseDocumentRecord]:
        results = [f.result(timeout=timeout) for f in self._futures]
        self._futures.clear()
        return results

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
