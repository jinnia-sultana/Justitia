"""Reads uploaded case documents in the background (FR-25 to FR-28, NFR-10).

`CaseDocumentProcessor` does the work on one document. `IngestionWorker` takes documents from
the queue in Postgres and acts as the person who queued each one, so it sees no other case.

Run with: python -m backend.cases.run_worker
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, NamedTuple, Sequence

from backend.cases.chunker import index_case_document
from backend.cases.errors import CaseClosedError, CaseNotFoundError, DocumentNotFoundError
from backend.cases.intake import (
    PreExtractedPage,
    extract_document_pages,
    list_document_pages,
)
from backend.cases.ocr import OCRBackend, PaddleOCRVLBackend
from backend.cases.repository import CaseRepository
from backend.cases.schemas import CaseDocumentPageRecord, CaseDocumentRecord
from backend.db.connection import db_session
from backend.rag.chunking.config import ChunkingConfig
from backend.storage.base import FileStorage
from backend.storage.factory import get_file_storage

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
        claim_id: str | None = None,
        raise_on_error: bool = True,
    ) -> CaseDocumentRecord:
        """Process a queued document end to end into searchable case passages."""

        def read() -> list[CaseDocumentPageRecord]:
            return extract_document_pages(
                self.repo,
                case_id,
                doc_id,
                ocr_backend=self.ocr_backend,
                pre_extracted_pages=pre_extracted_pages or self.repo.browser_pages(case_id, doc_id),
                confidence_threshold=self.confidence_threshold,
                render_dpi=self.render_dpi,
                min_text_chars=self.min_text_chars,
                claim_id=claim_id,
                user_id=self._user_id,
            )

        return self._run(case_id, doc_id, read, claim_id, raise_on_error)

    def reindex_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        claim_id: str | None = None,
        raise_on_error: bool = True,
    ) -> CaseDocumentRecord:
        """Make corrected page text searchable without reading the file again (FR-28)."""

        def stored() -> list[CaseDocumentPageRecord]:
            return list_document_pages(case_id, doc_id, user_id=self._user_id)

        return self._run(case_id, doc_id, stored, claim_id, raise_on_error)

    def _run(
        self,
        case_id: str,
        doc_id: str,
        get_pages: Callable[[], list[CaseDocumentPageRecord]],
        claim_id: str | None,
        raise_on_error: bool,
    ) -> CaseDocumentRecord:
        case_rec = self.repo.get_case(case_id)
        if case_rec is None:
            raise CaseNotFoundError(f"Case not found: {case_id}")
        if case_rec.status == "closed":
            raise CaseClosedError(f"Case {case_id} is closed and read-only.")

        self.repo.update_document_status(case_id, doc_id, "processing", claim_id=claim_id)
        try:
            stats = _compute_ocr_summary(get_pages())
            final_status = "needs_review" if stats.pop("any_needs_review") else "done"
            # Persist OCR stats before indexing so legal_documents.ocr_quality matches.
            self.repo.update_document_status(case_id, doc_id, "processing", claim_id=claim_id, **stats)
            index_case_document(
                self.repo,
                case_id,
                doc_id,
                embedder=self.embedder,
                cfg=self.chunk_config,
                user_id=self._user_id,
            )
            updated = self.repo.update_document_status(
                case_id, doc_id, final_status, claim_id=claim_id, **stats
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
        except DocumentNotFoundError:
            raise  # deleted, corrected or taken over meanwhile: there is nothing to mark as failed
        except Exception as exc:
            failed = self.repo.update_document_status(
                case_id, doc_id, "failed", error_message=_sanitize_error(exc), claim_id=claim_id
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


class _LazyEmbedder:
    """Loads BGE-M3 once, when the first document needs it."""

    def __init__(self) -> None:
        self._model: Any | None = None

    def encode(self, texts: Sequence[str]) -> Any:
        if self._model is None:
            from backend.rag.embedding.bge_m3 import BGEM3Embedder

            self._model = BGEM3Embedder()
        return self._model.encode(texts)


class _Claim(NamedTuple):
    case_id: str
    doc_id: str
    user_id: str
    work: str
    claim_id: str


class IngestionWorker:
    """Takes one document at a time. Several workers can share the queue."""

    HEARTBEAT_SECONDS = 30
    STALE_SECONDS = 120
    IDLE_SECONDS = 3
    CLEANUP_SECONDS = 600

    def __init__(
        self,
        storage: FileStorage | None = None,
        *,
        ocr_backend: OCRBackend | None = None,
        embedder: Any | None = None,
    ) -> None:
        self._storage = storage or get_file_storage()
        self._ocr = ocr_backend or PaddleOCRVLBackend()  # loads its model on first use
        self._embedder = embedder or _LazyEmbedder()

    def run_once(self) -> bool:
        """Process the next document. False when nothing is waiting."""
        with db_session() as conn:
            row = conn.execute("SELECT * FROM claim_next_document(%s)", (self.STALE_SECONDS,)).fetchone()
        if row is None:
            return False
        claim = _Claim(*row)
        processor = CaseDocumentProcessor(
            CaseRepository(self._storage, user_id=claim.user_id),
            ocr_backend=self._ocr,
            embedder=self._embedder,
        )
        work = processor.reindex_document if claim.work == "index" else processor.process_document
        try:
            with self._heartbeat(claim):
                work(claim.case_id, claim.doc_id, claim_id=claim.claim_id, raise_on_error=False)
        except (CaseNotFoundError, CaseClosedError, DocumentNotFoundError) as exc:
            _log_event("case_document_left", doc_id=claim.doc_id, reason=type(exc).__name__)
        return True

    @contextmanager
    def _heartbeat(self, claim: _Claim) -> Iterator[None]:
        finished = threading.Event()

        def beat() -> None:
            while not finished.wait(self.HEARTBEAT_SECONDS):
                try:
                    with db_session(case_id=claim.case_id, user_id=claim.user_id) as conn:
                        conn.execute(
                            "UPDATE case_documents SET heartbeat_at = now() WHERE doc_id = %s AND claim_id = %s",
                            (claim.doc_id, claim.claim_id),
                        )
                except Exception as exc:  # the next beat may get through
                    _log_event("heartbeat_failed", error_type=type(exc).__name__)

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            finished.set()
            thread.join()

    def run_forever(self) -> None:
        next_cleanup = 0.0
        while True:
            try:
                if time.monotonic() >= next_cleanup:
                    next_cleanup = time.monotonic() + self.CLEANUP_SECONDS
                    CaseRepository(self._storage).finish_planned_deletions()
                if not self.run_once():
                    time.sleep(self.IDLE_SECONDS)
            except Exception as exc:  # the database or the store is away; keep trying
                _log_event("worker_error", error_type=type(exc).__name__)
                time.sleep(self.IDLE_SECONDS)
