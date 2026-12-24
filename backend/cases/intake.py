"""Case document page extraction, OCR routing, and human OCR review (FR-25, FR-26, FR-28)."""

from __future__ import annotations

import io
import os
from typing import Any, Sequence

import pymupdf
from dotenv import load_dotenv
from PIL import Image
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.cases.errors import DocumentNotFoundError, DocumentStateError, DocumentValidationError
from backend.cases.ocr import OCRBackend, OCRPageResult, PaddleOCRVLBackend
from backend.cases.repository import CaseRepository
from backend.cases.schemas import CaseDocumentPageRecord, PageLanguage, PreExtractedPage
from backend.db.connection import db_session
from backend.rag.chunking.normalize import detect_language, is_bijoy_ansi
from backend.storage.base import make_page_image_key

load_dotenv()

DEFAULT_RENDER_DPI = int(os.getenv("OCR_RENDER_DPI", "200"))
DEFAULT_TEXT_LAYER_MIN_CHARS = int(os.getenv("TEXT_LAYER_MIN_CHARS", "40"))
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.75"))


def _non_ws_len(text: str) -> int:
    return sum(1 for ch in (text or "") if not ch.isspace())


def _normalize_language(text: str) -> PageLanguage:
    lang = detect_language(text)
    return lang if lang in ("en", "bn", "mixed") else "en"


def _extract_pymupdf_word_boxes(page: pymupdf.Page) -> list[dict[str, Any]]:
    rect = page.rect
    w = float(rect.width) if rect.width > 0 else 1.0
    h = float(rect.height) if rect.height > 0 else 1.0
    boxes: list[dict[str, Any]] = []
    for item in page.get_text("words"):
        x0, y0, x1, y1, word = item[0], item[1], item[2], item[3], item[4]
        if not word:
            continue
        boxes.append(
            {
                "text": str(word),
                "bbox": [
                    round(max(0.0, min(1.0, float(x0) / w)), 5),
                    round(max(0.0, min(1.0, float(y0) / h)), 5),
                    round(max(0.0, min(1.0, float(x1) / w)), 5),
                    round(max(0.0, min(1.0, float(y1) / h)), 5),
                ],
                "polygon": None,
                "confidence": None,
            }
        )
    return boxes


def _image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_pdf_page_to_image(page: pymupdf.Page, dpi: int) -> tuple[Image.Image, bytes]:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    png_bytes = pix.tobytes("png")
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return img, png_bytes


def _persist_pages(
    case_id: str,
    doc_id: str,
    page_rows: Sequence[dict[str, Any]],
    *,
    claim_id: str | None = None,
    user_id: str | None = None,
) -> list[CaseDocumentPageRecord]:
    with db_session(case_id=case_id, user_id=user_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # Reading takes minutes. Do not replace pages if another worker took over since.
            cur.execute(
                "SELECT 1 FROM case_documents WHERE case_id = %s AND doc_id = %s "
                "AND (%s::uuid IS NULL OR claim_id = %s::uuid) FOR UPDATE",
                (case_id, doc_id, claim_id, claim_id),
            )
            if cur.fetchone() is None:
                raise DocumentNotFoundError(f"Document not found: {doc_id}")
            cur.execute(
                "DELETE FROM case_document_pages WHERE case_id = %s AND doc_id = %s",
                (case_id, doc_id),
            )
            inserted: list[dict[str, Any]] = []
            for row in page_rows:
                cur.execute(
                    """
                    INSERT INTO case_document_pages (
                        doc_id, case_id, page_number, source_mode, raw_text,
                        corrected_text, ocr_confidence, is_handwritten, needs_review,
                        language, word_boxes, page_image_key
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        NULL, %s, %s, %s,
                        %s, %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        doc_id,
                        case_id,
                        row["page_number"],
                        row["source_mode"],
                        row["raw_text"],
                        row["ocr_confidence"],
                        row["is_handwritten"],
                        row["needs_review"],
                        row["language"],
                        Jsonb(row["word_boxes"]),
                        row["page_image_key"],
                    ),
                )
                inserted.append(cur.fetchone())
    return [CaseDocumentPageRecord.model_validate(r) for r in inserted]


def _run_ocr_and_store_page_image(
    repo: CaseRepository,
    case_id: str,
    doc_id: str,
    page_number: int,
    image: Image.Image,
    png_bytes: bytes,
    ocr_backend: OCRBackend,
    threshold: float,
    user_id: str | None,
) -> dict[str, Any]:
    image_key = make_page_image_key(case_id, doc_id, page_number)
    repo.files(user_id).put(image_key, png_bytes, content_type="image/png")

    result: OCRPageResult = ocr_backend.ocr_page(image, page_number=page_number)
    needs_review = bool(result.is_handwritten) or (float(result.confidence) < threshold)
    return {
        "page_number": page_number,
        "source_mode": "ocr",
        "raw_text": result.text,
        "ocr_confidence": float(result.confidence),
        "is_handwritten": bool(result.is_handwritten),
        "needs_review": needs_review,
        "language": result.language,
        "word_boxes": [b.model_dump() for b in result.word_boxes],
        "page_image_key": image_key,
    }


def extract_document_pages(
    repo: CaseRepository,
    case_id: str,
    doc_id: str,
    *,
    ocr_backend: OCRBackend | None = None,
    pre_extracted_pages: Sequence[PreExtractedPage] | None = None,
    confidence_threshold: float | None = None,
    render_dpi: int | None = None,
    min_text_chars: int | None = None,
    claim_id: str | None = None,
    user_id: str | None = None,
) -> list[CaseDocumentPageRecord]:
    """Extract page text via pdf.js/PyMuPDF text layer, routing scanned/Bijoy pages to OCR."""
    scoped_uid = user_id if user_id is not None else getattr(repo, "_user_id", None)
    doc = repo.get_document(case_id, doc_id, user_id=scoped_uid)
    if doc is None:
        raise DocumentNotFoundError(f"Document not found: {doc_id}")

    raw_bytes = repo.files(scoped_uid).get(doc.storage_key)
    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else float(os.getenv("OCR_CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE_THRESHOLD)))
    )
    dpi = (
        int(render_dpi)
        if render_dpi is not None
        else int(os.getenv("OCR_RENDER_DPI", str(DEFAULT_RENDER_DPI)))
    )
    min_chars = (
        int(min_text_chars)
        if min_text_chars is not None
        else int(os.getenv("TEXT_LAYER_MIN_CHARS", str(DEFAULT_TEXT_LAYER_MIN_CHARS)))
    )

    pre_map: dict[int, PreExtractedPage] = {
        p.page_number: p for p in (pre_extracted_pages or ())
    }
    owned_backend: PaddleOCRVLBackend | None = None
    active_backend = ocr_backend

    def _get_ocr() -> OCRBackend:
        nonlocal active_backend, owned_backend
        if active_backend is None:
            owned_backend = PaddleOCRVLBackend()
            active_backend = owned_backend
        return active_backend

    page_rows: list[dict[str, Any]] = []
    if doc.mime_type == "application/pdf":
        pdf = pymupdf.open(stream=raw_bytes, filetype="pdf")
        try:
            if pdf.needs_pass:
                raise DocumentValidationError("This PDF needs a password. Upload a copy without one.")
            for idx in range(len(pdf)):
                page_num = idx + 1
                pdf_page = pdf[idx]

                # 1. Accept browser pdf.js text layer when supplied and usable (FR-25).
                pre = pre_map.get(page_num)
                if (
                    pre is not None
                    and not pre.needs_ocr
                    and _non_ws_len(pre.text) >= min_chars
                    and not is_bijoy_ansi(pre.text)
                ):
                    page_rows.append(
                        {
                            "page_number": page_num,
                            "source_mode": "text_layer",
                            "raw_text": pre.text,
                            "ocr_confidence": None,
                            "is_handwritten": False,
                            "needs_review": False,
                            "language": _normalize_language(pre.text),
                            "word_boxes": [w.model_dump() for w in pre.word_boxes],
                            "page_image_key": None,
                        }
                    )
                    continue

                # 2. Server-side text-layer extraction via PyMuPDF (if not forced to OCR).
                if pre is None or not pre.needs_ocr:
                    extracted = pdf_page.get_text("text") or ""
                    if _non_ws_len(extracted) >= min_chars and not is_bijoy_ansi(extracted):
                        page_rows.append(
                            {
                                "page_number": page_num,
                                "source_mode": "text_layer",
                                "raw_text": extracted.replace("\x00", ""),
                                "ocr_confidence": None,
                                "is_handwritten": False,
                                "needs_review": False,
                                "language": _normalize_language(extracted),
                                "word_boxes": _extract_pymupdf_word_boxes(pdf_page),
                                "page_image_key": None,
                            }
                        )
                        continue

                # 3. Scanned, sparse, Bijoy-encoded, or needs_ocr page -> route to OCR (FR-26).
                img, png_bytes = _render_pdf_page_to_image(pdf_page, dpi=dpi)
                page_rows.append(
                    _run_ocr_and_store_page_image(
                        repo=repo,
                        case_id=case_id,
                        doc_id=doc_id,
                        page_number=page_num,
                        image=img,
                        png_bytes=png_bytes,
                        ocr_backend=_get_ocr(),
                        threshold=threshold,
                        user_id=scoped_uid,
                    )
                )
        finally:
            pdf.close()
    else:
        # Standalone JPEG/PNG upload -> single-page OCR (FR-23, FR-26).
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        png_bytes = _image_to_png_bytes(img)
        page_rows.append(
            _run_ocr_and_store_page_image(
                repo=repo,
                case_id=case_id,
                doc_id=doc_id,
                page_number=1,
                image=img,
                png_bytes=png_bytes,
                ocr_backend=_get_ocr(),
                threshold=threshold,
                user_id=scoped_uid,
            )
        )

    return _persist_pages(case_id, doc_id, page_rows, claim_id=claim_id, user_id=scoped_uid)


def list_document_pages(
    case_id: str,
    doc_id: str,
    *,
    user_id: str | None = None,
) -> list[CaseDocumentPageRecord]:
    """Return all pages for a document ordered by page_number."""
    with db_session(case_id=case_id, user_id=user_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT * FROM case_document_pages
                WHERE case_id = %s AND doc_id = %s
                ORDER BY page_number ASC
                """,
                (case_id, doc_id),
            )
            rows = cur.fetchall()
    return [CaseDocumentPageRecord.model_validate(r) for r in rows]


def save_page_correction(
    repo: CaseRepository,
    case_id: str,
    doc_id: str,
    page_number: int,
    corrected_text: str,
    *,
    corrected_by: str | None = None,
    clear_review_flag: bool = True,
    user_id: str | None = None,
) -> CaseDocumentPageRecord:
    """Save a person's correction next to the original `raw_text` and queue re-indexing (FR-28)."""
    new_lang = _normalize_language(corrected_text)
    scoped_uid = user_id if user_id is not None else getattr(repo, "_user_id", None)
    with db_session(case_id=case_id, user_id=scoped_uid) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            repo._require_case_in_tx(cur, case_id, require_open=True)
            # Reading the file again replaces its pages, so a correction has to wait for that.
            cur.execute(
                """
                UPDATE case_documents
                SET status = 'queued', work = 'index', queued_by = %s, attempts = 0,
                    heartbeat_at = NULL, claim_id = NULL, error_message = NULL, updated_at = now()
                WHERE case_id = %s AND doc_id = %s
                  AND (work = 'index' OR status IN ('done', 'needs_review'))
                """,
                (scoped_uid, case_id, doc_id),
            )
            if cur.rowcount == 0:
                raise DocumentStateError("This document is still being read. Correct it afterwards.")
            cur.execute(
                """
                UPDATE case_document_pages
                SET corrected_text = %s,
                    language = %s,
                    corrected_by = %s,
                    corrected_at = now(),
                    needs_review = CASE WHEN %s THEN FALSE ELSE needs_review END
                WHERE case_id = %s AND doc_id = %s AND page_number = %s
                RETURNING *
                """,
                (
                    corrected_text,
                    new_lang,
                    corrected_by,
                    bool(clear_review_flag),
                    case_id,
                    doc_id,
                    int(page_number),
                ),
            )
            row = cur.fetchone()
            if row is None:
                raise DocumentNotFoundError(
                    f"Page {page_number} not found for document {doc_id}"
                )
    return CaseDocumentPageRecord.model_validate(row)
