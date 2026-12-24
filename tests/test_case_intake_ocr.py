"""Milestone 3.2 verification gate: Intake, OCR routing, review, embedding & RLS retrieval.

Requirements: FR-23-FR-31, NFR-02, NFR-05, NFR-10.
"""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from backend.cases import (
    CaseCreate,
    CaseDocumentProcessor,
    CaseRepository,
    IngestionWorker,
    OCRPageResult,
    OCRWordBox,
    PreExtractedPage,
    detect_handwriting_heuristic,
    list_document_pages,
    parse_spotting_output,
    save_page_correction,
)
from backend.db.connection import admin_connection, close_pool, db_session
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.storage import LocalFileStorage
from tests.case_fixtures import create_people, remove_people

TEST_PREFIX = "test_m32_"
SENIOR = f"{TEST_PREFIX}senior"
DEMO_DIR = Path("data/demo_cases/major_sinha")
FIR_PDF = DEMO_DIR / "01_FIR_BP_Form_27_Bangla_Scanned.pdf"
SEIZURE_PDF = DEMO_DIR / "02_Seizure_Lists_and_GD_Records.pdf"
MEMO_PDF = DEMO_DIR / "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf"
CANARY_TOKEN = "JUSTITIA-LOCAL-ONLY-CANARY-9481"


def _make_png_bytes(width: int = 200, height: int = 80, color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeOCRBackend:
    def __init__(
        self,
        *,
        text_template: str = "এজাহার নম্বর ০৯ তারিখ ০৬/০৮/২০২০ লিয়াকত গুলি করিয়াছিলেন।",
        confidence: float = 0.92,
        is_handwritten: bool = False,
        fail_times: int = 0,
    ) -> None:
        self.text_template = text_template
        self.confidence = confidence
        self.is_handwritten = is_handwritten
        self.fail_times = fail_times
        self.calls: list[int] = []

    def ocr_page(self, image: Image.Image, *, page_number: int = 1) -> OCRPageResult:
        self.calls.append(page_number)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("transient GPU OCR error")
        return OCRPageResult(
            page_number=page_number,
            text=f"[p{page_number}] {self.text_template}",
            confidence=self.confidence,
            is_handwritten=self.is_handwritten,
            language="bn" if any("\u0980" <= ch <= "\u09ff" for ch in self.text_template) else "en",
            word_boxes=[
                OCRWordBox(text="এজাহার", bbox=[0.05, 0.05, 0.45, 0.15], confidence=self.confidence)
            ],
            backend_name="fake-ocr",
        )

    def unload(self) -> None:
        return None


class _FakeEmbedder:
    """Fast deterministic 1024-d unit-vector embedder (no GPU needed for CI)."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256((text or "").encode("utf-8")).digest()
        arr = np.zeros(self.dim, dtype=np.float32)
        for i in range(self.dim):
            arr[i] = float(digest[i % len(digest)]) - 127.5
        # Inject shared semantic signal for query/document test matching
        if "checkpoint" in (text or "").lower() or "seizure" in (text or "").lower():
            arr[0] += 500.0
        if "canary" in (text or "").lower() or "9481" in (text or ""):
            arr[1] += 500.0
        norm = float(np.linalg.norm(arr)) or 1.0
        return arr / norm

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float16)
        return np.stack([self._vec(t) for t in texts]).astype(np.float16)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class TestOCRHelpersUnit(unittest.TestCase):
    """Pure unit tests for PaddleOCR-VL spotting parsing and handwriting detection."""

    def test_parse_spotting_output_bangla_and_english_polygons(self) -> None:
        raw = (
            "বাংলা এজাহার<|LOC_100|><|LOC_50|><|LOC_500|><|LOC_50|><|LOC_500|><|LOC_120|><|LOC_100|><|LOC_120|>\n"
            "FIR No. 09<|LOC_100|><|LOC_200|><|LOC_400|><|LOC_200|><|LOC_400|><|LOC_260|><|LOC_100|><|LOC_260|>"
        )
        clean, boxes = parse_spotting_output(raw, 1000, 1400)
        self.assertEqual(clean, "বাংলা এজাহার\nFIR No. 09")
        self.assertNotIn("<|LOC_", clean)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0].bbox, [0.1, 0.05, 0.5, 0.12])
        self.assertEqual(len(boxes[0].polygon), 4)
        self.assertEqual(boxes[1].text, "FIR No. 09")

    def test_parse_spotting_output_plain_text_fallback(self) -> None:
        clean, boxes = parse_spotting_output("Plain OCR text<|endoftext|>", 800, 1000)
        self.assertEqual(clean, "Plain OCR text")
        self.assertEqual(boxes, [])

    def test_detect_handwriting_heuristic(self) -> None:
        blank = Image.new("RGB", (200, 100), (255, 255, 255))
        printed_boxes = [
            OCRWordBox(text=f"line{i}", bbox=[0.1, 0.1 * i, 0.8, 0.1 * i + 0.05])
            for i in range(1, 6)
        ]
        self.assertFalse(detect_handwriting_heuristic(blank, "Clean printed text", 0.91, printed_boxes))
        self.assertTrue(detect_handwriting_heuristic(blank, "[handwritten note] signed", 0.90, printed_boxes))

        # High box-height variance + low confidence triggers handwriting flag
        messy_boxes = [
            OCRWordBox(text="a", bbox=[0.1, 0.1, 0.5, 0.12]),
            OCRWordBox(text="b", bbox=[0.1, 0.2, 0.5, 0.35]),
            OCRWordBox(text="c", bbox=[0.1, 0.4, 0.5, 0.42]),
            OCRWordBox(text="d", bbox=[0.1, 0.5, 0.5, 0.72]),
        ]
        self.assertTrue(detect_handwriting_heuristic(blank, "scribble", 0.52, messy_boxes))


class TestCaseIntakeOCRAndEmbeddingDB(unittest.TestCase):
    """Live PostgreSQL integration tests for Milestone 3.2."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.storage = LocalFileStorage(self._tmpdir.name)
        self.repo = CaseRepository(storage=self.storage, user_id=SENIOR)
        self._cleanup_db()
        create_people(**{SENIOR: "senior"})

    def tearDown(self) -> None:
        self._cleanup_db()
        self._tmpdir.cleanup()

    @classmethod
    def tearDownClass(cls) -> None:
        close_pool()

    def _cleanup_db(self) -> None:
        like_pat = f"{TEST_PREFIX}%"
        with admin_connection(autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM passages WHERE case_id LIKE %s OR doc_id LIKE %s", (like_pat, like_pat))
                    cur.execute("DELETE FROM legal_documents WHERE case_id LIKE %s OR doc_id LIKE %s", (like_pat, like_pat))
                    cur.execute("DELETE FROM cases WHERE case_id LIKE %s", (like_pat,))
        remove_people(TEST_PREFIX)

    def _make_case(self, suffix: str) -> str:
        cid = f"{TEST_PREFIX}{suffix}"
        self.repo.create_case(
            CaseCreate(
                name=f"State v. Accused ({suffix})",
                thana="Teknaf Model Police Station",
                district="Cox's Bazar",
                incident_date=date(2020, 7, 31),
                charged_sections=["penal_code:302", "penal_code:34"],
                jurisdiction="BD",
            ),
            case_id=cid,
        )
        return cid

    def test_text_layer_and_scanned_pdf_routing(self) -> None:
        self.assertTrue(SEIZURE_PDF.exists(), f"Missing demo PDF: {SEIZURE_PDF}")
        self.assertTrue(FIR_PDF.exists(), f"Missing demo PDF: {FIR_PDF}")
        cid = self._make_case("routing")
        ocr = _FakeOCRBackend(confidence=0.91)
        proc = CaseDocumentProcessor(self.repo, ocr_backend=ocr, embedder=_FakeEmbedder())

        d_seizure = self.repo.register_document(
            cid, SEIZURE_PDF.name, SEIZURE_PDF.read_bytes(), doc_type="seizure_list", doc_id=f"{TEST_PREFIX}seizure"
        )
        done_seizure = proc.process_document(cid, d_seizure.doc_id)
        self.assertEqual(done_seizure.status, "done")
        self.assertEqual(done_seizure.page_count, 2)
        self.assertEqual(ocr.calls, [], "Text-layer PDF must not invoke OCR")

        d_fir = self.repo.register_document(
            cid, FIR_PDF.name, FIR_PDF.read_bytes(), doc_type="fir", doc_id=f"{TEST_PREFIX}fir"
        )
        done_fir = proc.process_document(cid, d_fir.doc_id)
        self.assertEqual(done_fir.status, "done")
        self.assertEqual(done_fir.page_count, 2)
        self.assertEqual(ocr.calls, [1, 2], "Both 0-text scanned FIR pages must route to OCR")
        self.assertAlmostEqual(done_fir.ocr_avg_confidence, 0.91, places=3)

        pages = list_document_pages(cid, d_fir.doc_id, user_id=SENIOR)
        self.assertEqual(len(pages), 2)
        for p in pages:
            self.assertEqual(p.source_mode, "ocr")
            self.assertEqual(p.language, "bn")
            self.assertIsNotNone(p.page_image_key)
            self.assertTrue(self.storage.exists(p.page_image_key))

    def test_pre_extracted_pdfjs_payload_routing(self) -> None:
        cid = self._make_case("pdfjs")
        ocr = _FakeOCRBackend(confidence=0.90)
        proc = CaseDocumentProcessor(self.repo, ocr_backend=ocr, embedder=_FakeEmbedder())

        d_fir = self.repo.register_document(
            cid, FIR_PDF.name, FIR_PDF.read_bytes(), doc_type="fir", doc_id=f"{TEST_PREFIX}pdfjs_fir"
        )
        pre = [
            PreExtractedPage(
                page_number=1,
                text="This page text was extracted directly by pdf.js in the browser with enough characters.",
                needs_ocr=False,
            ),
            PreExtractedPage(page_number=2, text="", needs_ocr=True),
        ]
        done = proc.process_document(cid, d_fir.doc_id, pre_extracted_pages=pre)
        self.assertEqual(done.status, "done")
        self.assertEqual(ocr.calls, [2], "Only page 2 marked needs_ocr=True should invoke OCR")

        pages = list_document_pages(cid, d_fir.doc_id, user_id=SENIOR)
        self.assertEqual(pages[0].source_mode, "text_layer")
        self.assertEqual(pages[1].source_mode, "ocr")

    def test_low_confidence_handwriting_review_and_correction_reindex(self) -> None:
        cid = self._make_case("review")
        ocr = _FakeOCRBackend(
            text_template="rough ocr text",
            confidence=0.52,
            is_handwritten=True,
        )
        proc = CaseDocumentProcessor(
            self.repo,
            ocr_backend=ocr,
            embedder=_FakeEmbedder(),
            confidence_threshold=0.75,
        )
        doc = self.repo.register_document(
            cid, "handwritten_note.png", _make_png_bytes(), doc_type="gd_record", doc_id=f"{TEST_PREFIX}hw"
        )
        res = proc.process_document(cid, doc.doc_id)
        self.assertEqual(res.status, "needs_review")
        self.assertTrue(res.has_handwriting)

        corrected_str = "GD Entry 1088 is blank in the Teknaf Police Station register."
        page = save_page_correction(
            self.repo,
            cid,
            doc.doc_id,
            1,
            corrected_str,
            corrected_by=SENIOR,
            clear_review_flag=True,
        )
        updated_doc = proc.reindex_document(cid, doc.doc_id)
        self.assertIn("rough ocr text", page.raw_text)
        self.assertEqual(page.corrected_text, corrected_str)
        self.assertEqual(page.effective_text, corrected_str)
        self.assertFalse(page.needs_review)
        self.assertEqual(updated_doc.status, "done")

        with db_session(case_id=cid, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT text FROM passages WHERE doc_id = %s", (doc.doc_id,))
                rows = cur.fetchall()
        self.assertTrue(rows)
        self.assertIn("GD Entry 1088", rows[0][0])

    def test_failure_retry_and_worker_queue(self) -> None:
        cid = self._make_case("retry")
        ocr = _FakeOCRBackend(confidence=0.88, fail_times=1)
        worker = IngestionWorker(self.storage, ocr_backend=ocr, embedder=_FakeEmbedder())
        doc = self.repo.register_document(
            cid, "scan.png", _make_png_bytes(), doc_type="seizure_list", doc_id=f"{TEST_PREFIX}retry_doc"
        )

        self.assertTrue(worker.run_once())
        failed = self.repo.get_document(cid, doc.doc_id)
        self.assertEqual(failed.status, "failed")
        self.assertIn("RuntimeError", failed.error_message or "")
        self.assertFalse(worker.run_once(), "A failed document waits for a person")

        self.repo.retry_document(cid, doc.doc_id)
        self.assertTrue(worker.run_once())
        retried = self.repo.get_document(cid, doc.doc_id)
        self.assertEqual(retried.status, "done")
        self.assertIsNone(retried.error_message)

    def test_hybrid_retriever_enforces_local_only_and_case_rls(self) -> None:
        self.assertTrue(SEIZURE_PDF.exists())
        self.assertTrue(MEMO_PDF.exists())
        case_a = self._make_case("rls_A")
        case_b = self._make_case("rls_B")
        embedder = _FakeEmbedder()
        proc = CaseDocumentProcessor(self.repo, ocr_backend=_FakeOCRBackend(), embedder=embedder)

        d_seizure = self.repo.register_document(
            case_a, SEIZURE_PDF.name, SEIZURE_PDF.read_bytes(), doc_type="seizure_list", doc_id=f"{TEST_PREFIX}a_seiz"
        )
        d_memo = self.repo.register_document(
            case_a,
            MEMO_PDF.name,
            MEMO_PDF.read_bytes(),
            doc_type="memo",
            local_only=True,
            doc_id=f"{TEST_PREFIX}a_memo",
        )
        self.assertEqual(proc.process_document(case_a, d_seizure.doc_id).status, "done")
        self.assertEqual(proc.process_document(case_a, d_memo.doc_id).status, "done")

        retriever = HybridRetriever(embedder=embedder)

        # Case A retrieves its non-local seizure list passage
        res_a = retriever.search(
            "Seizure List GD checkpoint",
            case_id=case_a,
                user_id=SENIOR,
            filters={"source_type": "case_doc"},
            top_k=10,
        )
        a_doc_ids = {r["doc_id"] for r in res_a["results"]}
        self.assertIn(d_seizure.doc_id, a_doc_ids)
        self.assertNotIn(d_memo.doc_id, a_doc_ids)

        # Case A MUST get 0 hits for local_only canary across all channels (FR-29)
        res_canary = retriever.search(
            CANARY_TOKEN,
            case_id=case_a,
                user_id=SENIOR,
            filters={"source_type": "case_doc"},
            top_k=10,
        )
        canary_hits = [
            r for r in res_canary["results"]
            if r["doc_id"] == d_memo.doc_id or CANARY_TOKEN in (r.get("text") or "")
        ]
        self.assertEqual(canary_hits, [])

        # Case B MUST get 0 hits from Case A (NFR-02)
        res_b = retriever.search(
            "Seizure List GD checkpoint",
            case_id=case_b,
                user_id=SENIOR,
            filters={"source_type": "case_doc"},
            top_k=10,
        )
        b_doc_ids = {r["doc_id"] for r in res_b["results"]}
        self.assertNotIn(d_seizure.doc_id, b_doc_ids)
        self.assertNotIn(d_memo.doc_id, b_doc_ids)


if __name__ == "__main__":
    unittest.main()
