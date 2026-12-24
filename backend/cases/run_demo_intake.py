"""Live GPU smoke runner for Milestone 3.2 on the 8 Major Sinha demo PDFs.

Ingests:
  - 01_FIR_BP_Form_27_Bangla_Scanned.pdf via real GPU PaddleOCR-VL 1.6
  - 02..07 via PDF text-layer extraction
  - 08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf with local_only=True
Unloads OCR before loading GPU BGE-M3 embedder to stay comfortably within 8 GB VRAM.
Prints metadata-only counts, languages, OCR confidences, and timings (NFR-05).

Usage:
    python -m backend.cases.run_demo_intake --user-id USER_ID
    python -m backend.cases.run_demo_intake --user-id USER_ID --keep
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import date
from pathlib import Path

from backend.cases import (
    CaseCreate,
    CaseDocumentProcessor,
    CaseRepository,
    PaddleOCRVLBackend,
    list_document_pages,
)
from backend.db.connection import close_pool
from backend.rag.embedding.bge_m3 import BGEM3Embedder
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.storage import LocalFileStorage

DEMO_DIR = Path("data/demo_cases/major_sinha")
CANARY_TOKEN = "JUSTITIA-LOCAL-ONLY-CANARY-9481"

DEMO_FILES: list[tuple[str, str, bool]] = [
    ("01_FIR_BP_Form_27_Bangla_Scanned.pdf", "fir", False),
    ("02_Seizure_Lists_and_GD_Records.pdf", "seizure_list", False),
    ("03_Witness_Statements_s161_CrPC.pdf", "s161_statement", False),
    ("04_Confessional_Statements_s164_CrPC.pdf", "s164_statement", False),
    ("05_Post_Mortem_and_Inquest_Report.pdf", "post_mortem_report", False),
    ("06_Charge_Sheet_BP_Form_39.pdf", "charge_sheet", False),
    ("07_Defence_Counter_Claims_and_s342_Submissions.pdf", "defence_submission", False),
    ("08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf", "memo", True),
]


class _DeferredEmbedder:
    """No-op placeholder so OCR completes on GPU before BGE-M3 is loaded."""

    def encode(self, texts):
        del texts
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Live GPU smoke test for Milestone 3.2.")
    parser.add_argument("--keep", action="store_true", help="Keep demo case in Postgres after run.")
    parser.add_argument("--user-id", required=True, help="An active Senior Advocate, who will own the demo case.")
    parser.add_argument("--case-id", type=str, default="demo_m32_major_sinha", help="Target case_id.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    case_id = args.case_id
    tmpdir = tempfile.TemporaryDirectory() if not args.keep else None
    storage = LocalFileStorage(tmpdir.name) if tmpdir is not None else LocalFileStorage()
    repo = CaseRepository(storage=storage, user_id=args.user_id)

    try:
        # Clean up any leftover case with the same ID if non-keep run.
        existing = repo.get_case(case_id)
        if existing is not None:
            repo.delete_case(case_id, confirm_name=existing.name)

        case_name = "State v. Md. Liaqat Ali & Others (Major Sinha Smoke)"
        repo.create_case(
            CaseCreate(
                name=case_name,
                thana="Teknaf Model Police Station",
                district="Cox's Bazar",
                court="District & Sessions Judge Court, Cox's Bazar",
                case_numbers=["PS Case No. 09/2020", "G.R. 703/2020", "S.T. 493/2021"],
                incident_date=date(2020, 7, 31),
                fir_date=date(2020, 8, 6),
                charge_sheet_date=date(2020, 12, 13),
                charge_framed_date=date(2021, 6, 27),
                charged_sections=[
                    "penal_code:302",
                    "penal_code:201",
                    "penal_code:109",
                    "penal_code:114",
                    "penal_code:120B",
                    "penal_code:34",
                ],
                jurisdiction="BD",
            ),
            case_id=case_id,
        )

        # Stage 1: OCR + text-layer extraction (only PaddleOCR-VL on GPU).
        ocr_backend = PaddleOCRVLBackend()
        ocr_proc = CaseDocumentProcessor(repo, ocr_backend=ocr_backend, embedder=_DeferredEmbedder())

        registered: list[tuple[str, str, bool]] = []
        summary_rows: list[dict[str, object]] = []
        try:
            for fname, doc_type, local_only in DEMO_FILES:
                fpath = DEMO_DIR / fname
                if not fpath.exists():
                    raise FileNotFoundError(f"Missing demo file: {fpath}")
                doc = repo.register_document(
                    case_id,
                    fname,
                    fpath.read_bytes(),
                    doc_type=doc_type,
                    local_only=local_only,
                )
                registered.append((doc.doc_id, fname, local_only))
                t0 = time.perf_counter()
                print(f"[demo] processing {fname} (local_only={local_only})...", flush=True)
                processed = ocr_proc.process_document(case_id, doc.doc_id)
                pages = list_document_pages(case_id, doc.doc_id, user_id=args.user_id)
                elapsed_doc = round(time.perf_counter() - t0, 2)
                char_counts = [len(p.effective_text) for p in pages]
                bn_char_counts = [
                    sum(1 for ch in p.effective_text if "\u0980" <= ch <= "\u09ff")
                    for p in pages
                ]
                print(
                    f"[demo] done {fname}: status={processed.status} pages={len(pages)} "
                    f"modes={[p.source_mode for p in pages]} chars={char_counts} "
                    f"bn_chars={bn_char_counts} elapsed={elapsed_doc:.2f}s",
                    flush=True,
                )
                summary_rows.append(
                    {
                        "doc_id": doc.doc_id,
                        "filename": fname,
                        "doc_type": doc_type,
                        "local_only": local_only,
                        "status": processed.status,
                        "pages": len(pages),
                        "source_modes": [p.source_mode for p in pages],
                        "languages": [p.language for p in pages],
                        "ocr_avg_confidence": processed.ocr_avg_confidence,
                        "has_handwriting": processed.has_handwriting,
                        "needs_review_pages": sum(1 for p in pages if p.needs_review),
                        "char_counts": char_counts,
                        "bn_char_counts": bn_char_counts,
                        "extract_sec": elapsed_doc,
                    }
                )
        finally:
            ocr_backend.unload()

        # Stage 2: Load BGE-M3 on GPU after OCR model is unloaded, then index all docs.
        from backend.cases.chunker import index_case_document

        embedder = BGEM3Embedder()
        total_passages = 0
        try:
            for (doc_id, _fname, _local), row in zip(registered, summary_rows):
                idx_res = index_case_document(repo, case_id, doc_id, embedder=embedder)
                row["passages"] = idx_res["passages"]
                row["index_ms"] = idx_res["elapsed_ms"]
                total_passages += int(idx_res["passages"])

            # Stage 3: HybridRetriever verification (positive hit + canary 0-hit check).
            retriever = HybridRetriever(embedder=embedder)
            witness_res = retriever.search(
                "Sinha shooting checkpoint Pradeep seizure list",
                case_id=case_id,
                user_id=args.user_id,
                filters={"source_type": "case_doc"},
                top_k=5,
            )
            canary_res = retriever.search(
                CANARY_TOKEN,
                case_id=case_id,
                user_id=args.user_id,
                filters={"source_type": "case_doc"},
                top_k=10,
            )
            canary_hits = sum(
                1
                for r in canary_res["results"]
                if CANARY_TOKEN in (r.get("text") or "") or r.get("doc_id") == registered[-1][0]
            )
            fir_hits = retriever.search(
                "এজাহার সিনহা গুলি",
                case_id=case_id,
                user_id=args.user_id,
                filters={"source_type": "case_doc"},
                top_k=5,
            )
            fir_matched = any(r["doc_id"] == registered[0][0] for r in fir_hits["results"])
        finally:
            embedder.unload()

        report = {
            "case_id": case_id,
            "total_docs": len(summary_rows),
            "total_passages": total_passages,
            "witness_top_doc_ids": [r["doc_id"] for r in witness_res["results"]],
            "fir_bn_matched": fir_matched,
            "canary_local_only_hits": canary_hits,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
            "documents": summary_rows,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))

        if canary_hits != 0:
            raise RuntimeError(f"SECURITY FAILURE: local_only canary leaked ({canary_hits} hits)!")
    finally:
        if not args.keep:
            existing = repo.get_case(case_id)
            if existing is not None:
                repo.delete_case(case_id, confirm_name=existing.name)
        if tmpdir is not None:
            tmpdir.cleanup()
        close_pool()


if __name__ == "__main__":
    main()
