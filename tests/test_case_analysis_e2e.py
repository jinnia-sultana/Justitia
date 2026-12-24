"""Milestone 3.5 & Phase 3 end-to-end verification gate on the Major Sinha 8-PDF pack.

Requirements: FR-38-FR-41, FR-30, FR-21, FR-29, NFR-02, NFR-05, NFR-08, NFR-17.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from backend.cases import (
    AdvocateCorrectionCreate,
    AdvocateCorrectionRepository,
    CaseAnalyzer,
    CaseClosedError,
    CaseCreate,
    CaseDocumentProcessor,
    CaseExtractor,
    CaseRepository,
    OCRPageResult,
    build_case_summary,
    list_extraction_snapshots,
)
from backend.db.connection import admin_connection, close_pool, db_session
from backend.rag.grounding.citation_verifier import detect_verdict_or_probability_language
from backend.rag.grounding.rag_qa import LLMResponse
from backend.storage import LocalFileStorage
from tests.case_fixtures import create_people, remove_people

TEST_PREFIX = "test_m35_"
SENIOR = f"{TEST_PREFIX}senior"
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


class _FakeEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float16)
        rows = []
        for t in texts:
            digest = hashlib.sha256((t or "").encode("utf-8")).digest()
            arr = np.array([float(digest[i % len(digest)]) - 127.5 for i in range(self.dim)], dtype=np.float32)
            norm = float(np.linalg.norm(arr)) or 1.0
            rows.append(arr / norm)
        return np.stack(rows).astype(np.float16)


class _FakeFIROCR:
    def ocr_page(self, image: Image.Image, *, page_number: int = 1) -> OCRPageResult:
        del image
        if page_number == 1:
            txt = (
                "এজাহার BP Form-27। ৩১ জুলাই ২০২০ তারিখ রাত আনুমানিক ২১:২৫ ঘটিকায় "
                "ইন্সপেক্টর মোঃ লিয়াকত আলী মৃত্যু নিশ্চিত করার জন্য অতিরিক্ত একটি গুলি করেন।"
            )
        else:
            txt = "এজাহারের ২য় পৃষ্ঠা। ওসি প্রদীপ কুমার দাশ ও শামলাপুর চেকপোস্টের ঘটনা।"
        return OCRPageResult(
            page_number=page_number,
            text=txt,
            confidence=0.90,
            is_handwritten=False,
            language="bn",
            word_boxes=[],
            backend_name="fake-fir-ocr",
        )

    def unload(self) -> None:
        return None


class _ScriptedLLM:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.prompts: list[str] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        self.prompts.append(user_prompt)
        return self.handler(user_prompt)


class TestCaseAnalysisE2E(unittest.TestCase):
    """End-to-end Milestone 3.5 verification on all 8 Major Sinha demo PDFs."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.storage = LocalFileStorage(self._tmpdir.name)
        self.repo = CaseRepository(storage=self.storage, user_id=SENIOR)
        self.corr_repo = AdvocateCorrectionRepository(user_id=SENIOR)
        self.processor = CaseDocumentProcessor(
            self.repo,
            ocr_backend=_FakeFIROCR(),
            embedder=_FakeEmbedder(),
        )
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

    def _create_major_sinha_case(self, case_id: str) -> dict[str, str]:
        self.repo.create_case(
            CaseCreate(
                name="State v. Md. Liaqat Ali & Others (Major Sinha E2E)",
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
                owner_user_id=SENIOR,
            ),
            case_id=case_id,
        )
        doc_ids: dict[str, str] = {}
        for fname, doc_type, local_only in DEMO_FILES:
            fpath = DEMO_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing demo PDF: {fpath}")
            doc = self.repo.register_document(
                case_id,
                fname,
                fpath.read_bytes(),
                doc_type=doc_type,
                local_only=local_only,
                doc_id=f"{TEST_PREFIX}{doc_type}_{'lo' if local_only else 'ok'}",
            )
            processed = self.processor.process_document(case_id, doc.doc_id)
            self.assertEqual(processed.status, "done")
            doc_ids[doc_type] = doc.doc_id
        return doc_ids

    @staticmethod
    def _parse_prompt_attrs(prompt: str) -> tuple[str, str, str]:
        def _attr(name: str) -> str:
            marker = f'{name}="'
            s = prompt.index(marker) + len(marker)
            return prompt[s : prompt.index('"', s)]

        ts = prompt.index("<text>\n") + len("<text>\n")
        te = prompt.index("\n</text>")
        return _attr("passage_id"), _attr("doc_type"), prompt[ts:te]

    def test_full_major_sinha_e2e_summary_gaps_flags_corrections_rls_and_delete(self) -> None:
        case_a = f"{TEST_PREFIX}sinha_a"
        case_b = f"{TEST_PREFIX}sinha_b"
        doc_ids = self._create_major_sinha_case(case_a)
        self.repo.create_case(CaseCreate(name="Unrelated Case B"), case_id=case_b)

        def _extract_handler(prompt: str) -> LLMResponse:
            pid, doc_type, text = self._parse_prompt_attrs(prompt)
            q_head = text[:32].strip().splitlines()[0]
            payload: dict = {
                "persons": [],
                "events": [],
                "claims": [],
                "evidence_items": [],
                "legal_refs": [],
            }
            if doc_type == "fir" and pid.endswith("p0001:c0000"):
                payload["persons"].append(
                    {"name": "Inspector Md. Liaqat Ali", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_head}
                )
                payload["events"].append(
                    {
                        "label": "Shooting at Shamlapur checkpoint",
                        "event_type": "shooting",
                        "date_raw": "31 July 2020",
                        "date_normalized": "2020-07-31",
                        "date_precision": "exact",
                        "actors": ["Inspector Md. Liaqat Ali"],
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
                payload["claims"].append(
                    {
                        "speaker_name": "FIR Informant",
                        "about_event_label": "Shooting at Shamlapur checkpoint",
                        "claim_text": "Liaqat fired one additional round to confirm death of Sinha.",
                        "polarity": "affirms",
                        "basis": "direct",
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
            elif doc_type == "s161_statement" and pid.endswith("p0001:c0000"):
                payload["persons"].extend(
                    [
                        {"name": "Shahedul Islam Sifat", "aliases": ["PW-2"], "role": "witness", "party_side": "prosecution", "passage_id": pid, "quote": q_head},
                        {"name": "OC Pradeep", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_head},
                    ]
                )
                payload["events"].append(
                    {
                        "label": "Prior threat warning against Sinha",
                        "event_type": "threat",
                        "date_raw": "mid-July 2020",
                        "date_normalized": "2020-07-15",
                        "date_precision": "exact",
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
                payload["claims"].extend(
                    [
                        {
                            "speaker_name": "PW-2",
                            "about_event_label": "Shooting at Shamlapur checkpoint",
                            "claim_text": "Sinha was still alive begging for water when OC Pradeep arrived.",
                            "polarity": "affirms",
                            "basis": "direct",
                            "passage_id": pid,
                            "quote": q_head,
                        },
                        {
                            "speaker_name": "PW-2",
                            "about_event_label": "Narcotics seizure",
                            "claim_text": "Yaba tablets were planted from Noah microbus.",
                            "polarity": "affirms",
                            "basis": "direct",
                            "passage_id": pid,
                            "quote": q_head,
                        },
                    ]
                )
            elif doc_type == "seizure_list" and pid.endswith("p0001:c0000"):
                payload["claims"].append(
                    {
                        "speaker_name": "Seizing Officer",
                        "about_event_label": "Narcotics seizure",
                        "claim_text": "Yaba tablets were recovered from car driven by Sinha.",
                        "polarity": "affirms",
                        "basis": "direct",
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
                payload["evidence_items"].append(
                    {
                        "name": "CID Ballistic & Firearms Report",
                        "evidence_type": "forensic_report",
                        "is_referenced_only": True,
                        "reference_identifier": "CID/Ballistics/Cox-2020/412",
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
            elif doc_type == "charge_sheet" and pid.endswith("p0001:c0000"):
                payload["persons"].append(
                    {"name": "Shahjahan Ali", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_head}
                )
                payload["legal_refs"].append(
                    {"raw_ref": "Section 302 of the Penal Code", "act_name": "Penal Code", "section": "302", "passage_id": pid, "quote": q_head}
                )
            elif doc_type == "s164_statement" and pid.endswith("p0001:c0000"):
                payload["claims"].append(
                    {
                        "speaker_name": "SI Nandadulal",
                        "about_event_label": "Confessional statement",
                        "claim_text": "The s.164 statement was retracted under s.342 CrPC.",
                        "polarity": "affirms",
                        "basis": "direct",
                        "passage_id": pid,
                        "quote": q_head,
                    }
                )
            return LLMResponse(content=json.dumps(payload), total_tokens=90, model="mock")

        llm = _ScriptedLLM(_extract_handler)
        ext_summary = CaseExtractor(user_id=SENIOR, llm_client=llm).extract_case(case_a)
        self.assertEqual(ext_summary.status, "completed")
        self.assertGreaterEqual(ext_summary.skipped_local_only, 1)

        analyzer = CaseAnalyzer(user_id=SENIOR)
        summary = analyzer.run_analysis(case_a)

        # 1. Zero canary leak anywhere (FR-29)
        for p in llm.prompts:
            self.assertNotIn(CANARY_TOKEN, p)
        self.assertNotIn(CANARY_TOKEN, json.dumps(list_extraction_snapshots(case_a, user_id=SENIOR), default=str))
        self.assertNotIn(CANARY_TOKEN, json.dumps(summary, default=str))
        self.assertEqual(summary["stats"]["local_only_docs_excluded"], 1)

        # 2. Procedural flags (FR-40) + NFR-08 neutrality
        flag_types = {f["flag_type"] for f in summary["procedural_flags"]}
        self.assertIn("fir_delay", flag_types)
        self.assertIn("gd_register_anomaly", flag_types)
        self.assertIn("crpc_103_seizure_defect", flag_types)
        self.assertIn("retracted_s164_confession", flag_types)
        self.assertIn("charge_sheet_delay", flag_types)
        fir_flag = next(f for f in summary["procedural_flags"] if f["flag_type"] == "fir_delay")
        self.assertEqual(fir_flag["metric_data"]["delay_days"], 6)
        for f in summary["procedural_flags"]:
            self.assertEqual(detect_verdict_or_probability_language(f["title"]), [])
            self.assertEqual(detect_verdict_or_probability_language(f["description"]), [])

        # 3. Side-by-side contradictions (FR-37/FR-38)
        self.assertGreaterEqual(len(summary["contradictions"]), 2)
        for c in summary["contradictions"]:
            self.assertTrue(c["claim_a"]["quote"])
            self.assertTrue(c["claim_b"]["quote"])
            self.assertTrue(c["claim_a"]["citation_display"])
            self.assertTrue(c["claim_b"]["citation_display"])

        # 4. Gaps (FR-39): unuploaded docs + peripheral accused element gap
        missing_titles = " ".join(g["title"].lower() for g in summary["gaps"]["missing_documents"])
        self.assertIn("ballistic", missing_titles)
        self.assertIn("interrogation", missing_titles)
        elem_titles = " ".join(g["title"].lower() for g in summary["gaps"]["legal_element_gaps"])
        self.assertIn("shahjahan", elem_titles)
        for g in summary["gaps"]["missing_documents"] + summary["gaps"]["legal_element_gaps"]:
            self.assertEqual(detect_verdict_or_probability_language(g["title"]), [])
            self.assertEqual(detect_verdict_or_probability_language(g["description"]), [])

        # 5. Timeline preserves exact order + uncertain date (FR-34/FR-38)
        threat_events = [e for e in summary["timeline"] if e.get("event_type") == "threat"]
        self.assertEqual(len(threat_events), 1)
        self.assertIsNone(threat_events[0]["date_normalized"])
        self.assertTrue(threat_events[0]["is_date_uncertain"])
        self.assertEqual(threat_events[0]["date_precision"], "approximate")

        # 6. Advocate corrections kept separate & preserved across rebuilds (FR-41)
        target_claim = summary["claims"][0]
        corr = self.corr_repo.add_correction(
            case_a,
            AdvocateCorrectionCreate(
                target_type="claim",
                target_id=target_claim["claim_id"],
                action="status_override",
                payload={"claim_status": "admitted"},
                note="Confirmed by counsel notes.",
                created_by=SENIOR,
            ),
        )
        summary_rebuilt = analyzer.run_analysis(case_a)
        overlaid_claim = next(c for c in summary_rebuilt["claims"] if c["claim_id"] == target_claim["claim_id"])
        self.assertEqual(overlaid_claim["source"], "system")
        self.assertTrue(overlaid_claim["has_advocate_correction"])
        self.assertEqual(overlaid_claim["effective_overrides"], {"claim_status": "admitted"})
        self.assertNotEqual(overlaid_claim["claim_status"], "admitted")  # System row untouched!
        self.assertEqual(len(summary_rebuilt["advocate_corrections"]), 1)

        # Closed case blocks corrections (FR-21)
        self.repo.close_case(case_a)
        with self.assertRaises(CaseClosedError):
            self.corr_repo.add_correction(
                case_a,
                AdvocateCorrectionCreate(target_type="claim", target_id=target_claim["claim_id"], action="dismiss"),
            )
        self.repo.reopen_case(case_a)
        reverted = self.corr_repo.revert_correction(case_a, corr.correction_id)
        self.assertIsNotNone(reverted.reverted_at)
        self.assertEqual(len(build_case_summary(case_a)["advocate_corrections"]), 0)

        # 7. Delete s.164 doc + re-analyze removes its derived claims (FR-30)
        self.assertTrue(self.repo.delete_document(case_a, doc_ids["s164_statement"]))
        summary_after_del = analyzer.run_analysis(case_a)
        self.assertFalse(
            any(c["doc_id"] == doc_ids["s164_statement"] for c in summary_after_del["claims"])
        )

        # 8. Forced RLS isolation on gaps, flags, corrections & summary (NFR-02)
        summary_b = build_case_summary(case_b)
        self.assertEqual(summary_b["stats"]["persons"], 0)
        self.assertEqual(summary_b["stats"]["claims"], 0)
        self.assertEqual(summary_b["stats"]["procedural_flags"], 0)
        self.assertEqual(summary_b["stats"]["missing_documents"], 0)
        with db_session(case_id=case_b, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                for tbl in ("case_gaps", "case_procedural_flags", "advocate_corrections"):
                    cur.execute(f"SELECT COUNT(*) FROM {tbl} WHERE case_id = %s", (case_a,))
                    self.assertEqual(cur.fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
