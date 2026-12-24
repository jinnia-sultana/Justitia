"""Milestone 3.3 verification gate: per-passage LLM extraction, quote/date verification, RLS & resume.

Requirements: FR-32-FR-34, FR-56-FR-57, FR-71, FR-73, NFR-01, NFR-05-NFR-07, NFR-11, NFR-12, NFR-20.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import psycopg

from backend.cases import (
    CaseCreate,
    CaseDocumentProcessor,
    CaseExtractor,
    CaseRepository,
    list_case_extractions,
    list_extraction_snapshots,
    sanitize_event_date,
    verify_passage_extraction,
)
from backend.db.connection import admin_connection, close_pool, db_session
from backend.rag.grounding.rag_qa import LLMResponse
from backend.storage import LocalFileStorage
from tests.case_fixtures import create_people, remove_people

TEST_PREFIX = "test_m33_"
SENIOR = f"{TEST_PREFIX}senior"
DEMO_DIR = Path("data/demo_cases/major_sinha")
SEIZURE_PDF = DEMO_DIR / "02_Seizure_Lists_and_GD_Records.pdf"
MEMO_PDF = DEMO_DIR / "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf"
CANARY_TOKEN = "JUSTITIA-LOCAL-ONLY-CANARY-9481"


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


class _ScriptedLLMClient:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.prompts: list[str] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        self.prompts.append(user_prompt)
        return self.handler(len(self.prompts) - 1, user_prompt)


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())


class TestExtractionVerifierUnit(unittest.TestCase):
    """Pure unit tests (no database or LLM network calls)."""

    def test_sanitize_event_date_preserves_uncertainty(self) -> None:
        for raw, guess, prec, exp_norm, exp_prec in [
            ("31 July 2020", "2020-07-31", "exact", "2020-07-31", "exact"),
            ("mid-July 2020", "2020-07-15", "exact", None, "approximate"),
            ("around 21:25 on unknown date", "2020-07-31", "exact", None, "uncertain"),
            ("5-6 August 2020", "2020-08-05", "exact", None, "range"),
            ("July 2020", "2020-07-01", "exact", None, "approximate"),
            ("2020", "2020-01-01", "exact", None, "approximate"),
            ("জুলাই মাসের মাঝামাঝি", "2020-07-15", "exact", None, "approximate"),
            ("unknown", "2020-01-01", "exact", None, "uncertain"),
            ("31 July 2020", "2020-02-30", "exact", None, "uncertain"),
            ("31 July 2020", "2020-07-31", "approximate", None, "approximate"),
            (None, "2020-07-31", "exact", None, "uncertain"),
        ]:
            norm, out_prec = sanitize_event_date(raw, guess, prec)
            self.assertEqual((norm, out_prec), (exp_norm, exp_prec), f"Failed for raw={raw!r}")

    def test_verify_passage_extraction_quotes_and_rejections(self) -> None:
        passage = {
            "passage_id": "doc1:p0001:c0000",
            "doc_id": "doc1",
            "source_type": "case_doc",
            "char_start": 100,
            "citation_display": "s.161 Statement (witness.pdf), p. 1, para. 1",
            "citation_meta": {"page_number": 1},
            "text": (
                "PW-2 Shahedul Islam Sifat stated that in mid-July 2020 OC Pradeep threatened "
                "Major Sinha. He was charged under Section 302 of the Penal Code.\n"
                "Reference was made to CID Ballistic Report No. 412."
            ),
        }
        payload = {
            "persons": [
                {
                    "name": "Shahedul Islam Sifat",
                    "aliases": ["PW-2"],
                    "role": "witness",
                    "party_side": "prosecution",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "PW-2 Shahedul Islam Sifat",
                    "citation_display": "FAKE MODEL CITATION",
                },
                {
                    "name": "Hallucinated Person",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "This sentence does not exist in passage",
                },
                {
                    "name": "Wrong Passage",
                    "passage_id": "other_passage",
                    "quote": "OC Pradeep",
                },
            ],
            "events": [
                {
                    "label": "Threat against Major Sinha",
                    "date_raw": "mid-July 2020",
                    "date_normalized": "2020-07-15",
                    "date_precision": "exact",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "in mid-July 2020 OC Pradeep threatened   Major Sinha.",
                }
            ],
            "claims": [
                {
                    "speaker_name": "Shahedul Islam Sifat",
                    "claim_text": "OC Pradeep threatened Major Sinha.",
                    "polarity": "affirms",
                    "basis": "direct",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "OC Pradeep threatened Major Sinha.",
                }
            ],
            "evidence_items": [
                {
                    "name": "CID Ballistic Report No. 412",
                    "evidence_type": "forensic_report",
                    "is_referenced_only": True,
                    "reference_identifier": "CID Ballistic Report No. 412",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "CID Ballistic Report No. 412",
                }
            ],
            "legal_refs": [
                {
                    "raw_ref": "Section 302 of the Penal Code",
                    "act_name": "Penal Code",
                    "section": "302",
                    "passage_id": "doc1:p0001:c0000",
                    "quote": "Section 302 of the Penal Code",
                }
            ],
        }

        res = verify_passage_extraction(payload, passage, case_id="case_x")
        self.assertEqual(res.items_submitted, 7)
        self.assertEqual(res.items_verified, 5)
        self.assertEqual(res.items_rejected, 2)
        self.assertEqual(res.persons[0].citation_display, "s.161 Statement (witness.pdf), p. 1, para. 1")
        self.assertEqual(res.persons[0].quote_char_start, 100)
        self.assertEqual(res.events[0].match_mode, "whitespace_normalized")
        self.assertIsNone(res.events[0].date_normalized)
        self.assertEqual(res.events[0].date_precision, "approximate")
        self.assertEqual(res.claims[0].polarity, "affirms")
        self.assertEqual(res.claims[0].basis, "direct")
        self.assertEqual(res.evidence_items[0].is_referenced_only, True)
        self.assertEqual(res.legal_refs[0].canonical_section_key, "penal_code:302")
        reasons = {r.rejection_reason for r in res.rejected_items}
        self.assertEqual(reasons, {"quote_not_found", "passage_id_not_in_context"})


class TestCaseExtractionDB(unittest.TestCase):
    """Live PostgreSQL integration tests for Milestone 3.3."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.storage = LocalFileStorage(self._tmpdir.name)
        self.repo = CaseRepository(storage=self.storage, user_id=SENIOR)
        self.embedder = _FakeEmbedder()
        self.processor = CaseDocumentProcessor(self.repo, embedder=self.embedder)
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

    def _make_case_with_seizure(self, suffix: str, *, include_memo: bool = False) -> tuple[str, str, str | None]:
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
        d_seiz = self.repo.register_document(
            cid, SEIZURE_PDF.name, SEIZURE_PDF.read_bytes(), doc_type="seizure_list", doc_id=f"{TEST_PREFIX}{suffix}_seiz"
        )
        self.processor.process_document(cid, d_seiz.doc_id)

        memo_id = None
        if include_memo:
            d_memo = self.repo.register_document(
                cid,
                MEMO_PDF.name,
                MEMO_PDF.read_bytes(),
                doc_type="memo",
                local_only=True,
                doc_id=f"{TEST_PREFIX}{suffix}_memo",
            )
            self.processor.process_document(cid, d_memo.doc_id)
            memo_id = d_memo.doc_id
        return cid, d_seiz.doc_id, memo_id

    @staticmethod
    def _extract_passage_id(user_prompt: str) -> str:
        marker = 'passage_id="'
        s = user_prompt.index(marker) + len(marker)
        e = user_prompt.index('"', s)
        return user_prompt[s:e]

    @staticmethod
    def _valid_response(pid: str, quote: str, tokens: int = 120) -> LLMResponse:
        obj = {
            "persons": [],
            "events": [],
            "claims": [
                {
                    "speaker_name": "Record",
                    "claim_text": "Neutral extracted record statement.",
                    "polarity": "affirms",
                    "basis": "direct",
                    "passage_id": pid,
                    "quote": quote,
                }
            ],
            "evidence_items": [],
            "legal_refs": [],
        }
        return LLMResponse(
            content=json.dumps(obj),
            prompt_tokens=tokens - 40,
            completion_tokens=40,
            total_tokens=tokens,
            stop_reason="stop",
            model="mock-extractor",
        )

    def test_forced_rls_enabled_on_all_006_tables(self) -> None:
        expected = {
            "case_extraction_runs",
            "case_passage_extractions",
            "case_persons",
            "case_events",
            "case_claims",
            "case_evidence_items",
            "case_legal_refs",
            "case_graph_edges",
            "case_claim_comparisons",
            "case_gaps",
            "case_procedural_flags",
            "advocate_corrections",
        }
        with db_session(case_id=None) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'public' AND c.relname = ANY(%s)
                    """,
                    (list(expected),),
                )
                rows = cur.fetchall()
        self.assertEqual({r[0] for r in rows}, expected)
        for relname, enabled, forced in rows:
            self.assertTrue(enabled, f"RLS must be enabled on {relname}")
            self.assertTrue(forced, f"RLS must be forced on {relname}")

    def test_local_only_exclusion_rls_telemetry_and_post_toggle_wipe(self) -> None:
        self.assertTrue(SEIZURE_PDF.exists())
        self.assertTrue(MEMO_PDF.exists())
        case_a, seiz_a, _memo_a = self._make_case_with_seizure("rls_a", include_memo=True)
        case_b, _seiz_b, _ = self._make_case_with_seizure("rls_b", include_memo=False)

        def handler(_idx: int, prompt: str) -> LLMResponse:
            pid = self._extract_passage_id(prompt)
            text_start = prompt.index("<text>\n") + len("<text>\n")
            first_word_chunk = prompt[text_start : text_start + 30].strip().splitlines()[0]
            return self._valid_response(pid, first_word_chunk)

        client = _ScriptedLLMClient(handler)
        log_handler = _ListLogHandler()
        t_logger = logging.getLogger("justitia.cases.extractor.telemetry")
        prev_level = t_logger.level
        t_logger.setLevel(logging.INFO)
        t_logger.addHandler(log_handler)
        try:
            extractor = CaseExtractor(user_id=SENIOR, llm_client=client)
            summary = extractor.extract_case(case_a)
        finally:
            t_logger.removeHandler(log_handler)
            t_logger.setLevel(prev_level)

        self.assertEqual(summary.status, "completed")
        self.assertGreaterEqual(summary.skipped_local_only, 1)
        self.assertGreaterEqual(summary.completed_passages, 2)
        self.assertEqual(summary.items_verified, summary.completed_passages)

        # Zero canary leak in LLM prompts or FR-71 snapshots (FR-29)
        for p in client.prompts:
            self.assertNotIn(CANARY_TOKEN, p)
        snaps = list_extraction_snapshots(case_a, user_id=SENIOR)
        self.assertEqual(len(snaps), summary.completed_passages)
        for s in snaps:
            self.assertNotIn(CANARY_TOKEN, json.dumps(s["context_snapshot"]))

        # Zero case text in telemetry logs (FR-73 / NFR-05)
        self.assertGreaterEqual(len(log_handler.records), summary.completed_passages)
        for rec in log_handler.records:
            self.assertNotIn(CANARY_TOKEN, rec)
            self.assertNotIn("Seizure", rec)
            self.assertNotIn("Neutral extracted record statement", rec)

        # RLS isolation across case_A, case_B, None
        self.assertGreater(len(list_case_extractions(case_a, user_id=SENIOR)), 0)
        self.assertEqual(list_case_extractions(case_b, user_id=SENIOR), [])
        self.assertEqual(list_case_extractions(f"{TEST_PREFIX}none", user_id=SENIOR), [])
        with self.assertRaises(psycopg.errors.InsufficientPrivilege):
            with db_session(case_id=case_b, user_id=SENIOR) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO case_extraction_runs (run_id, case_id, model, prompt_version)
                        VALUES (%s, %s, 'x', 'v1')
                        """,
                        (f"{TEST_PREFIX}illegal_run", case_a),
                    )

        # Toggling local_only=True post-extraction wipes stale extractions for that doc
        self.repo.set_document_local_only(case_a, seiz_a, True)
        self.assertEqual(list_case_extractions(case_a, doc_id=seiz_a, user_id=SENIOR), [])

    def test_retry_resume_step_limit_and_delete_cascade(self) -> None:
        cid, seiz_id, _ = self._make_case_with_seizure("resume")

        # Run 1: passage 1 returns bad JSON once then valid JSON (tests retry);
        # passage 2 fails persistently so run finishes partial.
        attempt_state = {"calls": 0}

        def handler_run1(_idx: int, prompt: str) -> LLMResponse:
            attempt_state["calls"] += 1
            pid = self._extract_passage_id(prompt)
            text_start = prompt.index("<text>\n") + len("<text>\n")
            quote = prompt[text_start : text_start + 25].strip().splitlines()[0]
            if attempt_state["calls"] == 1:
                return LLMResponse(content="NOT JSON AT ALL", total_tokens=10, model="mock")
            if attempt_state["calls"] == 2:
                return self._valid_response(pid, quote, tokens=100)
            if pid.endswith(":c0001") or attempt_state["calls"] in (3, 4):
                return LLMResponse(content="{bad json", total_tokens=15, model="mock")
            return self._valid_response(pid, quote, tokens=100)

        ext1 = CaseExtractor(user_id=SENIOR, llm_client=_ScriptedLLMClient(handler_run1))
        s1 = ext1.extract_case(cid, resume=True)
        self.assertEqual(s1.status, "partial")
        self.assertEqual(s1.stop_reason, "partial_failures")
        self.assertGreaterEqual(s1.failed_passages, 1)

        # Run 2 with resume=True retries ONLY failed passages
        client2 = _ScriptedLLMClient(
            lambda _i, p: self._valid_response(
                self._extract_passage_id(p),
                p[p.index("<text>\n") + len("<text>\n") : p.index("<text>\n") + len("<text>\n") + 25].strip().splitlines()[0],
            )
        )
        ext2 = CaseExtractor(user_id=SENIOR, llm_client=client2)
        s2 = ext2.extract_case(cid, resume=True)
        self.assertEqual(s2.status, "completed")
        self.assertEqual(s2.resumed_passages, s1.completed_passages)
        self.assertEqual(s2.completed_passages, s1.failed_passages)
        self.assertEqual(len(client2.prompts), s1.failed_passages)

        # Force re-run with step_limit=1 -> partial stop (NFR-12)
        client3 = _ScriptedLLMClient(
            lambda _i, p: self._valid_response(
                self._extract_passage_id(p),
                p[p.index("<text>\n") + len("<text>\n") : p.index("<text>\n") + len("<text>\n") + 25].strip().splitlines()[0],
            )
        )
        ext3 = CaseExtractor(user_id=SENIOR, llm_client=client3, max_passages_per_run=1)
        s3 = ext3.extract_case(cid, resume=False, force=True)
        self.assertEqual(s3.status, "partial")
        self.assertEqual(s3.stop_reason, "step_limit")
        self.assertEqual(len(client3.prompts), 1)

        # Deleting document cascades to case_passage_extractions (FR-30)
        self.assertTrue(self.repo.delete_document(cid, seiz_id))
        self.assertEqual(list_case_extractions(cid, user_id=SENIOR), [])


if __name__ == "__main__":
    unittest.main()
