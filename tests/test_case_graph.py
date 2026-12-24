"""Milestone 3.4 verification gate: Deterministic Case Graph, Resolution & Claim Comparison.

Requirements: FR-35, FR-36, FR-37, FR-30, FR-41, NFR-02, NFR-05, NFR-17.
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

from backend.cases import (
    CaseCreate,
    CaseDocumentProcessor,
    CaseExtractor,
    CaseGraphBuilder,
    CaseRepository,
    GraphClaimInput,
    VerifiedEventMention,
    VerifiedPersonMention,
    compare_claims,
    get_case_graph,
    resolve_events,
    resolve_persons,
)
from backend.db.connection import admin_connection, close_pool, db_session
from backend.rag.grounding.rag_qa import LLMResponse
from backend.storage import LocalFileStorage
from tests.case_fixtures import create_people, remove_people

TEST_PREFIX = "test_m34_"
SENIOR = f"{TEST_PREFIX}senior"
DEMO_DIR = Path("data/demo_cases/major_sinha")
SEIZURE_PDF = DEMO_DIR / "02_Seizure_Lists_and_GD_Records.pdf"
MEMO_PDF = DEMO_DIR / "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf"
CANARY_TOKEN = "JUSTITIA-LOCAL-ONLY-CANARY-9481"


def _pm(name: str, *, aliases: list[str] | None = None, role: str = "unknown", party_side: str = "unknown", pid: str = "p1") -> VerifiedPersonMention:
    return VerifiedPersonMention(
        name=name,
        aliases=aliases or [],
        role=role,
        party_side=party_side,
        passage_id=pid,
        doc_id="d1",
        page_number=1,
        quote=name,
        match_mode="exact",
        quote_char_start=0,
        quote_char_end=len(name),
        citation_display="Doc, p. 1",
    )


def _em(
    label: str,
    *,
    event_type: str = "shooting",
    date_raw: str | None = None,
    date_normalized: str | None = None,
    date_precision: str = "uncertain",
    location: str | None = None,
    actors: list[str] | None = None,
    pid: str = "p1",
) -> VerifiedEventMention:
    return VerifiedEventMention(
        label=label,
        event_type=event_type,
        date_raw=date_raw,
        date_normalized=date_normalized,
        date_precision=date_precision,  # type: ignore[arg-type]
        location=location,
        actors=actors or [],
        passage_id=pid,
        doc_id="d1",
        page_number=1,
        quote=label,
        match_mode="exact",
        quote_char_start=0,
        quote_char_end=len(label),
        citation_display="Doc, p. 1",
    )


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


class _ScriptedLLM:
    def __init__(self, fn) -> None:
        self.fn = fn

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        return self.fn(user_prompt)


class TestResolverAndComparatorUnit(unittest.TestCase):
    """Pure deterministic unit tests (zero DB, zero LLM)."""

    def test_person_resolution_merges_ranks_aliases_and_keeps_distinct_separate(self) -> None:
        mentions = [
            _pm("OC Pradeep", role="accused", party_side="defence", pid="p1"),
            _pm("Pradeep Kumar Das", role="investigating_officer", pid="p2"),
            _pm("Inspector Pradeep Kumar Das", pid="p3"),
            _pm("PW-2", role="witness", party_side="prosecution", pid="p1"),
            _pm("Shahedul Islam Sifat", aliases=["PW-2"], role="witness", party_side="prosecution", pid="p2"),
            _pm("Inspector Md. Liaqat Ali", role="accused", pid="p1"),
            _pm("Liakat Ali", pid="p3"),
            # Distinct accused with very similar prefixes — MUST NOT merge!
            _pm("Abdullah Al Mahmud", role="accused", pid="p4"),
            _pm("Abdullah Al Mamun", role="accused", pid="p5"),
        ]
        persons, lookup = resolve_persons("case_test", mentions)
        self.assertEqual(len(persons), 5)

        self.assertEqual(lookup["oc pradeep"], lookup["pradeep kumar das"])
        self.assertEqual(lookup["pw-2"], lookup["shahedul islam sifat"])
        self.assertEqual(lookup["inspector md liaqat ali"], lookup["liakat ali"])
        self.assertNotEqual(lookup["abdullah al mahmud"], lookup["abdullah al mamun"])

    def test_event_resolution_respects_dates_and_uncertainty(self) -> None:
        _, p_lookup = resolve_persons(
            "case_evt",
            [_pm("Inspector Liaqat Ali"), _pm("Major Sinha")],
        )
        mentions = [
            _em(
                "Shooting at Shamlapur checkpoint",
                event_type="shooting",
                date_raw="31 July 2020",
                date_normalized="2020-07-31",
                date_precision="exact",
                location="Shamlapur APBn checkpoint",
                actors=["Inspector Liaqat Ali"],
                pid="p1",
            ),
            _em(
                "Checkpoint shooting of Major Sinha",
                event_type="shooting",
                date_raw="2020-07-31",
                date_normalized="2020-07-31",
                date_precision="exact",
                location="Shamlapur checkpoint",
                actors=["Liaqat Ali"],
                pid="p2",
            ),
            _em(
                "FIR lodged at Teknaf Police Station",
                event_type="filing",
                date_raw="6 August 2020",
                date_normalized="2020-08-06",
                date_precision="exact",
                location="Teknaf PS",
                pid="p3",
            ),
            _em(
                "Threat issued to Major Sinha",
                event_type="threat",
                date_raw="mid-July 2020",
                date_normalized=None,
                date_precision="approximate",
                pid="p4",
            ),
        ]
        events, _ = resolve_events("case_evt", mentions, p_lookup)
        self.assertEqual(len(events), 3)
        threat = [e for e in events if e.event_type == "threat"][0]
        self.assertIsNone(threat.date_normalized)
        self.assertEqual(threat.date_precision, "approximate")

    def test_claim_comparator_contradictions_and_statuses(self) -> None:
        claims = [
            # Vital state contradiction (FIR vs PW-2)
            GraphClaimInput(
                claim_id="c1", doc_id="d1", passage_id="p1", speaker_person_id="s1",
                party_side="prosecution", about_event_id="ev_shoot",
                claim_text="Liaqat fired one additional round to confirm death of Sinha.",
                polarity="affirms", basis="direct",
            ),
            GraphClaimInput(
                claim_id="c2", doc_id="d2", passage_id="p2", speaker_person_id="s2",
                party_side="prosecution", about_event_id="ev_shoot",
                claim_text="Sinha was still alive begging for water when OC Pradeep arrived.",
                polarity="affirms", basis="direct",
            ),
            # Opposite polarity -> contradictory
            GraphClaimInput(
                claim_id="c3", doc_id="d3", passage_id="p3", speaker_person_id="s3",
                party_side="defence", about_event_id="ev_shoot",
                claim_text="OC Pradeep arrived after the shooting.",
                polarity="denies", basis="direct",
            ),
            # Cross-side consistent -> admitted
            GraphClaimInput(
                claim_id="c4", doc_id="d1", passage_id="p4", speaker_person_id="s1",
                party_side="prosecution", about_event_id="ev_check",
                claim_text="Checkpoint duty personnel initially saluted Major Sinha.",
                polarity="affirms", basis="direct",
            ),
            GraphClaimInput(
                claim_id="c5", doc_id="d4", passage_id="p5", speaker_person_id="s4",
                party_side="defence", about_event_id="ev_check",
                claim_text="Checkpoint duty personnel initially saluted Major Sinha.",
                polarity="affirms", basis="direct",
            ),
            # Standalone hearsay -> unresolved
            GraphClaimInput(
                claim_id="c6", doc_id="d5", passage_id="p6", speaker_person_id="s5",
                party_side="prosecution", about_event_id="ev_threat",
                claim_text="Villagers heard OC Pradeep issued a warning earlier.",
                polarity="affirms", basis="hearsay",
            ),
            # Seizure contradiction
            GraphClaimInput(
                claim_id="c7", doc_id="d6", passage_id="p7", speaker_person_id="s6",
                party_side="prosecution", about_event_id="ev_seiz",
                claim_text="Yaba tablets were recovered from car driven by Sinha.",
                polarity="affirms", basis="direct",
            ),
            GraphClaimInput(
                claim_id="c8", doc_id="d7", passage_id="p8", speaker_person_id="s7",
                party_side="prosecution", about_event_id="ev_seiz",
                claim_text="Yaba tablets were planted from Noah microbus.",
                polarity="affirms", basis="direct",
            ),
        ]
        cmps, statuses = compare_claims("case_cmp", claims)
        by_pair = {(c.claim_a_id, c.claim_b_id): c for c in cmps}

        self.assertEqual(by_pair[("c1", "c2")].relation, "contradictory")
        self.assertEqual(by_pair[("c1", "c3")].relation, "contradictory")
        self.assertEqual(by_pair[("c4", "c5")].relation, "consistent")
        self.assertEqual(by_pair[("c7", "c8")].relation, "contradictory")

        self.assertEqual(statuses["c1"], "disputed")
        self.assertEqual(statuses["c2"], "disputed")
        self.assertEqual(statuses["c4"], "admitted")
        self.assertEqual(statuses["c5"], "admitted")
        self.assertEqual(statuses["c6"], "unresolved")
        self.assertEqual(statuses["c7"], "disputed")


class TestCaseGraphBuilderDB(unittest.TestCase):
    """Live PostgreSQL integration tests for Milestone 3.4."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.storage = LocalFileStorage(self._tmpdir.name)
        self.repo = CaseRepository(storage=self.storage, user_id=SENIOR)
        self.processor = CaseDocumentProcessor(self.repo, embedder=_FakeEmbedder())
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

    def _build_synthetic_extracted_case(self, suffix: str) -> tuple[str, str, str]:
        cid = f"{TEST_PREFIX}{suffix}"
        self.repo.create_case(
            CaseCreate(name=f"Graph Case ({suffix})", incident_date=date(2020, 7, 31)),
            case_id=cid,
        )
        d1 = self.repo.register_document(
            cid, SEIZURE_PDF.name, SEIZURE_PDF.read_bytes(), doc_type="seizure_list", doc_id=f"{TEST_PREFIX}{suffix}_d1"
        )
        d2 = self.repo.register_document(
            cid, MEMO_PDF.name, MEMO_PDF.read_bytes(), doc_type="memo", local_only=True, doc_id=f"{TEST_PREFIX}{suffix}_memo"
        )
        self.processor.process_document(cid, d1.doc_id)
        self.processor.process_document(cid, d2.doc_id)

        def _extract_fn(prompt: str) -> LLMResponse:
            marker = 'passage_id="'
            s = prompt.index(marker) + len(marker)
            pid = prompt[s : prompt.index('"', s)]
            ts = prompt.index("<text>\n") + len("<text>\n")
            te = prompt.index("\n</text>")
            text = prompt[ts:te]
            q_short = text[:28].strip().splitlines()[0]
            if pid.endswith("c0000"):
                payload = {
                    "persons": [
                        {"name": "OC Pradeep", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_short},
                        {"name": "Inspector Liaqat Ali", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_short},
                    ],
                    "events": [
                        {
                            "label": "Checkpoint shooting incident",
                            "event_type": "shooting",
                            "date_raw": "31 July 2020",
                            "date_normalized": "2020-07-31",
                            "date_precision": "exact",
                            "actors": ["Inspector Liaqat Ali"],
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                    "claims": [
                        {
                            "speaker_name": "OC Pradeep",
                            "about_event_label": "Checkpoint shooting incident",
                            "claim_text": "Liaqat fired one additional round to confirm death of Sinha.",
                            "polarity": "affirms",
                            "basis": "direct",
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                    "evidence_items": [
                        {
                            "name": "CID Ballistic Report",
                            "evidence_type": "forensic_report",
                            "is_referenced_only": True,
                            "reference_identifier": "CID/Ballistics/Cox-2020/412",
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                    "legal_refs": [
                        {
                            "raw_ref": "Section 103 of the CrPC",
                            "act_name": "CrPC",
                            "section": "103",
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                }
            else:
                payload = {
                    "persons": [
                        {"name": "Pradeep Kumar Das", "role": "accused", "party_side": "defence", "passage_id": pid, "quote": q_short},
                        {"name": "Shahedul Islam Sifat", "aliases": ["PW-2"], "role": "witness", "party_side": "prosecution", "passage_id": pid, "quote": q_short},
                    ],
                    "events": [
                        {
                            "label": "Checkpoint shooting at Shamlapur",
                            "event_type": "shooting",
                            "date_raw": "2020-07-31",
                            "date_normalized": "2020-07-31",
                            "date_precision": "exact",
                            "actors": ["Pradeep Kumar Das"],
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                    "claims": [
                        {
                            "speaker_name": "PW-2",
                            "about_event_label": "Checkpoint shooting at Shamlapur",
                            "claim_text": "Sinha was still alive begging for water when OC Pradeep arrived.",
                            "polarity": "affirms",
                            "basis": "direct",
                            "passage_id": pid,
                            "quote": q_short,
                        }
                    ],
                    "evidence_items": [],
                    "legal_refs": [],
                }
            return LLMResponse(content=json.dumps(payload), total_tokens=80, model="mock")

        ext = CaseExtractor(user_id=SENIOR, llm_client=_ScriptedLLM(_extract_fn))
        ext_summary = ext.extract_case(cid)
        self.assertEqual(ext_summary.status, "completed")
        self.assertGreaterEqual(ext_summary.skipped_local_only, 1)
        return cid, d1.doc_id, d2.doc_id

    def test_build_case_graph_edges_rls_correction_preservation_and_rebuild(self) -> None:
        case_a, doc_a, _memo_a = self._build_synthetic_extracted_case("ga")
        case_b = f"{TEST_PREFIX}gb"
        self.repo.create_case(CaseCreate(name="Other Case B"), case_id=case_b)

        builder = CaseGraphBuilder(user_id=SENIOR)
        summary = builder.build_case_graph(case_a)
        self.assertGreaterEqual(summary.persons, 3)
        self.assertEqual(summary.events, 1, "Both shooting mentions must merge into 1 event")
        self.assertGreaterEqual(summary.claims, 2)
        self.assertGreaterEqual(summary.evidence_items, 1)
        self.assertGreaterEqual(summary.legal_refs, 1)

        # All 4 required FR-35 edge types present (+ MENTIONS_EVIDENCE & CITES_LAW)
        for req_rel in (
            "MAKES",
            "DESCRIBES",
            "ASSERTS",
            "ALLEGED_TO_HAVE_PERFORMED",
            "MENTIONS_EVIDENCE",
            "CITES_LAW",
        ):
            self.assertIn(req_rel, summary.edges_by_type, f"Missing edge type {req_rel}")

        # Contradiction detected & claims marked disputed (FR-37)
        self.assertGreaterEqual(summary.comparisons_by_relation.get("contradictory", 0), 1)
        self.assertGreaterEqual(summary.claims_by_status.get("disputed", 0), 2)

        # Zero local_only canary contamination anywhere in graph
        graph_a = get_case_graph(case_a, user_id=SENIOR)
        self.assertNotIn(CANARY_TOKEN, json.dumps(graph_a, default=str))

        # Forced RLS isolation: case_B & None see 0 rows across all graph tables
        graph_b = get_case_graph(case_b, user_id=SENIOR)
        for k in ("persons", "events", "claims", "evidence_items", "legal_refs", "edges", "comparisons"):
            self.assertEqual(graph_b[k], [])

        # Insert an advocate correction (FR-41) and ensure idempotent rebuild preserves it!
        corr_id = f"{TEST_PREFIX}corr_1"
        with db_session(case_id=case_a, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO advocate_corrections (correction_id, case_id, target_type, target_id, action, note, created_by)
                    VALUES (%s, %s, 'claim', %s, 'status_override', 'manual review', 'senior_1')
                    """,
                    (corr_id, case_a, graph_a["claims"][0]["claim_id"]),
                )

        summary2 = builder.build_case_graph(case_a)
        self.assertEqual(summary2.persons, summary.persons)
        self.assertEqual(summary2.edges, summary.edges)
        with db_session(case_id=case_a, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT correction_id FROM advocate_corrections WHERE case_id = %s", (case_a,))
                self.assertEqual([r[0] for r in cur.fetchall()], [corr_id])

        # Deleting the document + rebuilding graph cleanly removes all derived rows (FR-30)
        self.assertTrue(self.repo.delete_document(case_a, doc_a))
        summary3 = builder.build_case_graph(case_a)
        self.assertEqual(summary3.persons, 0)
        self.assertEqual(summary3.events, 0)
        self.assertEqual(summary3.claims, 0)
        self.assertEqual(summary3.edges, 0)
        self.assertEqual(summary3.comparisons, 0)


if __name__ == "__main__":
    unittest.main()
