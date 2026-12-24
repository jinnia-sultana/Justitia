"""Milestone 3.1 verification gate: Case Workspace schema, RLS, storage, and CRUD.

Requirements: FR-18-FR-22, FR-24, FR-29, FR-30, FR-72, NFR-02, NFR-05.
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path

import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from backend.cases import (
    CaseClosedError,
    CaseConfirmationError,
    CaseCreate,
    CaseRepository,
    CaseUpdate,
    CaseWorkspaceError,
    DocumentValidationError,
    validate_upload_file,
)
from backend.db.connection import admin_connection, close_pool, db_session
from backend.storage import LocalFileStorage, make_doc_storage_key, make_page_image_key, validate_storage_key
from tests.case_fixtures import create_people, remove_people

TEST_PREFIX = "test_m31_"
SENIOR = f"{TEST_PREFIX}senior"
REAL_PDF_PATH = Path("data/demo_cases/major_sinha/02_Seizure_Lists_and_GD_Records.pdf")
CANARY_TEXT = "JUSTITIA-LOCAL-ONLY-CANARY-9481 privileged counsel strategy memo"
CANARY_TOKEN = "JUSTITIA-LOCAL-ONLY-CANARY-9481"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unit_vec(index: int = 0) -> HalfVector:
    vals = [0.0] * 1024
    vals[index] = 1.0
    return HalfVector(vals)


class TestStorageAndValidationUnit(unittest.TestCase):
    """Pure unit tests (no database required)."""

    def test_storage_key_helpers_and_path_traversal_rejection(self) -> None:
        self.assertEqual(
            make_doc_storage_key("case_1", "doc_1", "pdf"),
            "cases/case_1/docs/doc_1.pdf",
        )
        self.assertEqual(
            make_page_image_key("case_1", "doc_1", 3),
            "cases/case_1/pages/doc_1/p0003.png",
        )
        for bad in ("", "   ", "/abs/path.pdf", "cases/../secret", "a\\b.pdf", "a/\x00b"):
            with self.assertRaises(ValueError):
                validate_storage_key(bad)

    def test_local_file_storage_round_trip_and_prefix_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalFileStorage(tmp)
            k1 = make_doc_storage_key("c1", "d1", ".pdf")
            k2 = make_page_image_key("c1", "d1", 1)
            store.put(k1, b"%PDF-1.4 sample")
            store.put(k2, b"\x89PNG\r\n\x1a\npng")
            self.assertTrue(store.exists(k1))
            self.assertEqual(store.get(k1), b"%PDF-1.4 sample")

            self.assertTrue(store.delete(k1))
            self.assertFalse(store.exists(k1))
            self.assertFalse(store.delete(k1))

            removed = store.delete_prefix("cases/c1")
            self.assertEqual(removed, 1)
            self.assertFalse(store.exists(k2))
            self.assertEqual(list(Path(tmp).rglob("*")), [])

    def test_file_validation_accepts_pdf_jpeg_png(self) -> None:
        if REAL_PDF_PATH.exists():
            pdf_bytes = REAL_PDF_PATH.read_bytes()
        else:
            pdf_bytes = b"%PDF-1.7\n%synthetic\n"
        self.assertEqual(
            validate_upload_file("02_Seizure_Lists.pdf", pdf_bytes, mime_type="application/pdf"),
            ("application/pdf", ".pdf"),
        )
        self.assertEqual(
            validate_upload_file("scan.jpg", b"\xff\xd8\xff\xe0jpeg", mime_type="image/jpeg"),
            ("image/jpeg", ".jpg"),
        )
        self.assertEqual(
            validate_upload_file("scan.png", b"\x89PNG\r\n\x1a\npngdata", mime_type="image/png"),
            ("image/png", ".png"),
        )

    def test_file_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(DocumentValidationError, "empty"):
            validate_upload_file("a.pdf", b"")
        with self.assertRaisesRegex(DocumentValidationError, "size"):
            validate_upload_file("a.pdf", b"%PDF-1.4" + b"x" * 100, max_bytes=32)
        with self.assertRaisesRegex(DocumentValidationError, "MIME"):
            validate_upload_file("a.docx", b"PK\x03\x04", mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        with self.assertRaisesRegex(DocumentValidationError, "extension"):
            validate_upload_file("a.exe", b"%PDF-1.4")
        with self.assertRaisesRegex(DocumentValidationError, "header"):
            validate_upload_file("fake.pdf", b"not actually a pdf", mime_type="application/pdf")
        with self.assertRaisesRegex(DocumentValidationError, "declared MIME"):
            validate_upload_file("mismatch.pdf", b"\x89PNG\r\n\x1a\npng", mime_type="application/pdf")
        with self.assertRaisesRegex(DocumentValidationError, "extension"):
            validate_upload_file("mismatch.png", b"%PDF-1.4 body")


class TestCaseWorkspaceDB(unittest.TestCase):
    """Live PostgreSQL integration tests for Milestone 3.1."""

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

    def _major_sinha_payload(self, owner: str | None = f"{TEST_PREFIX}senior_1") -> CaseCreate:
        return CaseCreate(
            name="State v. Md. Liaqat Ali & Others (Major Sinha Case)",
            thana="Teknaf Model Police Station",
            district="Cox's Bazar",
            court="District & Sessions Judge Court, Cox's Bazar",
            case_numbers=["PS Case No. 09/2020", "G.R. 703/2020", "S.T. 493/2021"],
            incident_date=date(2020, 7, 31),
            fir_date=date(2020, 8, 6),
            charge_sheet_date=date(2020, 12, 13),
            charge_framed_date=date(2021, 6, 27),
            relevant_dates={"complaint_petition_date": "2020-08-05"},
            charged_sections=["penal_code:302", "penal_code:201", "penal_code:120B", "penal_code:34"],
            jurisdiction="BD",
            owner_user_id=owner,
        )

    def _insert_case_passage(
        self,
        case_id: str,
        doc_id: str,
        passage_id: str,
        text: str,
        *,
        is_local_only: bool,
        vec_index: int = 0,
    ) -> None:
        with admin_connection(autocommit=False) as conn:
            register_vector(conn)
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO legal_documents (
                            doc_id, source_type, library_scope, case_id,
                            jurisdiction, authority_tier, case_title, citation_display,
                            is_local_only
                        ) VALUES (%s, 'case_doc', 'case', %s, 'BD', 'case_doc', %s, %s, %s)
                        ON CONFLICT (doc_id) DO UPDATE SET is_local_only = EXCLUDED.is_local_only
                        """,
                        (doc_id, case_id, f"Doc {doc_id}", f"Case Doc ({doc_id})", is_local_only),
                    )
                    cur.execute(
                        """
                        INSERT INTO passages (
                            passage_id, doc_id, source_type, library_scope, case_id,
                            jurisdiction, authority_tier, language, text, embed_text,
                            source_record_id, source_field, char_start, char_end, text_sha256,
                            chunk_index, token_count_est, chunk_role, is_authoritative_court_text,
                            is_disposition, citation_display, embedding, is_local_only
                        ) VALUES (
                            %s, %s, 'case_doc', 'case', %s,
                            'BD', 'case_doc', 'en', %s, %s,
                            %s, 'body', 0, %s, %s,
                            0, 16, 'case_doc_body', TRUE,
                            FALSE, %s, %s, %s
                        )
                        """,
                        (
                            passage_id,
                            doc_id,
                            case_id,
                            text,
                            text,
                            doc_id,
                            len(text),
                            _sha256(text),
                            f"Case Doc ({doc_id})",
                            _unit_vec(vec_index),
                            is_local_only,
                        ),
                    )

    def test_forced_rls_enabled_on_all_case_tables(self) -> None:
        expected = {"cases", "case_members", "case_documents", "case_document_pages"}
        with db_session(case_id=None) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'public'
                      AND c.relname = ANY(%s)
                    """,
                    (list(expected),),
                )
                rows = cur.fetchall()
        self.assertEqual({r[0] for r in rows}, expected)
        for relname, enabled, forced in rows:
            self.assertTrue(enabled, f"RLS must be enabled on {relname}")
            self.assertTrue(forced, f"RLS must be forced on {relname}")

    def test_cross_case_rls_isolation_and_insert_block(self) -> None:
        case_a = f"{TEST_PREFIX}case_A"
        case_b = f"{TEST_PREFIX}case_B"
        doc_a = f"{TEST_PREFIX}doc_A"
        doc_b = f"{TEST_PREFIX}doc_B"

        user_a, user_b = f"{TEST_PREFIX}u_a", f"{TEST_PREFIX}u_b"
        create_people(**{user_a: "senior", user_b: "senior"})
        self.repo.create_case(self._major_sinha_payload(user_a), case_id=case_a, user_id=user_a)
        self.repo.create_case(CaseCreate(name="Other Case B"), case_id=case_b, user_id=user_b)
        self.repo.register_document(case_a, "a.pdf", b"%PDF-1.4 A", doc_type="fir", doc_id=doc_a, user_id=user_a)
        self.repo.register_document(case_b, "b.pdf", b"%PDF-1.4 B", doc_type="charge_sheet", doc_id=doc_b, user_id=user_b)

        with admin_connection(autocommit=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO case_document_pages (doc_id, case_id, page_number, raw_text) VALUES (%s, %s, 1, 'A1')",
                        (doc_a, case_a),
                    )
                    cur.execute(
                        "INSERT INTO case_document_pages (doc_id, case_id, page_number, raw_text) VALUES (%s, %s, 1, 'B1')",
                        (doc_b, case_b),
                    )

        like_pat = f"{TEST_PREFIX}%"
        for session_case, session_user, expected_cases, expected_docs, expected_members in (
            (case_a, user_a, {case_a}, {doc_a}, {(case_a, user_a)}),
            (case_b, user_b, {case_b}, {doc_b}, {(case_b, user_b)}),
            (case_a, None, set(), set(), set()),
            (None, None, set(), set(), set()),
        ):
            with db_session(case_id=session_case, user_id=session_user) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT case_id FROM cases WHERE case_id LIKE %s", (like_pat,))
                    self.assertEqual({r[0] for r in cur.fetchall()}, expected_cases)
                    cur.execute("SELECT doc_id FROM case_documents WHERE case_id LIKE %s", (like_pat,))
                    self.assertEqual({r[0] for r in cur.fetchall()}, expected_docs)
                    cur.execute("SELECT doc_id FROM case_document_pages WHERE case_id LIKE %s", (like_pat,))
                    self.assertEqual({r[0] for r in cur.fetchall()}, expected_docs)
                    cur.execute("SELECT case_id, user_id FROM case_members WHERE case_id LIKE %s", (like_pat,))
                    self.assertEqual(set(cur.fetchall()), expected_members)

        # Cross-case INSERT must be rejected by forced RLS WITH CHECK
        with self.assertRaises(psycopg.errors.InsufficientPrivilege):
            with db_session(case_id=case_a, user_id=user_a) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO case_documents (
                            doc_id, case_id, filename, mime_type, file_size_bytes, sha256, storage_key
                        ) VALUES (%s, %s, 'x.pdf', 'application/pdf', 10, 'abc', 'cases/b/docs/x.pdf')
                        """,
                        (f"{TEST_PREFIX}illegal", case_b),
                    )

    def test_case_crud_members_progress_close_reopen_transfer(self) -> None:
        cid = f"{TEST_PREFIX}sinha"
        owner = f"{TEST_PREFIX}senior_owner"
        junior = f"{TEST_PREFIX}junior_1"
        clerk = f"{TEST_PREFIX}clerk_1"
        new_owner = f"{TEST_PREFIX}senior_2"
        admin = f"{TEST_PREFIX}admin"

        create_people(**{owner: "senior", junior: "junior", clerk: "clerk", new_owner: "senior", admin: "admin"})
        self.repo = CaseRepository(storage=self.storage, user_id=owner)
        created = self.repo.create_case(self._major_sinha_payload(owner), case_id=cid)
        self.assertEqual(created.status, "open")
        self.assertEqual(created.thana, "Teknaf Model Police Station")
        self.assertEqual(created.incident_date, date(2020, 7, 31))

        updated = self.repo.update_case(cid, CaseUpdate(court="Special Tribunal, Cox's Bazar"))
        self.assertEqual(updated.court, "Special Tribunal, Cox's Bazar")
        self.assertEqual(updated.thana, "Teknaf Model Police Station")

        self.repo.add_member(cid, junior, "junior_advocate", added_by=owner)
        self.repo.add_member(cid, clerk, "clerk", added_by=owner)
        self.assertEqual(len(self.repo.list_members(cid)), 3)

        # Cannot remove current owner
        with self.assertRaises(CaseWorkspaceError):
            self.repo.remove_member(cid, owner)

        # Register real PDF (if present) and test document statuses in list_user_cases
        pdf_bytes = REAL_PDF_PATH.read_bytes() if REAL_PDF_PATH.exists() else b"%PDF-1.4 seizure"
        d1 = self.repo.register_document(
            cid, "02_Seizure_Lists_and_GD_Records.pdf", pdf_bytes, doc_type="seizure_list", uploaded_by=clerk
        )
        d2 = self.repo.register_document(
            cid, "01_FIR.pdf", b"%PDF-1.4 fir", doc_type="fir", uploaded_by=clerk
        )
        self.repo.update_document_status(cid, d1.doc_id, "done", page_count=2)
        self.repo.update_document_status(cid, d2.doc_id, "needs_review", page_count=2, has_low_confidence_pages=True)

        junior_cases = [c for c in self.repo.list_cases_for_user(junior) if c.case_id == cid]
        self.assertEqual(len(junior_cases), 1)
        self.assertEqual(junior_cases[0].total_docs, 2)
        self.assertEqual(junior_cases[0].done_docs, 1)
        self.assertEqual(junior_cases[0].needs_review_docs, 1)
        self.assertEqual(
            [c for c in self.repo.list_cases_for_user(f"{TEST_PREFIX}stranger") if c.case_id == cid],
            [],
        )

        # Close case -> read-only mutations blocked (FR-21)
        closed = self.repo.close_case(cid)
        self.assertEqual(closed.status, "closed")
        self.assertIsNotNone(closed.closed_at)
        with self.assertRaises(CaseClosedError):
            self.repo.update_case(cid, CaseUpdate(district="Dhaka"))
        with self.assertRaises(CaseClosedError):
            self.repo.register_document(cid, "blocked.pdf", b"%PDF-1.4 x")
        with self.assertRaises(CaseClosedError):
            self.repo.set_document_local_only(cid, d1.doc_id, True)
        with self.assertRaises(CaseClosedError):
            self.repo.add_member(cid, f"{TEST_PREFIX}extra", "clerk")
        with self.assertRaises(CaseClosedError):
            self.repo.delete_document(cid, d1.doc_id)

        # An Admin can transfer even a closed case; the new owner reopens it
        with db_session(user_id=admin) as conn:
            conn.execute("SELECT admin_transfer_case(%s, %s, FALSE)", (cid, new_owner))
        self.repo = CaseRepository(storage=self.storage, user_id=new_owner)
        self.assertEqual(self.repo.get_case(cid).owner_user_id, new_owner)

        reopened = self.repo.reopen_case(cid)
        self.assertEqual(reopened.status, "open")
        self.assertIsNone(reopened.closed_at)
        self.assertNotIn(owner, {m.user_id for m in self.repo.list_members(cid)})

        # Invalid upload leaves zero leaked storage files
        before_files = list(Path(self._tmpdir.name).rglob("*"))
        with self.assertRaises(DocumentValidationError):
            self.repo.register_document(cid, "malware.exe", b"MZ\x90\x00")
        after_files = list(Path(self._tmpdir.name).rglob("*"))
        self.assertEqual(len(after_files), len(before_files))

    def test_local_only_excludes_passages_from_lexical_and_dense_search(self) -> None:
        cid = f"{TEST_PREFIX}local_only_case"
        self.repo.create_case(CaseCreate(name="Local Only Test Case"), case_id=cid)

        normal_doc = self.repo.register_document(
            cid, "03_Witness.pdf", b"%PDF-1.4 witness", doc_type="s161_statement", doc_id=f"{TEST_PREFIX}doc_normal"
        )
        memo_doc = self.repo.register_document(
            cid, "08_Memo.pdf", b"%PDF-1.4 memo", doc_type="memo", local_only=False, doc_id=f"{TEST_PREFIX}doc_memo"
        )

        self._insert_case_passage(
            cid,
            normal_doc.doc_id,
            f"{TEST_PREFIX}p_normal",
            "Witness statement about checkpoint shooting and Seizure List.",
            is_local_only=False,
            vec_index=0,
        )
        self._insert_case_passage(
            cid,
            memo_doc.doc_id,
            f"{TEST_PREFIX}p_memo",
            CANARY_TEXT,
            is_local_only=False,
            vec_index=0,
        )

        # Toggle local_only=True -> propagates to legal_documents & passages (FR-29)
        updated_memo = self.repo.set_document_local_only(cid, memo_doc.doc_id, True)
        self.assertTrue(updated_memo.local_only)

        with db_session(case_id=cid, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT is_local_only FROM legal_documents WHERE doc_id = %s",
                    (memo_doc.doc_id,),
                )
                self.assertTrue(cur.fetchone()[0])
                cur.execute(
                    "SELECT is_local_only FROM passages WHERE doc_id = %s",
                    (memo_doc.doc_id,),
                )
                self.assertTrue(cur.fetchone()[0])

                # Lexical search: 0 hits for canary, normal passage still returned
                cur.execute(
                    "SELECT passage_id FROM search_passages_lexical(%s, p_limit => 20)",
                    (CANARY_TOKEN,),
                )
                self.assertEqual(cur.fetchall(), [])

                cur.execute(
                    "SELECT passage_id FROM search_passages_lexical(%s, p_source_type => 'case_doc', p_limit => 20)",
                    ("checkpoint",),
                )
                lex_ids = {r[0] for r in cur.fetchall()}
                self.assertIn(f"{TEST_PREFIX}p_normal", lex_ids)
                self.assertNotIn(f"{TEST_PREFIX}p_memo", lex_ids)

                # Dense search: normal passage returned, local_only canary excluded
                cur.execute(
                    "SELECT passage_id FROM search_passages_dense(%s::halfvec(1024), p_source_type => 'case_doc', p_limit => 20)",
                    (_unit_vec(0),),
                )
                dense_ids = {r[0] for r in cur.fetchall()}
                self.assertIn(f"{TEST_PREFIX}p_normal", dense_ids)
                self.assertNotIn(f"{TEST_PREFIX}p_memo", dense_ids)

    def test_document_and_case_cascade_delete(self) -> None:
        cid = f"{TEST_PREFIX}delete_case"
        name = "Delete Verification Case"
        self.repo.create_case(CaseCreate(name=name), case_id=cid)

        d1 = self.repo.register_document(cid, "doc1.pdf", b"%PDF-1.4 one", doc_id=f"{TEST_PREFIX}del_d1")
        d2 = self.repo.register_document(cid, "doc2.pdf", b"%PDF-1.4 two", doc_id=f"{TEST_PREFIX}del_d2")
        self._insert_case_passage(cid, d1.doc_id, f"{TEST_PREFIX}del_p1", "doc one text", is_local_only=False)
        self._insert_case_passage(cid, d2.doc_id, f"{TEST_PREFIX}del_p2", "doc two text", is_local_only=False)

        # Document delete cascades DB rows + removes storage object (FR-30)
        self.assertTrue(self.storage.exists(d1.storage_key))
        self.assertTrue(self.repo.delete_document(cid, d1.doc_id))
        self.assertFalse(self.storage.exists(d1.storage_key))
        self.assertIsNone(self.repo.get_document(cid, d1.doc_id))
        with db_session(case_id=cid, user_id=SENIOR) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT passage_id FROM passages WHERE doc_id = %s", (d1.doc_id,))
                self.assertEqual(cur.fetchall(), [])

        # Wrong confirmation name must fail without deleting anything (FR-72)
        with self.assertRaises(CaseConfirmationError):
            self.repo.delete_case(cid, confirm_name="Wrong Name")
        self.assertIsNotNone(self.repo.get_case(cid))
        self.assertTrue(self.storage.exists(d2.storage_key))

        # Matching confirmation name removes DB rows and all storage objects
        res = self.repo.delete_case(cid, confirm_name=f"  {name}  ")
        self.assertEqual(res["deleted_cases"], 1)
        self.assertEqual(res["deleted_passages"], 1)
        self.assertEqual(res["deleted_legal_docs"], 1)
        self.assertIsNone(self.repo.get_case(cid))
        self.assertFalse(self.storage.exists(d2.storage_key))
        self.assertEqual(list(Path(self._tmpdir.name).rglob("*")), [])


if __name__ == "__main__":
    unittest.main()
