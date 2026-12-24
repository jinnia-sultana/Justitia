"""Private case files: encryption, the document queue and complete deletion.

Requirements: FR-11, FR-27, FR-28, FR-30, FR-72, NFR-02, NFR-03, NFR-10.
Set GARAGE_TEST_ENDPOINT (with GARAGE_ACCESS_KEY, GARAGE_SECRET_KEY and GARAGE_BUCKET) to run
the same checks against a real Garage as well.
"""

from __future__ import annotations

import os
import uuid

import numpy as np
import pymupdf
import pytest

from backend.cases import (
    CaseCreate,
    CaseDocumentProcessor,
    CaseNotFoundError,
    CasePermissionError,
    CaseRepository,
    DocumentNotFoundError,
    DocumentStateError,
    IngestionWorker,
    PreExtractedPage,
    list_document_pages,
    save_page_correction,
)
from backend.db.connection import admin_connection, db_session
from backend.storage import (
    EncryptedFileStorage,
    LocalFileStorage,
    StorageCorruptError,
    StorageUnavailableError,
)
from tests.case_fixtures import create_people, remove_people

PREFIX = "test_store_"
SENIOR, OTHER, CLERK, JUNIOR = (f"{PREFIX}{n}" for n in ("senior", "other", "clerk", "junior"))
CASE = f"{PREFIX}case"
TEXT = "The witness saw the vehicle stop at the checkpoint before the first shot was heard."


def pdf(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox((50, 50, 550, 800), text)
    return doc.tobytes()


class Embedder:
    def __init__(self, before=lambda: None) -> None:
        self.before = before

    def encode(self, texts):
        self.before()
        return np.tile(np.eye(1, 1024, dtype=np.float32), (len(texts), 1))


class NoOCR:
    def ocr_page(self, image, *, page_number=1):
        raise AssertionError("this document has a text layer")


def _clean() -> None:
    with admin_connection() as conn, conn.transaction():
        for table in ("passages", "legal_documents", "cases"):
            conn.execute(f"DELETE FROM {table} WHERE starts_with(case_id, %s)", (PREFIX,))
        conn.execute("DELETE FROM storage_deletions")
    remove_people(PREFIX)


@pytest.fixture(params=["local", "garage"])
def store(request, tmp_path, monkeypatch):
    if request.param == "local":
        yield LocalFileStorage(tmp_path)
        return
    if not os.getenv("GARAGE_TEST_ENDPOINT"):
        pytest.skip("GARAGE_TEST_ENDPOINT is not set")
    monkeypatch.setenv("GARAGE_ENDPOINT", os.environ["GARAGE_TEST_ENDPOINT"])
    from backend.storage.garage import GarageFileStorage

    garage = GarageFileStorage()
    yield garage
    garage.delete_prefix(f"cases/{CASE}")


@pytest.fixture
def repo(store):
    _clean()
    create_people(**{SENIOR: "senior", OTHER: "senior", CLERK: "clerk", JUNIOR: "junior"})
    repo = CaseRepository(store, user_id=SENIOR)
    repo.create_case(CaseCreate(name="State v. Storage"), case_id=CASE)
    repo.add_member(CASE, CLERK, "clerk", added_by=SENIOR)
    repo.add_member(CASE, JUNIOR, "junior_advocate", added_by=SENIOR)
    yield repo
    _clean()


def make_worker(store, embedder=None) -> IngestionWorker:
    return IngestionWorker(store, ocr_backend=NoOCR(), embedder=embedder or Embedder())


def sql(query: str, *params):
    with admin_connection(autocommit=True) as conn:
        cur = conn.execute(query, params)
        return cur.fetchall() if cur.description else []


def passages(doc_id: str) -> list[str]:
    return [r[0] for r in sql("SELECT text FROM passages WHERE doc_id = %s", doc_id)]


# --- The store --------------------------------------------------------------


def test_store_round_trip_listing_and_prefix_delete(store):
    base = f"cases/{CASE}"
    for key in (f"{base}/docs/a.pdf", f"{base}/pages/a/p0001.png", f"{base}/pages/ab/p0001.png"):
        store.put(key, key.encode())
    assert store.get(f"{base}/docs/a.pdf") == f"{base}/docs/a.pdf".encode()
    assert store.list_keys(f"{base}/pages/a") == [f"{base}/pages/a/p0001.png"]
    assert store.delete_prefix(f"{base}/pages/a") == 1  # not .../pages/ab
    assert store.exists(f"{base}/pages/ab/p0001.png")
    assert store.delete_prefix(f"{base}/docs/a.pdf") == 1  # an exact key works too
    assert store.delete(f"{base}/docs/a.pdf") is False
    with pytest.raises(FileNotFoundError):
        store.get(f"{base}/docs/a.pdf")
    assert store.delete_prefix(base) == 1


def test_garage_that_does_not_answer_is_reported_as_unavailable(monkeypatch):
    from backend.storage.garage import GarageFileStorage

    monkeypatch.setenv("GARAGE_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("GARAGE_ACCESS_KEY", "x")
    monkeypatch.setenv("GARAGE_SECRET_KEY", "x")
    with pytest.raises(StorageUnavailableError):
        GarageFileStorage().get("cases/a/docs/b.pdf")


def test_files_are_unreadable_in_the_store_and_tampering_is_noticed(store):
    keys = {CASE: b"1" * 32, "b": b"2" * 32}
    files = EncryptedFileStorage(store, keys.__getitem__)
    key = f"cases/{CASE}/docs/a.pdf"
    files.put(key, b"%PDF secret")
    sealed = store.get(key)
    assert b"secret" not in sealed and b"PDF" not in sealed
    assert files.get(key) == b"%PDF secret"

    store.put(f"cases/{CASE}/docs/moved.pdf", sealed)
    with pytest.raises(StorageCorruptError):
        files.get(f"cases/{CASE}/docs/moved.pdf")
    store.put(key, sealed[:-1] + bytes([sealed[-1] ^ 1]))
    with pytest.raises(StorageCorruptError):
        files.get(key)
    store.put(key, sealed)
    with pytest.raises(StorageCorruptError):
        EncryptedFileStorage(store, lambda _: b"3" * 32).get(key)


# --- Case keys ---------------------------------------------------------------


def test_only_members_can_open_files_and_each_case_has_its_own_key(repo, store):
    content = pdf(TEXT)
    doc = repo.register_document(CASE, "a.pdf", content)
    assert repo.files(CLERK).get(doc.storage_key) == content
    assert store.get(doc.storage_key)[:1] == b"\x01"
    for stranger in (OTHER, "nobody"):
        with pytest.raises(CaseNotFoundError):
            repo.files(stranger).get(doc.storage_key)


def test_case_without_a_key_gets_one_that_is_never_replaced(repo):
    sql("UPDATE cases SET dek_wrapped = NULL WHERE case_id = %s", CASE)
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT), user_id=CLERK)
    first = sql("SELECT dek_wrapped FROM cases WHERE case_id = %s", CASE)
    with db_session(case_id=CASE, user_id=SENIOR) as conn:
        conn.execute("SELECT set_missing_case_key(%s, %s)", (CASE, b"other"))
    assert sql("SELECT dek_wrapped FROM cases WHERE case_id = %s", CASE) == first
    assert repo.files().get(doc.storage_key)[:4] == b"%PDF"

    sql("UPDATE cases SET dek_wrapped = NULL WHERE case_id = %s", CASE)
    with db_session(case_id=CASE, user_id=OTHER) as conn:
        conn.execute("SELECT set_missing_case_key(%s, %s)", (CASE, b"other"))
    assert sql("SELECT dek_wrapped FROM cases WHERE case_id = %s", CASE) == [(None,)]


# --- Deleting ----------------------------------------------------------------


def test_refused_delete_keeps_the_file_the_row_and_the_passages(repo, store):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT))
    make_worker(store).run_once()
    with pytest.raises(CasePermissionError):
        repo.delete_document(CASE, doc.doc_id, user_id=CLERK)
    with pytest.raises(CasePermissionError):
        repo.delete_case(CASE, confirm_name="State v. Storage", user_id=JUNIOR)
    assert repo.get_document(CASE, doc.doc_id).status == "done"
    assert store.exists(doc.storage_key)
    assert passages(doc.doc_id)
    assert sql("SELECT * FROM storage_deletions") == []


def test_delete_while_the_store_is_down_finishes_later(repo, store, monkeypatch):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT))
    with monkeypatch.context() as down:

        def refuse(*_):
            raise StorageUnavailableError("down")

        down.setattr(type(store), "delete_prefix", refuse)
        assert repo.delete_document(CASE, doc.doc_id)
    assert store.exists(doc.storage_key)
    assert repo.finish_planned_deletions() == 0  # not due for an hour
    sql("UPDATE storage_deletions SET delete_after = now() - interval '1 second'")
    assert repo.finish_planned_deletions() == 2
    assert not store.exists(doc.storage_key)
    assert sql("SELECT * FROM storage_deletions") == []


def test_deleting_a_case_removes_every_file_and_its_key(repo, store):
    repo.register_document(CASE, "a.pdf", pdf(TEXT))
    make_worker(store).run_once()
    repo.files().put(f"cases/{CASE}/pages/x/p0001.png", b"scan")
    repo.delete_case(CASE, confirm_name="State v. Storage")
    assert store.list_keys(f"cases/{CASE}") == []
    for table in ("cases", "case_documents", "case_document_pages", "passages", "legal_documents"):
        assert sql(f"SELECT 1 FROM {table} WHERE case_id = %s", CASE) == []


def test_clerk_marking_local_only_forgets_extractions(repo, store):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT))
    make_worker(store).run_once()
    sql(
        "INSERT INTO case_extraction_runs (run_id, case_id, model, prompt_version) VALUES (%s, %s, 'm', 'v')",
        f"{PREFIX}run", CASE,
    )
    sql(
        "INSERT INTO case_passage_extractions (extraction_id, run_id, case_id, doc_id, passage_id,"
        " passage_text_sha256, model, prompt_version, status)"
        " SELECT %s, %s, case_id, doc_id, passage_id, text_sha256, 'm', 'v', 'completed'"
        " FROM passages WHERE doc_id = %s",
        f"{PREFIX}x", f"{PREFIX}run", doc.doc_id,
    )
    repo.set_document_local_only(CASE, doc.doc_id, True, user_id=CLERK)
    assert sql("SELECT 1 FROM case_passage_extractions WHERE doc_id = %s", doc.doc_id) == []


# --- The queue ---------------------------------------------------------------


def test_worker_reads_a_document_as_the_person_who_uploaded_it(repo, store):
    page = PreExtractedPage(page_number=1, text=f"Read in the browser. {TEXT}")
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT, TEXT), browser_pages=[page], user_id=CLERK)
    worker = make_worker(store)
    assert worker.run_once() is True
    assert worker.run_once() is False
    assert repo.get_document(CASE, doc.doc_id).status == "done"
    pages = list_document_pages(CASE, doc.doc_id, user_id=SENIOR)
    assert pages[0].raw_text == page.text and len(pages) == 2
    assert passages(doc.doc_id)
    assert repo.browser_pages(CASE, doc.doc_id) == []  # used, so no longer kept


def test_worker_acts_as_the_owner_once_the_uploader_has_left(repo, store):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT), user_id=JUNIOR)
    repo.remove_member(CASE, JUNIOR)
    assert make_worker(store).run_once()
    assert repo.get_document(CASE, doc.doc_id).status == "done"


def test_closed_cases_wait(repo, store):
    repo.register_document(CASE, "a.pdf", pdf(TEXT))
    repo.close_case(CASE)
    assert make_worker(store).run_once() is False
    repo.reopen_case(CASE)
    assert make_worker(store).run_once() is True


def test_document_of_a_stopped_worker_is_taken_over_then_fails(repo, store):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT))

    def claim():
        with db_session() as conn:
            return conn.execute("SELECT claim_id FROM claim_next_document()").fetchone()

    lost = claim()[0]
    assert claim() is None
    stale = "UPDATE case_documents SET heartbeat_at = now() - interval '5 minutes' WHERE doc_id = %s"
    sql(stale, doc.doc_id)
    assert claim()[0] != lost
    # The first worker wakes up. It must not overwrite the second one's work.
    with pytest.raises(DocumentNotFoundError):
        CaseDocumentProcessor(repo, ocr_backend=NoOCR(), embedder=Embedder()).process_document(
            CASE, doc.doc_id, claim_id=lost
        )
    sql(stale, doc.doc_id)
    assert claim()
    sql(stale, doc.doc_id)
    assert claim() is None
    failed = repo.get_document(CASE, doc.doc_id)
    assert (failed.status, failed.error_message) == ("failed", "WorkerStopped")


def test_correction_waits_for_reading_and_is_indexed_without_rereading(repo, store):
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT))
    with pytest.raises(DocumentStateError):
        save_page_correction(repo, CASE, doc.doc_id, 1, "too early")
    with pytest.raises(DocumentStateError):
        repo.retry_document(CASE, doc.doc_id)
    make_worker(store).run_once()

    save_page_correction(repo, CASE, doc.doc_id, 1, "First correction of the page.", corrected_by=CLERK, user_id=CLERK)

    # A second correction arrives while the first is being indexed.
    def correct_again():
        worker._embedder.before = lambda: None
        save_page_correction(repo, CASE, doc.doc_id, 1, "Second correction of the page.", corrected_by=SENIOR)

    worker = make_worker(store, Embedder(before=correct_again))
    assert worker.run_once()
    assert repo.get_document(CASE, doc.doc_id).status == "queued"
    assert worker.run_once()
    assert repo.get_document(CASE, doc.doc_id).status == "done"
    assert "Second correction" in passages(doc.doc_id)[0]
    page = list_document_pages(CASE, doc.doc_id, user_id=SENIOR)[0]
    assert "witness saw" in page.raw_text  # the original stays


def test_document_deleted_or_marked_local_only_while_it_is_indexed(repo, store):
    gone = repo.register_document(CASE, "a.pdf", pdf(TEXT))
    assert make_worker(store, Embedder(before=lambda: repo.delete_document(CASE, gone.doc_id))).run_once()
    assert passages(gone.doc_id) == []
    assert sql("SELECT 1 FROM legal_documents WHERE doc_id = %s", gone.doc_id) == []

    private = repo.register_document(CASE, "b.pdf", pdf(TEXT))
    hide = Embedder(before=lambda: repo.set_document_local_only(CASE, private.doc_id, True))
    assert make_worker(store, hide).run_once()
    assert sql("SELECT DISTINCT is_local_only FROM passages WHERE doc_id = %s", private.doc_id) == [(True,)]


def test_failed_document_can_be_tried_again_and_keeps_the_browser_text(repo, store):
    page = PreExtractedPage(page_number=1, text=f"Browser text. {TEXT}")
    doc = repo.register_document(CASE, "a.pdf", pdf(TEXT), browser_pages=[page])

    def fail():
        raise RuntimeError(uuid.uuid4().hex)

    make_worker(store, Embedder(before=fail)).run_once()
    assert repo.get_document(CASE, doc.doc_id).status == "failed"
    repo.retry_document(CASE, doc.doc_id, user_id=CLERK)
    make_worker(store).run_once()
    assert repo.get_document(CASE, doc.doc_id).status == "done"
    assert list_document_pages(CASE, doc.doc_id, user_id=SENIOR)[0].raw_text == page.text
