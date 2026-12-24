"""Uploading, reading, correcting and deleting case documents through the API (FR-23 to FR-30, FR-72)."""

from __future__ import annotations

import json
import tempfile

import numpy as np
import pymupdf
import pytest

from backend.cases import IngestionWorker, OCRPageResult
from backend.storage import LocalFileStorage

TEXT = "The witness saw the vehicle stop at the checkpoint before the first shot was heard."
PNG = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 40, 40), False).tobytes("png")


class Embedder:
    def encode(self, texts):
        return np.tile(np.eye(1, 1024, dtype=np.float32), (len(texts), 1))


class OCR:
    def ocr_page(self, image, *, page_number=1):
        return OCRPageResult(page_number=page_number, text="blurred words", confidence=0.4, is_handwritten=False,
                             language="en", word_boxes=[], backend_name="fake")


def pdf(text: str = TEXT) -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_textbox((50, 50, 550, 800), text)
    return doc.tobytes()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path))
    return LocalFileStorage(tmp_path)


@pytest.fixture
def work(store):
    def run():
        while IngestionWorker(store, ocr_backend=OCR(), embedder=Embedder()).run_once():
            pass

    return run


@pytest.fixture
def team(signed_in, make_case):
    owner, junior, clerk = signed_in("senior"), signed_in("junior"), signed_in("clerk")
    return owner, junior, clerk, make_case(owner, junior, clerk)


def upload(someone, case_id, content=None, name="FIR.pdf", **fields):
    return someone.browser.post(
        f"/api/cases/{case_id}/documents", files={"file": (name, content if content is not None else pdf())}, data=fields
    )


def uploaded(someone, case_id, *args, **kw) -> str:
    response = upload(someone, case_id, *args, **kw)
    assert response.status_code == 201, response.text
    return f"/api/cases/{case_id}/documents/{response.json()['doc_id']}"


def actions(db, case_id):
    return [r["action"] for r in db.execute("SELECT action FROM audit_log WHERE case_id = %s ORDER BY id", (case_id,))]


def test_upload_read_and_download(team, work, store, db):
    owner, _, clerk, case_id = team
    pages = [{"page_number": 1, "text": f"From the browser.\x00 {TEXT}",
              "word_boxes": [{"text": "From", "bbox": [0.1, 0.1, 0.2, 0.12]}]}]
    content = pdf()
    url = uploaded(clerk, case_id, content, "../এজাহার ১.pdf", doc_type="fir", local_only="true", pages=json.dumps(pages))
    listed = owner.browser.get(f"/api/cases/{case_id}/documents").json()
    assert [(d["filename"], d["doc_type"], d["status"], d["local_only"], d["problem"]) for d in listed] == [
        ("এজাহার ১.pdf", "fir", "queued", True, None)
    ]
    work()
    seen = owner.browser.get(url).json()
    assert (seen["status"], seen["page_count"], seen["uploaded_by_name"]) == ("done", 1, clerk.name)
    assert "storage_key" not in seen
    page = owner.browser.get(f"{url}/pages/1").json()
    assert page["raw_text"].startswith("From the browser. ") and page["has_image"] is False
    assert "page_image_key" not in page
    assert owner.browser.get(f"{url}/pages/1/image").status_code == 404

    file = owner.browser.get(f"{url}/file")
    assert file.content == content and file.headers["content-type"] == "application/pdf"
    assert file.headers["content-disposition"].startswith("attachment; filename*=UTF-8''%E0")
    assert all(TEXT.encode() not in store.get(k) and b"%PDF" not in store.get(k) for k in store.list_keys("cases"))
    assert actions(db, case_id) == ["document.upload", "document.view_page", "document.download"]


def test_refused_uploads_say_why_and_keep_nothing(team, store, monkeypatch):
    owner, _, _, case_id = team
    for content, name, status, words in (
        (b"MZ program", "a.pdf", 422, "PDF, JPEG, or PNG"),
        (pdf(), "a.exe", 422, "extension"),
        (b"", "a.pdf", 422, "empty"),
    ):
        response = upload(owner, case_id, content, name)
        assert (response.status_code, response.json()["error"]["field"]) == (status, "file")
        assert words in response.json()["error"]["message"]
    assert upload(owner, case_id, doc_type="poem").json()["error"]["field"] == "doc_type"
    assert upload(owner, case_id, pages='[{"page_number": 0}]').status_code == 422
    assert owner.browser.post(f"/api/cases/{case_id}/documents", json={}).status_code == 422

    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setattr("backend.api.routes.documents.MAX_TEXT_LAYER_BYTES", 1000)
    for size in (1024**2 + 1, 3 * 1024**2):  # noticed after and during the transfer
        response = upload(owner, case_id, b"%PDF-" + b"x" * size)
        assert response.status_code == 413
        assert "1 MB" in response.json()["error"]["message"]
    assert owner.browser.get(f"/api/cases/{case_id}").json()["max_upload_mb"] == 1

    owner.browser.patch(f"/api/cases/{case_id}", json={"status": "closed"})
    assert upload(owner, case_id).json()["error"]["code"] == "case_closed"
    assert store.list_keys("cases") == []
    assert owner.browser.get(f"/api/cases/{case_id}/documents").json() == []


def test_an_upload_never_touches_the_disk_unencrypted(team, monkeypatch):
    owner, _, _, case_id = team

    def refuse(*_a, **_k):
        raise AssertionError("a temporary file was created")

    monkeypatch.setattr(tempfile, "TemporaryFile", refuse)
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", refuse)
    uploaded(owner, case_id, b"%PDF-" + b"x" * 3 * 1024**2)


def test_scan_is_reviewed_corrected_and_searchable(team, work, db):
    owner, junior, clerk, case_id = team
    url = uploaded(clerk, case_id, PNG, "scan.png")
    assert clerk.browser.put(f"{url}/pages/1", json={"text": "too early"}).status_code == 404  # no page yet
    work()
    seen = clerk.browser.get(url).json()
    assert seen["status"] == "needs_review"
    assert [(p["page_number"], p["needs_review"], p["corrected"]) for p in seen["pages"]] == [(1, True, False)]
    image = clerk.browser.get(f"{url}/pages/1/image")
    assert image.headers["content-type"] == "image/png" and image.content[:4] == b"\x89PNG"

    before = db.execute("SELECT count(*) AS n FROM notifications").fetchone()
    assert clerk.browser.put(f"{url}/pages/1", json={"text": "GD entry 1088 is blank."}).status_code == 204
    assert clerk.browser.get(url).json()["status"] == "queued"
    work()
    seen = junior.browser.get(url).json()
    assert seen["status"] == "done" and seen["pages"][0]["corrected"]
    page = junior.browser.get(f"{url}/pages/1").json()
    assert (page["raw_text"], page["corrected_text"]) == ("blurred words", "GD entry 1088 is blank.")
    assert "1088" in db.execute("SELECT text FROM passages WHERE case_id = %s", (case_id,)).fetchone()["text"]
    assert db.execute("SELECT count(*) AS n FROM notifications").fetchone() == before


def test_changing_type_and_local_only(team, work, db):
    owner, _, clerk, case_id = team
    url = uploaded(clerk, case_id)
    work()
    assert clerk.browser.patch(url, json={"doc_type": "charge_sheet", "local_only": True}).status_code == 204
    assert clerk.browser.patch(url, json={"doc_type": "poem"}).status_code == 422
    work()
    seen = owner.browser.get(url).json()
    assert (seen["doc_type"], seen["local_only"], seen["status"]) == ("charge_sheet", True, "done")
    row = db.execute("SELECT is_local_only, citation_display FROM passages WHERE case_id = %s", (case_id,)).fetchone()
    assert row["is_local_only"] and "Charge Sheet" in row["citation_display"]


def test_failures_are_explained_and_retried(team, work, db):
    _, _, clerk, case_id = team
    url = uploaded(clerk, case_id, b"%PDF-1.4 not really")
    assert clerk.browser.post(f"{url}/retry").json()["error"]["code"] == "document_busy"
    work()
    seen = clerk.browser.get(url).json()
    assert (seen["status"], seen["problem"]) == ("failed", "The file is damaged or is not a real PDF.")
    assert "error_message" not in seen
    assert clerk.browser.post(f"{url}/retry").status_code == 204
    assert clerk.browser.get(url).json()["problem"] is None

    locked = pymupdf.open(stream=pdf())
    secret = locked.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    url = uploaded(clerk, case_id, secret)
    work()
    assert "password" in clerk.browser.get(url).json()["problem"]


def test_delete_is_for_advocates_and_complete(team, work, store, db):
    owner, junior, clerk, case_id = team
    url = uploaded(clerk, case_id, PNG, "scan.png")
    work()
    refused = clerk.browser.delete(url)
    assert (refused.status_code, refused.json()["error"]["code"]) == (403, "forbidden")
    assert clerk.browser.get(f"{url}/file").content == PNG
    assert junior.browser.delete(url).status_code == 204
    assert junior.browser.delete(url).status_code == 404
    assert store.list_keys("cases") == []
    assert db.execute("SELECT 1 FROM passages WHERE case_id = %s", (case_id,)).fetchone() is None
    assert actions(db, case_id)[-1] == "document.delete"


def test_deleting_a_document_flags_the_arguments_that_used_it(team, work, db):
    owner, _, _, case_id = team
    url, other = uploaded(owner, case_id), uploaded(owner, case_id, pdf("Another record. " + TEXT))
    work()
    doc_id = url.rsplit("/", 1)[1]
    passage, kept = (
        db.execute("SELECT passage_id FROM passages WHERE doc_id = %s", (u.rsplit("/", 1)[1],)).fetchone()["passage_id"]
        for u in (url, other)
    )
    db.execute(
        "INSERT INTO case_analysis_versions (version_id, case_id, version_number, trigger_kind)"
        " VALUES ('v', %s, 1, 'full_research')", (case_id,)
    )
    for argument, targets in {"only": [passage], "both": [passage, kept], "neither": [kept]}.items():
        db.execute(
            "INSERT INTO case_arguments (argument_id, case_id, version_id, side, title, summary)"
            " VALUES (%s, %s, 'v', 'defence', 't', 's')", (argument, case_id))
        for target in targets:
            db.execute(
                "INSERT INTO argument_premise_links (case_id, version_id, argument_id, rel_type, target_type, target_id)"
                " VALUES (%s, 'v', %s, 'RELIES_ON', 'passage', %s)", (case_id, argument, target))
    assert owner.browser.delete(url).status_code == 204
    rows = db.execute("SELECT argument_id, impact_status, affected_by_premise_ids AS ids FROM case_arguments").fetchall()
    assert {r["argument_id"]: (r["impact_status"], r["ids"]) for r in rows} == {
        "only": ("compromised", [passage]), "both": ("weakened", [passage]), "neither": ("unaffected", []),
    }
    assert db.execute("SELECT count(*) AS n FROM notifications WHERE kind = 'arguments_flagged'").fetchone()["n"] == 4
    assert db.execute("SELECT 1 FROM case_documents WHERE doc_id = %s", (doc_id,)).fetchone() is None


def test_deleting_a_case_needs_its_name_and_its_owner(team, work, store, db):
    owner, junior, _, case_id = team
    uploaded(junior, case_id)
    work()
    url = f"/api/cases/{case_id}"
    assert junior.browser.request("DELETE", url, json={"name": "State v. Test"}).status_code == 403
    wrong = owner.browser.request("DELETE", url, json={"name": "State v. Tast"})
    assert (wrong.status_code, wrong.json()["error"]["field"]) == (422, "name")
    assert store.list_keys("cases")
    assert owner.browser.request("DELETE", url, json={"name": "State v. Test"}).status_code == 204
    assert store.list_keys("cases") == []
    assert owner.browser.get(url).status_code == 404
    assert actions(db, case_id)[-1] == "case.delete"


def test_store_problems_are_reported_without_detail(team, monkeypatch, store):
    owner, _, _, case_id = team
    url = uploaded(owner, case_id)
    key = store.list_keys("cases")[0]
    store.put(key, store.get(key)[:-1])
    assert owner.browser.get(f"{url}/file").json()["error"]["code"] == "file_damaged"
    monkeypatch.setenv("STORAGE_BACKEND", "garage")
    for name, value in {"ENDPOINT": "http://127.0.0.1:9", "ACCESS_KEY": "x", "SECRET_KEY": "x"}.items():
        monkeypatch.setenv(f"GARAGE_{name}", value)
    assert owner.browser.get(f"{url}/file").status_code == 503
    assert upload(owner, case_id).json()["error"]["code"] == "storage_unavailable"
