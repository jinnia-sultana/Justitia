"""An Admin backs up the installation, and it can be restored into an empty one (FR-75, NFR-13)."""

from __future__ import annotations

import io
import os
import time

import pytest

from backend.backup import run_service
from backend.backup.archive import restore_backup
from backend.backup.stream import MAGIC, BackupError, EncryptedReader, EncryptedWriter
from backend.db.connection import admin_connection
from backend.storage import LocalFileStorage
from tests.api.test_6_documents import TEXT, pdf, team, uploaded, work  # noqa: F401

PASSPHRASE = "a long backup passphrase"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setenv("BACKUP_PASSPHRASE", PASSPHRASE)
    return LocalFileStorage(tmp_path / "files")


def panel(admin) -> dict:
    return admin.browser.get("/api/dashboard").json()["panels"]["installation"]["backup"]


def empty_installation() -> None:
    with admin_connection(autocommit=True) as conn:
        conn.execute("TRUNCATE users, cases, passages, legal_documents, audit_log, backup_runs CASCADE")


def contents(db) -> dict:
    tables = [r["t"] for r in db.execute("SELECT tablename AS t FROM pg_tables WHERE schemaname = 'public'")]
    left_out = {"sessions", "backup_runs", "schema_migrations"}
    return {
        t: sorted(str(r) for r in db.execute(f"SELECT * FROM {t}").fetchall()) for t in tables if t not in left_out
    }


def test_backup_and_restore_bring_everything_back(team, work, store, signed_in, db, tmp_path, monkeypatch):  # noqa: F811
    owner, _, clerk, case_id = team
    admin = signed_in("admin")
    url = uploaded(clerk, case_id, pdf("এজাহার " + TEXT))
    work()
    assert panel(admin) == {"newest": None, "last_finished": None}
    assert admin.browser.post("/api/admin/backups").status_code == 202
    assert admin.browser.post("/api/admin/backups").json()["error"]["code"] == "backup_active"
    before = contents(db)
    assert run_service.run_once() is True
    assert run_service.run_once() is False
    seen = panel(admin)
    assert seen["newest"]["status"] == "finished"
    [path] = (tmp_path / "backups").iterdir()
    assert (path.name, path.stat().st_size) == (seen["last_finished"]["file_name"], seen["last_finished"]["size_bytes"])
    assert path.stat().st_mode & 0o077 == 0
    assert db.execute("SELECT count(*) AS n FROM notifications WHERE kind = 'backup_finished'").fetchone()["n"] == 1
    content = path.read_bytes()
    for readable in (TEXT.encode(), owner.email.encode(), case_id.encode()):
        assert readable not in content

    with open(path, "rb") as source, pytest.raises(BackupError, match="already has users"):
        restore_backup(source, store, PASSPHRASE)

    empty_installation()
    elsewhere = LocalFileStorage(tmp_path / "files2")
    with open(path, "rb") as source:
        assert restore_backup(source, elsewhere, PASSPHRASE)["files"] == 1
    assert contents(db) == before
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "files2"))
    assert owner.browser.get("/api/me").status_code == 401  # sessions are not restored
    owner.sign_in()
    assert owner.browser.get(f"{url}/file").content[:4] == b"%PDF"
    assert owner.browser.get(f"/api/cases/{case_id}").status_code == 200  # writes audit_log: sequences moved on


def test_wrong_damaged_or_foreign_backups_restore_nothing(team, store, db, tmp_path, monkeypatch):  # noqa: F811
    owner, _, _, case_id = team
    uploaded(owner, case_id)
    path = run_service.make_backup(store)
    content = path.read_bytes()
    empty_installation()

    def restore(data, passphrase=PASSPHRASE):
        restore_backup(io.BytesIO(data), LocalFileStorage(tmp_path / "x"), passphrase)

    with pytest.raises(BackupError, match="passphrase is wrong"):
        restore(content, "another long passphrase")
    with pytest.raises(BackupError, match="not a Justitia backup"):
        restore(b"something else" * 10)
    for damaged in (content[:-1], content[:-20], content[:-1] + bytes([content[-1] ^ 1])):
        with pytest.raises(BackupError):
            restore(damaged)
    monkeypatch.setattr("backend.backup.archive.master_key_check", lambda: "other")
    with pytest.raises(BackupError, match="JUSTITIA_MASTER_KEY"):
        restore(content)
    assert db.execute("SELECT count(*) AS n FROM users").fetchone()["n"] == 0


def test_long_streams_notice_missing_and_swapped_chunks():
    data = os.urandom(3 * 1024**2)
    target = io.BytesIO()
    writer = EncryptedWriter(target, PASSPHRASE)
    for start in range(0, len(data), 70_001):
        writer.write(data[start : start + 70_001])
    writer.finish()
    sealed = target.getvalue()
    assert io.BufferedReader(EncryptedReader(io.BytesIO(sealed), PASSPHRASE)).read() == data

    head, size = len(MAGIC) + 16, 1024**2 + 16
    chunks = [sealed[i : i + size] for i in range(head, len(sealed), size)]
    for wrong in (chunks[:-1], [chunks[1], chunks[0], *chunks[2:]], [*chunks, chunks[-1]]):
        with pytest.raises(BackupError):
            io.BufferedReader(EncryptedReader(io.BytesIO(sealed[:head] + b"".join(wrong)), PASSPHRASE)).read()


def test_failures_reach_the_admin_and_leave_no_partial_file(store, signed_in, tmp_path, monkeypatch):
    admin = signed_in("admin")
    monkeypatch.setenv("BACKUP_PASSPHRASE", "short")
    admin.browser.post("/api/admin/backups")
    run_service.run_once()
    assert "BACKUP_PASSPHRASE" in panel(admin)["newest"]["error"]

    monkeypatch.setenv("BACKUP_PASSPHRASE", PASSPHRASE)

    def stop(*_):
        raise RuntimeError("detail that stays in the log")

    monkeypatch.setattr(LocalFileStorage, "list_keys", stop)
    admin.browser.post("/api/admin/backups")
    run_service.run_once()
    assert panel(admin)["newest"]["error"].startswith("The backup stopped unexpectedly")
    assert list((tmp_path / "backups").iterdir()) == []

    admin.browser.post("/api/admin/backups")
    with admin_connection(autocommit=True) as conn:
        conn.execute("UPDATE backup_runs SET status = 'running' WHERE status = 'queued'")
    run_service.fail_interrupted()
    assert panel(admin)["newest"]["error"] == "The backup was interrupted."


def test_old_backups_are_deleted_after_a_new_one(store, tmp_path):
    first = run_service.make_backup(store)
    month_ago = time.time() - 31 * 86400
    old, recent = first.with_name("justitia-old.backup"), first.with_name("justitia-recent.backup")
    for path in (old, recent):
        path.write_bytes(b"x")
    other = first.with_name("notes.txt")
    other.write_bytes(b"x")
    os.utime(old, (month_ago, month_ago))
    os.utime(other, (month_ago, month_ago))
    run_service.delete_old_backups(first)
    assert {p.name for p in first.parent.iterdir()} == {first.name, recent.name, other.name}
