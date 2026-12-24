"""Makes the backups that the Admin asks for: python -m backend.backup.run_service"""

from __future__ import annotations

import errno
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.api.config import get_settings
from backend.backup.archive import write_backup
from backend.backup.stream import BackupError
from backend.db.connection import admin_connection
from backend.storage import FileStorage, StorageUnavailableError, get_file_storage

IDLE_SECONDS = 5
MIN_PASSPHRASE = 16

logger = logging.getLogger("justitia.backup")


def backup_dir() -> Path:
    return Path(os.getenv("BACKUP_DIR", "").strip() or "data/backups")


def passphrase() -> str:
    value = os.getenv("BACKUP_PASSPHRASE", "")
    if len(value) < MIN_PASSPHRASE:
        raise BackupError(f"BACKUP_PASSPHRASE is not set, or is shorter than {MIN_PASSPHRASE} characters.")
    return value


def make_backup(storage: FileStorage) -> Path:
    secret, folder = passphrase(), backup_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"justitia-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.backup"
    partial = path.with_suffix(".partial")
    try:
        with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as target:
            write_backup(target, storage, secret)
            target.flush()
            os.fsync(target.fileno())
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def delete_old_backups(newest: Path) -> None:
    """Deleted cases live on in backups, so old ones go. Runs only after a new one succeeded."""
    days = float(os.getenv("BACKUP_KEEP_DAYS", "").strip() or 30)
    for path in newest.parent.glob("justitia-*.backup"):
        if path != newest and path.stat().st_mtime < time.time() - days * 86400:
            path.unlink()


def _reason(exc: Exception) -> str:
    if isinstance(exc, BackupError):
        return str(exc)
    if isinstance(exc, StorageUnavailableError):
        return "The file store did not answer."
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "The backup disk is full."
    if isinstance(exc, OSError):
        return "The backup folder cannot be written to."
    return "The backup stopped unexpectedly. The server log has the details."


def run_once(storage: FileStorage | None = None) -> bool:
    """Make the backup that is waiting, if any."""
    with admin_connection(autocommit=True) as conn:
        row = conn.execute("UPDATE backup_runs SET status = 'running' WHERE status = 'queued' RETURNING id").fetchone()
    if row is None:
        return False
    try:
        path = make_backup(storage or get_file_storage())
        result = {"status": "finished", "file_name": path.name, "size_bytes": path.stat().st_size, "error": None}
        delete_old_backups(path)
    except Exception as exc:
        result = {"status": "failed", "file_name": None, "size_bytes": None, "error": _reason(exc)}
        logger.error(json.dumps({"event": "backup_failed", "error_type": type(exc).__name__}))
    with admin_connection(autocommit=True) as conn:
        conn.execute(
            "UPDATE backup_runs SET status = %(status)s, file_name = %(file_name)s, size_bytes = %(size_bytes)s,"
            " error = %(error)s, finished_at = now() WHERE id = %(id)s",
            {**result, "id": row[0]},
        )
    return True


def fail_interrupted() -> None:
    """Only this service runs backups, so one still marked running when it starts was cut off."""
    with admin_connection(autocommit=True) as conn:
        conn.execute(
            "UPDATE backup_runs SET status = 'failed', finished_at = now(), error = 'The backup was interrupted.'"
            " WHERE status = 'running'"
        )
    for partial in backup_dir().glob("justitia-*.partial"):
        partial.unlink()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    get_settings()  # refuse to start without a valid master key
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    fail_interrupted()
    while True:
        try:
            if run_once():
                continue
        except Exception as exc:  # the database is away; keep trying
            logger.error(json.dumps({"event": "backup_service_error", "error_type": type(exc).__name__}))
        time.sleep(IDLE_SECONDS)


if __name__ == "__main__":
    main()
