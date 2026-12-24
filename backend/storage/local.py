"""Local filesystem implementation of FileStorage (atomic writes, path containment)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from backend.storage.base import validate_storage_key


class LocalFileStorage:
    """Stores case artifacts under a local root directory."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        raw_root = root_dir if root_dir is not None else os.getenv("LOCAL_STORAGE_DIR", "data/case_storage")
        self.root_dir = Path(raw_root).resolve()

    def _resolve_key(self, key: str) -> Path:
        safe_key = validate_storage_key(key)
        target = (self.root_dir / Path(*safe_key.split("/"))).resolve()
        if not target.is_relative_to(self.root_dir):
            raise ValueError(f"Storage key escapes root directory: {key!r}")
        return target

    def _prune_empty_parents(self, directory: Path) -> None:
        current = directory
        while current != self.root_dir and current.is_relative_to(self.root_dir):
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent

    def put(self, key: str, data: bytes, *, content_type: str | None = None) -> str:
        del content_type  # Local backend stores raw bytes only; MIME is persisted in Postgres.
        safe_key = validate_storage_key(key)
        target = self._resolve_key(safe_key)
        target.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return safe_key

    def get(self, key: str) -> bytes:
        target = self._resolve_key(key)
        if not target.is_file():
            raise FileNotFoundError(f"Storage object not found: {key!r}")
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve_key(key).is_file()

    def delete(self, key: str) -> bool:
        target = self._resolve_key(key)
        if not target.exists():
            return False
        if not target.is_file():
            raise IsADirectoryError(f"Storage key points to a directory, not a file: {key!r}")
        target.unlink()
        self._prune_empty_parents(target.parent)
        return True

    def delete_prefix(self, prefix: str) -> int:
        clean_prefix = prefix.rstrip("/")
        target = self._resolve_key(clean_prefix)
        if not target.exists():
            return 0

        removed = 0
        if target.is_file():
            target.unlink()
            self._prune_empty_parents(target.parent)
            return 1

        # Walk bottom-up to delete files first and remove empty subdirectories.
        for dirpath, dirnames, filenames in os.walk(target, topdown=False):
            dp = Path(dirpath)
            for fname in filenames:
                (dp / fname).unlink()
                removed += 1
            for dname in dirnames:
                try:
                    (dp / dname).rmdir()
                except OSError:
                    pass
        try:
            target.rmdir()
        except OSError:
            pass
        self._prune_empty_parents(target.parent)
        return removed

    def list_keys(self, prefix: str) -> list[str]:
        root = self._resolve_key(prefix.rstrip("/"))
        return sorted(
            path.relative_to(self.root_dir).as_posix()
            for path in root.rglob("*")
            if path.is_file() and not path.name.startswith(".tmp_")
        )
