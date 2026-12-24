"""FileStorage protocol and safe storage-key helpers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class StorageUnavailableError(Exception):
    """The object store could not be reached or refused the request. Trying again may work."""


class StorageCorruptError(Exception):
    """A stored file is not what was written, or was written under another case's key."""


def validate_storage_key(key: str) -> str:
    """Validate and normalize a relative POSIX-style object storage key."""
    if not isinstance(key, str):
        raise ValueError("Storage key must be a string.")
    if not key or not key.strip():
        raise ValueError("Storage key must not be empty.")
    if "\x00" in key:
        raise ValueError("Storage key must not contain null bytes.")
    if "\\" in key:
        raise ValueError("Storage key must use forward slashes ('/'), not backslashes.")
    if key.startswith("/"):
        raise ValueError("Storage key must be relative (must not start with '/').")

    parts = key.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(f"Invalid path segment in storage key: {key!r}")
    return key


def _sanitize_key_segment(value: str, label: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{label} must not be empty.")
    cleaned = value.strip()
    if any(ch in cleaned for ch in ("/", "\\", "\x00")) or cleaned in (".", ".."):
        raise ValueError(f"Invalid {label} for storage key: {value!r}")
    return cleaned


def make_doc_storage_key(case_id: str, doc_id: str, ext: str) -> str:
    """Build canonical storage key: `cases/{case_id}/docs/{doc_id}{ext}`."""
    safe_case = _sanitize_key_segment(case_id, "case_id")
    safe_doc = _sanitize_key_segment(doc_id, "doc_id")
    safe_ext = (ext or "").strip().lower()
    if safe_ext and not safe_ext.startswith("."):
        safe_ext = f".{safe_ext}"
    if any(ch in safe_ext for ch in ("/", "\\", "\x00", "..")):
        raise ValueError(f"Invalid file extension for storage key: {ext!r}")
    return validate_storage_key(f"cases/{safe_case}/docs/{safe_doc}{safe_ext}")


def make_page_image_key(case_id: str, doc_id: str, page_number: int) -> str:
    """Build canonical page image key: `cases/{case_id}/pages/{doc_id}/p0001.png`."""
    safe_case = _sanitize_key_segment(case_id, "case_id")
    safe_doc = _sanitize_key_segment(doc_id, "doc_id")
    if page_number < 1:
        raise ValueError("page_number must be >= 1.")
    return validate_storage_key(f"cases/{safe_case}/pages/{safe_doc}/p{page_number:04d}.png")


@runtime_checkable
class FileStorage(Protocol):
    """Minimal object storage contract, implemented by the local folder and by Garage.

    `delete_prefix("a/b")` removes the object `a/b` and everything under `a/b/`.
    """

    def put(self, key: str, data: bytes, *, content_type: str | None = None) -> str: ...

    def get(self, key: str) -> bytes: ...

    def delete(self, key: str) -> bool: ...

    def exists(self, key: str) -> bool: ...

    def delete_prefix(self, prefix: str) -> int: ...

    def list_keys(self, prefix: str) -> list[str]: ...
