"""Encrypts every case file with its case's own key before it reaches the store (NFR-03).

Stored bytes: one format byte, a 12-byte random nonce, then AES-256-GCM output. The storage
key is authenticated too, so a file copied over another document's key does not open.
"""

from __future__ import annotations

import secrets
import threading
from typing import Callable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from backend.storage.base import FileStorage, StorageCorruptError, validate_storage_key

_FORMAT = b"\x01"
_NONCE_BYTES = 12

# A file is in memory two or three times while it is encrypted and sent, so only a few at once.
_heavy = threading.BoundedSemaphore(4)


def _case_id_of(key: str) -> str:
    parts = validate_storage_key(key).split("/")
    if len(parts) < 3 or parts[0] != "cases":
        raise ValueError(f"Not a case file key: {key!r}")
    return parts[1]


class EncryptedFileStorage:
    """A FileStorage for keys under `cases/<case_id>/`. `case_key` returns that case's data key."""

    def __init__(self, inner: FileStorage, case_key: Callable[[str], bytes]) -> None:
        self._inner = inner
        self._case_key = case_key

    def put(self, key: str, data: bytes, *, content_type: str | None = None) -> str:
        del content_type  # The store only ever sees unreadable bytes.
        cipher = AESGCM(self._case_key(_case_id_of(key)))
        nonce = secrets.token_bytes(_NONCE_BYTES)
        with _heavy:
            sealed = b"".join((_FORMAT, nonce, cipher.encrypt(nonce, data, key.encode())))
            return self._inner.put(key, sealed, content_type="application/octet-stream")

    def get(self, key: str) -> bytes:
        cipher = AESGCM(self._case_key(_case_id_of(key)))
        with _heavy:
            sealed = self._inner.get(key)
            if sealed[:1] != _FORMAT:
                raise StorageCorruptError(f"Unknown file format: {key!r}")
            body = memoryview(sealed)[1:]
            try:
                return cipher.decrypt(bytes(body[:_NONCE_BYTES]), body[_NONCE_BYTES:], key.encode())
            except InvalidTag:
                raise StorageCorruptError(f"File failed its integrity check: {key!r}") from None

    def delete(self, key: str) -> bool:
        return self._inner.delete(key)

    def exists(self, key: str) -> bool:
        return self._inner.exists(key)

    def delete_prefix(self, prefix: str) -> int:
        return self._inner.delete_prefix(prefix)

    def list_keys(self, prefix: str) -> list[str]:
        return self._inner.list_keys(prefix)
