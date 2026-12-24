"""A file encrypted in chunks with a passphrase, so its size does not matter.

Layout: magic, 16-byte salt, then 1 MiB chunks, each with its 16-byte AES-256-GCM tag. The key
comes from the passphrase and the salt through Argon2id. A chunk's nonce is its number and
whether it is the last, so chunks cannot be reordered, dropped or cut off unnoticed.
"""

from __future__ import annotations

import io
import secrets
from typing import BinaryIO

from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"JUSTITIA-BACKUP-1\n"
_CHUNK = 1024 * 1024
_TAG = 16


class BackupError(Exception):
    """A reason a person can act on. The message is shown to the Admin."""


def _cipher(passphrase: str, salt: bytes) -> AESGCM:
    key = hash_secret_raw(
        passphrase.encode(), salt, time_cost=3, memory_cost=256 * 1024, parallelism=4, hash_len=32, type=Type.ID
    )
    return AESGCM(key)


def _nonce(number: int, last: bool) -> bytes:
    return number.to_bytes(11, "big") + bytes([last])


class EncryptedWriter(io.RawIOBase):
    """Write-only. Only `finish()` makes the file complete, so an aborted backup cannot be restored."""

    def __init__(self, target: BinaryIO, passphrase: str) -> None:
        salt = secrets.token_bytes(16)
        self._target = target
        self._cipher = _cipher(passphrase, salt)
        self._buffer = bytearray()
        self._number = 0
        target.write(MAGIC + salt)

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self._buffer += data
        while len(self._buffer) > _CHUNK:  # the rest may be the last chunk
            self._seal(bytes(self._buffer[:_CHUNK]), last=False)
            del self._buffer[:_CHUNK]
        return len(data)

    def finish(self) -> None:
        self._seal(bytes(self._buffer), last=True)

    def _seal(self, chunk: bytes, *, last: bool) -> None:
        self._target.write(self._cipher.encrypt(_nonce(self._number, last), chunk, MAGIC))
        self._number += 1


class EncryptedReader(io.RawIOBase):
    def __init__(self, source: BinaryIO, passphrase: str) -> None:
        if source.read(len(MAGIC)) != MAGIC:
            raise BackupError("This is not a Justitia backup.")
        self._source = source
        self._cipher = _cipher(passphrase, source.read(16))
        self._next = source.read(_CHUNK + _TAG)
        self._plain = b""
        self._number = 0
        self._done = False

    def readable(self) -> bool:
        return True

    def readinto(self, target) -> int:
        while not self._plain and not self._done:
            chunk, self._next = self._next, self._source.read(_CHUNK + _TAG)
            self._done = not self._next
            try:
                self._plain = self._cipher.decrypt(_nonce(self._number, self._done), chunk, MAGIC)
            except InvalidTag:
                raise BackupError(
                    "The passphrase is wrong." if self._number == 0 else "The backup file is damaged or incomplete."
                ) from None
            self._number += 1
        size = min(len(target), len(self._plain))
        target[:size] = self._plain[:size]
        self._plain = self._plain[size:]
        return size
