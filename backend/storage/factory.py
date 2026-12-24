"""Factory returning the configured FileStorage backend."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from backend.storage.base import FileStorage
from backend.storage.local import LocalFileStorage

load_dotenv()


def get_file_storage(backend: str | None = None) -> FileStorage:
    """Instantiate the configured FileStorage implementation.

    Reads `STORAGE_BACKEND` (default: `local`). Docker Compose sets it to `garage`.
    Case files must go through `CaseRepository.files()`, which encrypts them first.
    """
    selected = (backend if backend is not None else os.getenv("STORAGE_BACKEND", "local")).strip().lower()
    if selected == "local":
        return LocalFileStorage()
    if selected == "garage":
        from backend.storage.garage import GarageFileStorage

        return GarageFileStorage()
    raise ValueError(f"Unsupported STORAGE_BACKEND: {selected!r} (expected 'local' or 'garage').")
