"""Garage (S3-compatible) implementation of FileStorage: one private bucket for every case."""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from backend.storage.base import StorageUnavailableError, validate_storage_key

_DELETE_BATCH = 1000  # the S3 limit for one DeleteObjects call


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set when STORAGE_BACKEND is garage. See .env.example.")
    return value


@lru_cache
def _client(endpoint: str, access_key: str, secret_key: str):
    """Shared by every request: a client is slow to make, and safe to use from many threads."""
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="garage",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            s3={"addressing_style": "path"},
            connect_timeout=5,
            read_timeout=60,
            retries={"mode": "standard", "total_max_attempts": 3},
            max_pool_connections=20,
        ),
    )


@contextmanager
def _garage_errors(key: str) -> Iterator[None]:
    try:
        yield
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            raise FileNotFoundError(f"Storage object not found: {key!r}") from None
        raise StorageUnavailableError(f"Garage refused the request: {code}") from exc
    except BotoCoreError as exc:
        raise StorageUnavailableError(f"Garage could not be reached: {type(exc).__name__}") from exc


class GarageFileStorage:
    """Stores objects in the bucket Garage creates at start-up (see docker-compose.yml)."""

    def __init__(self) -> None:
        self.bucket = os.getenv("GARAGE_BUCKET", "").strip() or "justitia-cases"
        self._s3 = _client(
            os.getenv("GARAGE_ENDPOINT", "").strip() or "http://127.0.0.1:3900",
            _required("GARAGE_ACCESS_KEY"),
            _required("GARAGE_SECRET_KEY"),
        )

    def put(self, key: str, data: bytes, *, content_type: str | None = None) -> str:
        safe_key = validate_storage_key(key)
        with _garage_errors(safe_key):
            self._s3.put_object(
                Bucket=self.bucket,
                Key=safe_key,
                Body=data,
                ContentType=content_type or "application/octet-stream",
            )
        return safe_key

    def get(self, key: str) -> bytes:
        safe_key = validate_storage_key(key)
        with _garage_errors(safe_key):
            return self._s3.get_object(Bucket=self.bucket, Key=safe_key)["Body"].read()

    def exists(self, key: str) -> bool:
        safe_key = validate_storage_key(key)
        try:
            with _garage_errors(safe_key):
                self._s3.head_object(Bucket=self.bucket, Key=safe_key)
        except FileNotFoundError:
            return False
        return True

    def delete(self, key: str) -> bool:
        if not self.exists(key):
            return False
        with _garage_errors(key):
            self._s3.delete_object(Bucket=self.bucket, Key=key)
        return True

    def delete_prefix(self, prefix: str) -> int:
        clean = validate_storage_key(prefix.rstrip("/"))
        keys = self.list_keys(clean)
        if self.exists(clean):
            keys.append(clean)
        for start in range(0, len(keys), _DELETE_BATCH):
            batch = [{"Key": k} for k in keys[start : start + _DELETE_BATCH]]
            with _garage_errors(clean):
                result = self._s3.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True}
                )
            if result.get("Errors"):
                raise StorageUnavailableError(f"Garage kept {len(result['Errors'])} objects.")
        return len(keys)

    def list_keys(self, prefix: str) -> list[str]:
        clean = validate_storage_key(prefix.rstrip("/"))
        with _garage_errors(clean):
            pages = self._s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=f"{clean}/"
            )
            return [item["Key"] for page in pages for item in page.get("Contents", [])]
