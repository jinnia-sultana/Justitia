"""What is in a backup: every table as Postgres copies it, and every stored case file.

Case files stay encrypted with their case's key inside the backup. The master key, which opens
those keys, is not in it: restoring needs the same JUSTITIA_MASTER_KEY.
"""

from __future__ import annotations

import io
import json
import tarfile
from datetime import datetime, timezone
from itertools import groupby
from typing import BinaryIO, Iterator

import psycopg
from psycopg import sql

from backend.api.security import master_key_check
from backend.backup.stream import BackupError, EncryptedReader, EncryptedWriter
from backend.db.connection import admin_connection
from backend.storage.base import FileStorage

_PART = 8 * 1024 * 1024
# Sessions would sign people in again after a restore; the others describe the installation itself.
_LEFT_OUT = ("schema_migrations", "sessions", "backup_runs")


def _tables(conn: psycopg.Connection) -> dict[str, list[str]]:
    rows = conn.execute(
        """
        SELECT c.relname, array_agg(a.attname::text ORDER BY a.attnum)
        FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'r' AND a.attnum > 0
          AND NOT a.attisdropped AND a.attgenerated = '' AND c.relname <> ALL(%s)
        GROUP BY c.relname ORDER BY c.relname
        """,
        (list(_LEFT_OUT),),
    ).fetchall()
    return dict(rows)


def _copy(table: str, columns: list[str], direction: str) -> sql.Composed:
    return sql.SQL("COPY {} ({}) {} (FORMAT binary)").format(
        sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns)), sql.SQL(direction)
    )


def _parts(copy: psycopg.Copy) -> Iterator[bytes]:
    part = bytearray()
    for data in copy:
        part += data
        if len(part) >= _PART:
            yield bytes(part)
            part.clear()
    if part:
        yield bytes(part)


def write_backup(target: BinaryIO, storage: FileStorage, passphrase: str) -> None:
    writer = EncryptedWriter(target, passphrase)
    with tarfile.open(fileobj=writer, mode="w|", format=tarfile.PAX_FORMAT) as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        # One snapshot for all tables, while people keep working.
        with admin_connection() as conn:
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            conn.read_only = True
            tables = _tables(conn)
            manifest = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "tables": tables,
                "master_key_check": master_key_check(),
            }
            add("manifest.json", json.dumps(manifest).encode())
            for table, columns in tables.items():
                with conn.cursor() as cur, cur.copy(_copy(table, columns, "TO STDOUT")) as copy:
                    for number, part in enumerate(_parts(copy)):
                        add(f"tables/{table}/{number:08d}", part)
        # Files after the tables: a file is stored before its row, so none can be missing.
        for key in storage.list_keys("cases"):
            try:
                add(f"files/{key}", storage.get(key))
            except FileNotFoundError:
                pass  # deleted since the listing
    writer.finish()


def _check(conn: psycopg.Connection, manifest: dict) -> None:
    if manifest["master_key_check"] != master_key_check():
        raise BackupError("JUSTITIA_MASTER_KEY is not the key this backup was made with.")
    if manifest["tables"] != _tables(conn):
        raise BackupError("This backup is from another version of Justitia. Install that version, then restore.")
    if conn.execute("SELECT EXISTS (SELECT 1 FROM users) OR EXISTS (SELECT 1 FROM cases)").fetchone()[0]:
        raise BackupError("This installation already has users or cases. Restore into an empty one.")


def _reset_sequences(conn: psycopg.Connection, tables: dict[str, list[str]]) -> None:
    for table, columns in tables.items():
        for column in columns:
            sequence = conn.execute("SELECT pg_get_serial_sequence(%s, %s)", (table, column)).fetchone()[0]
            if sequence:
                query = sql.SQL("SELECT setval(%s, COALESCE(max({}), 0) + 1, FALSE) FROM {}")
                conn.execute(query.format(sql.Identifier(column), sql.Identifier(table)), (sequence,))


def _table_of(member: tarfile.TarInfo) -> str | None:
    kind, name, *_ = member.name.split("/")
    return name if kind == "tables" else None


def restore_backup(source: BinaryIO, storage: FileStorage, passphrase: str) -> dict:
    """Fill an empty installation. The database changes only if the whole file could be read."""
    reader = io.BufferedReader(EncryptedReader(source, passphrase), _PART)
    files = 0
    with admin_connection() as conn, tarfile.open(fileobj=reader, mode="r|") as tar:
        members = iter(tar)
        manifest = json.loads(tar.extractfile(next(members)).read())
        tables: dict[str, list[str]] = manifest["tables"]
        _check(conn, manifest)
        # The rows were checked when they were first written: skip triggers and foreign keys.
        conn.execute("SET LOCAL session_replication_role = replica")
        conn.execute(sql.SQL("TRUNCATE {}, sessions, backup_runs").format(sql.SQL(", ").join(map(sql.Identifier, tables))))
        for table, parts in groupby(members, key=_table_of):
            if table is None:
                for part in parts:
                    storage.put(part.name.removeprefix("files/"), tar.extractfile(part).read())
                    files += 1
            else:
                with conn.cursor() as cur, cur.copy(_copy(table, tables[table], "FROM STDIN")) as copy:
                    for part in parts:
                        copy.write(tar.extractfile(part).read())
        while reader.read(_PART):  # so that a cut-off file is noticed before the commit
            pass
        _reset_sequences(conn, tables)
        conn.commit()
    return {"created_at": manifest["created_at"], "files": files}
