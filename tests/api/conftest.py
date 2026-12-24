"""A separate database for the API tests, and people who can sign in to it."""

from __future__ import annotations

import os
import re
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from backend.api.routes.auth import limiter
from backend.db import connection
from backend.db.migrate import run_migrations
from tests.api.people import Person

TEST_DB = f"justitia_api_test_{os.getpid()}"  # test files can run side by side


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


@pytest.fixture(scope="session")
def _database():
    admin_url, app_url = connection.get_admin_database_url(), connection.get_database_url()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    patch = pytest.MonkeyPatch()
    patch.setenv("DATABASE_ADMIN_URL", _with_db(admin_url, TEST_DB))
    patch.setenv("DATABASE_URL", _with_db(app_url, TEST_DB))
    connection.close_pool()
    # The app role belongs to the whole server, so two runs must not set it up at once.
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_api_test'))")
        run_migrations()
    yield
    connection.close_pool()
    patch.undo()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(TEST_DB)))


@pytest.fixture(autouse=True)
def _clean(_database):
    limiter.enabled = False
    with connection.admin_connection() as conn, conn.transaction():
        conn.execute("TRUNCATE users, invitations, sessions, audit_log, cases, passages, legal_documents CASCADE")


@pytest.fixture
def db():
    """Superuser connection, for arranging and checking state behind the API's back."""
    with connection.admin_connection(autocommit=True) as conn:
        conn.row_factory = dict_row
        yield conn


@pytest.fixture
def outbox(monkeypatch):
    """Emails instead of an SMTP server: a list of (to, body). Set .error to fail delivery."""

    class Outbox(list):
        error: Exception | None = None

        def token(self) -> str:
            return re.search(r"/(?:invite|reset)/(\S+)", self[-1][1]).group(1)

    box = Outbox()

    def send(to: str, subject: str, body: str) -> None:
        if box.error:
            raise box.error
        box.append((to, body))

    monkeypatch.setattr("backend.api.mail._send", send)
    return box


@pytest.fixture
def person(db):
    return lambda role, name=None: Person(db, role, name)


@pytest.fixture
def signed_in(person):
    """signed_in("senior") -> a Person whose .browser has a live session."""

    def make(role: str, name: str | None = None) -> Person:
        someone = person(role, name)
        someone.sign_in()
        return someone

    return make


@pytest.fixture
def make_case(db):
    def make(owner: Person, *members: Person, name: str = "State v. Test") -> str:
        case_id = db.execute(
            "INSERT INTO cases (case_id, name, owner_user_id) VALUES (gen_random_uuid()::text, %s, %s) RETURNING case_id",
            (name, owner.id),
        ).fetchone()["case_id"]
        for member in members:
            db.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, member.id))
        return case_id

    return make


@pytest.fixture
def add_document(db):
    def add(case_id: str, status: str = "done", filename: str = "fir.pdf", review_pages: int = 0) -> str:
        doc_id = db.execute(
            "INSERT INTO case_documents (doc_id, case_id, filename, mime_type, file_size_bytes, sha256, storage_key, status) "
            "VALUES (gen_random_uuid()::text, %s, %s, 'application/pdf', 1, '', '', %s) RETURNING doc_id",
            (case_id, filename, status),
        ).fetchone()["doc_id"]
        for page in range(1, review_pages + 1):
            db.execute(
                "INSERT INTO case_document_pages (doc_id, case_id, page_number, raw_text, needs_review) "
                "VALUES (%s, %s, %s, 'SECRET CASE TEXT', TRUE)", (doc_id, case_id, page))
        return doc_id

    return add


