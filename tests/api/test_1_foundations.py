"""Phase 1 exit: no session means 401, and the database alone keeps a non-member out."""

from __future__ import annotations

from collections import defaultdict

import psycopg
import pytest

from backend.api.app import app
from backend.db.connection import db_session
from tests.api.people import Browser

PUBLIC = {
    "/api/health",
    "/api/auth/login",
    "/api/auth/2fa",
    "/api/invites/{token}",
    "/api/invites/{token}/accept",
    "/api/reset/{token}",
    "/api/reset/{token}/complete",
}
CASE_TABLES = ("cases", "case_members", "case_documents", "case_document_pages", "research_tasks")


def _routes():
    """Every (method, path) the API serves."""
    for path, operations in app.openapi()["paths"].items():
        for method in operations:
            yield method.upper(), path


def _private_routes():
    return sorted((m, p) for m, p in _routes() if p not in PUBLIC)


def test_route_listing_is_complete():
    paths = {p for _, p in _routes()}
    assert PUBLIC <= paths
    assert {"/api/dashboard", "/api/cases/{case_id}", "/api/admin/users/{user_id}"} <= paths


@pytest.mark.parametrize("method,path", _private_routes())
def test_no_session_is_401(method, path):
    response = Browser().request(method, path.replace("{notification_id}", "1"), json={})
    assert response.status_code == 401, (method, path)


@pytest.mark.parametrize("method,path", [r for r in _private_routes() if "/admin/" in r[1]])
def test_admin_routes_refuse_every_other_role(method, path, signed_in):
    for role in ("senior", "junior", "clerk"):
        assert signed_in(role).browser.request(method, path, json={}).status_code == 403


@pytest.mark.parametrize("method,path", [r for r in _private_routes() if r[1].startswith("/api/cases/{case_id}")])
def test_non_member_gets_404_on_every_case_route(method, path, signed_in, person, make_case):
    owner, member, outsider, admin = person("senior"), person("junior"), signed_in("senior"), signed_in("admin")
    case_id = make_case(owner, member)
    url = path.format_map(defaultdict(lambda: "missing", case_id=case_id, member_id=member.id))
    for someone in (outsider, admin):
        response = someone.browser.request(method, url, json={"name": "Taken over"})
        assert response.status_code == 404, (method, path, someone.role)


def test_every_case_table_has_forced_row_security(db):
    rows = db.execute(
        "SELECT c.relname, c.relrowsecurity AND c.relforcerowsecurity AS forced "
        "FROM information_schema.columns i JOIN pg_class c ON c.relname = i.table_name "
        "WHERE i.table_schema = 'public' AND i.column_name = 'case_id' AND c.relkind = 'r'"
    ).fetchall()
    assert {r["relname"] for r in rows} >= {*CASE_TABLES, "notifications", "passages", "audit_log"}
    assert [r["relname"] for r in rows if not r["forced"]] == []


@pytest.fixture
def filled_case(db, person, make_case, add_document):
    owner, clerk = person("senior"), person("clerk")
    case_id = make_case(owner, clerk)
    add_document(case_id, "needs_review", review_pages=1)
    db.execute("INSERT INTO research_tasks (case_id, started_by) VALUES (%s, %s)", (case_id, owner.id))
    return case_id, owner, clerk


def _visible(user_id, case_id) -> dict[str, int]:
    """Row counts with no API in the way: only the database decides."""
    with db_session(case_id=case_id, user_id=user_id) as conn:
        return {
            t: conn.execute(f"SELECT count(*) FROM {t} WHERE case_id = %s", (case_id,)).fetchone()[0]
            for t in CASE_TABLES
        }


def test_database_alone_hides_a_case_from_non_members(filled_case, person, db):
    case_id, owner, clerk = filled_case
    nothing = dict.fromkeys(CASE_TABLES, 0)
    assert _visible(person("senior").id, case_id) == nothing
    assert _visible(None, case_id) == nothing
    assert _visible(person("admin").id, case_id) == nothing | {"case_members": 2}
    assert _visible(owner.id, case_id) == {**dict.fromkeys(CASE_TABLES, 1), "case_members": 2}
    assert _visible(clerk.id, case_id)["research_tasks"] == 0
    db.execute("UPDATE users SET status = 'deactivated' WHERE id = %s", (owner.id,))
    assert _visible(owner.id, case_id) == nothing


def test_database_alone_blocks_writes_by_non_members(filled_case, person):
    case_id, _, clerk = filled_case
    outsider = person("senior")
    with db_session(user_id=outsider.id) as conn:
        assert conn.execute("UPDATE cases SET name = 'x' WHERE case_id = %s", (case_id,)).rowcount == 0
        assert conn.execute("DELETE FROM cases WHERE case_id = %s", (case_id,)).rowcount == 0
        assert conn.execute("DELETE FROM case_members WHERE case_id = %s", (case_id,)).rowcount == 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege), db_session(user_id=outsider.id) as conn:
        conn.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, outsider.id))
    new_case = "INSERT INTO cases (case_id, name, owner_user_id) VALUES ('x', 'x', %s)"
    with pytest.raises(psycopg.errors.CheckViolation), db_session(user_id=clerk.id) as conn:
        conn.execute(new_case, (clerk.id,))
    with pytest.raises(psycopg.errors.InsufficientPrivilege), db_session(user_id=clerk.id) as conn:
        conn.execute(new_case, (outsider.id,))
    with db_session(user_id=clerk.id) as conn:
        assert conn.execute("DELETE FROM case_documents WHERE case_id = %s", (case_id,)).rowcount == 0


def test_a_wider_policy_from_another_migration_does_not_let_non_members_in(filled_case, person, db):
    """The case intake migration adds policies that only check which case is open."""
    case_id, *_ = filled_case
    db.execute(
        "CREATE POLICY test_wide ON cases USING (case_id = current_setting('app.current_case_id', true))"
    )
    try:
        assert _visible(person("junior").id, case_id)["cases"] == 0
    finally:
        db.execute("DROP POLICY test_wide ON cases")


def test_search_functions_check_membership(filled_case, person, db):
    case_id, owner, _ = filled_case
    db.execute(
        """
        INSERT INTO legal_documents (doc_id, source_type, library_scope, case_id, jurisdiction, authority_tier, case_title, citation_display)
        VALUES ('d', 'case_doc', 'case', %(c)s, 'BD', 'bd_hcd', 'zebrafish', 'zebrafish')
        """, {"c": case_id})
    db.execute(
        """
        INSERT INTO passages (passage_id, doc_id, source_type, library_scope, case_id, jurisdiction, authority_tier,
            text, embed_text, source_record_id, source_field, char_start, char_end, text_sha256, chunk_index,
            token_count_est, chunk_role, citation_display, embedding)
        VALUES ('p', 'd', 'case_doc', 'case', %(c)s, 'BD', 'bd_hcd', 'zebrafish', 'zebrafish', 'd', 'body', 0, 9, 'x', 0,
            1, 'judgment_body', 'zebrafish', array_fill(1, ARRAY[1024])::halfvec(1024))
        """, {"c": case_id})

    def hits(user_id):
        with db_session(case_id=case_id, user_id=user_id) as conn:
            return [
                conn.execute(q).fetchone()[0]
                for q in (
                    "SELECT count(*) FROM search_passages_lexical('zebrafish')",
                    "SELECT count(*) FROM search_passages_dense(array_fill(1, ARRAY[1024])::halfvec(1024))",
                    "SELECT count(*) FROM search_legal_documents_trgm('zebrafish')",
                )
            ]

    assert hits(owner.id) == [1, 1, 1]
    assert hits(person("senior").id) == [0, 0, 0]
    assert hits(None) == [0, 0, 0]


def test_audit_log_is_append_only_and_admin_read(person, db):
    db.execute("INSERT INTO audit_log (action) VALUES ('test')")
    for statement in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege), db_session() as conn:
            conn.execute(statement)
    for role, expected in (("senior", 0), ("admin", 1)):
        with db_session(user_id=person(role).id) as conn:
            assert conn.execute("SELECT count(*) FROM audit_log").fetchone()[0] == expected


def test_state_changing_request_needs_the_csrf_header(signed_in):
    browser = signed_in("junior").browser
    assert browser.post("/api/auth/logout", headers={"x-csrf-token": "forged"}).status_code == 403
    assert browser.get("/api/me").status_code == 200
