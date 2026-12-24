"""Users and cases for database tests: case rows are only visible to real members."""

from __future__ import annotations

from backend.db.connection import admin_connection


def create_people(**roles: str) -> None:
    """create_people(some_id="senior") adds an active user who can own or join a case."""
    with admin_connection() as conn, conn.transaction():
        for user_id, role in roles.items():
            conn.execute(
                "INSERT INTO users (id, email, name, role, password_hash, totp_secret_enc) "
                "VALUES (%s, lower(%s) || '@test.invalid', 'Test Person', %s, '', '')",
                (user_id, user_id, role),
            )


def remove_people(prefix: str) -> None:
    """After their cases are gone."""
    with admin_connection() as conn, conn.transaction():
        conn.execute("DELETE FROM users WHERE starts_with(id, %s)", (prefix,))


def member_id(case_id: str) -> str:
    return f"test_member_of_{case_id}"


def create_cases_with_member(*case_ids: str) -> None:
    """Create each case with one Senior advocate as its owner."""
    remove_cases_with_member(*case_ids)
    create_people(**{member_id(case_id): "senior" for case_id in case_ids})
    with admin_connection() as conn, conn.transaction():
        for case_id in case_ids:
            conn.execute(
                "INSERT INTO cases (case_id, name, owner_user_id) VALUES (%s, %s, %s)",
                (case_id, f"Test {case_id}", member_id(case_id)),
            )


def remove_cases_with_member(*case_ids: str) -> None:
    with admin_connection() as conn, conn.transaction():
        conn.execute("DELETE FROM cases WHERE case_id = ANY(%s)", (list(case_ids),))
        conn.execute("DELETE FROM users WHERE id = ANY(%s)", ([member_id(c) for c in case_ids],))
