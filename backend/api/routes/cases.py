"""Cases as their members see them. Their documents are in documents.py."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from backend.api.audit import audit
from backend.api.errors import ApiError, case_closed, not_found
from backend.api.fields import Name, OptionalText
from backend.api.security import new_wrapped_case_key
from backend.api.session import CurrentUser, current_user, require_role
from backend.cases import CaseRepository, get_max_upload_bytes
from backend.db.connection import db_session

router = APIRouter(prefix="/cases")

Section = Annotated[str, Field(min_length=1, max_length=120)]


class CaseDetails(BaseModel):
    thana: OptionalText = None
    district: OptionalText = None
    court: OptionalText = None
    incident_date: date | None = None
    fir_date: date | None = None
    charge_sheet_date: date | None = None
    charge_framed_date: date | None = None
    charged_sections: list[Section] = Field(default_factory=list, max_length=100)


class NewCase(CaseDetails):
    name: Name


class CaseChange(CaseDetails):
    name: Name | None = None
    status: Literal["open", "closed"] | None = None


CASE_LIST_SQL = """
    SELECT c.case_id, c.name, c.status, c.court, c.updated_at, m.access, o.name AS owner_name,
           COALESCE(d.total, 0) AS documents, COALESCE(d.done, 0) AS documents_done,
           COALESCE(d.failed, 0) AS documents_failed, COALESCE(d.review, 0) AS documents_need_review
    FROM cases c
    JOIN case_members m ON m.case_id = c.case_id AND m.user_id = app_user_id()
    LEFT JOIN users o ON o.id = c.owner_user_id
    LEFT JOIN (
        SELECT case_id, count(*) AS total,
               count(*) FILTER (WHERE status = 'done') AS done,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'needs_review') AS review
        FROM case_documents GROUP BY case_id
    ) d ON d.case_id = c.case_id
    ORDER BY c.status DESC, c.updated_at DESC
"""


def open_case(cur, case_id: str) -> dict:
    """The case and this user's access to it; 404 for a non-member, like a missing case."""
    cur.execute(
        """
        SELECT c.case_id, c.name, c.status, c.thana, c.district, c.court, c.incident_date, c.fir_date,
               c.charge_sheet_date, c.charge_framed_date, c.charged_sections, c.owner_user_id,
               c.created_at, c.updated_at, app_case_access(c.case_id) AS access
        FROM cases c WHERE c.case_id = %s
        """,
        (case_id,),
    )
    case = cur.fetchone()
    if case is None or case["access"] is None:
        raise not_found("Case")
    return case


def _owned_case(cur, case_id: str) -> dict:
    case = open_case(cur, case_id)
    if case["access"] != "owner":
        raise ApiError(403, "forbidden", "Only the case owner can do this.")
    return case


def refuse_closed(case: dict) -> None:
    if case["status"] == "closed":
        raise case_closed()


@router.get("")
def list_cases(user: CurrentUser = Depends(require_role("senior", "junior", "clerk"))) -> list[dict]:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(CASE_LIST_SQL)
        return cur.fetchall()


@router.post("", status_code=201)
def create_case(request: Request, body: NewCase, user: CurrentUser = Depends(require_role("senior"))) -> dict:
    case_id = str(uuid.uuid4())
    values = {"case_id": case_id, "owner_user_id": user.id, "dek_wrapped": new_wrapped_case_key(case_id),
              **body.model_dump()}
    columns = ", ".join(values)
    params = ", ".join(f"%({name})s" for name in values)
    with db_session(user_id=user.id) as conn, conn.cursor() as cur:
        cur.execute(f"INSERT INTO cases ({columns}) VALUES ({params})", values)
        audit(cur, request, "case.create", actor_id=user.id, target_type="case", target_id=case_id, case_id=case_id)
    return {"case_id": case_id}


@router.get("/{case_id}")
def view_case(request: Request, case_id: str, user: CurrentUser = Depends(current_user)) -> dict:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        case = open_case(cur, case_id)
        cur.execute(
            """
            SELECT u.id, u.name, u.role, u.status, m.access
            FROM case_members m JOIN users u ON u.id = m.user_id
            WHERE m.case_id = %s ORDER BY m.access = 'owner' DESC, lower(u.name)
            """,
            (case_id,),
        )
        case["members"] = cur.fetchall()
        audit(cur, request, "case.open", actor_id=user.id, target_type="case", target_id=case_id, case_id=case_id)
    case["max_upload_mb"] = get_max_upload_bytes() // 1024**2
    return case


@router.patch("/{case_id}", status_code=204)
def change_case(
    request: Request, case_id: str, body: CaseChange, user: CurrentUser = Depends(current_user)
) -> None:
    changes = body.model_dump(exclude_unset=True)
    status = changes.pop("status", None)
    if "name" in changes and changes["name"] is None:
        del changes["name"]
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        case = _owned_case(cur, case_id)
        if changes:
            if status != "open":
                refuse_closed(case)
            assignments = ", ".join(f"{name} = %({name})s" for name in changes)
            cur.execute(
                f"UPDATE cases SET {assignments}, updated_at = now() WHERE case_id = %(case_id)s",
                {**changes, "case_id": case_id},
            )
            audit(cur, request, "case.edit", actor_id=user.id, target_type="case", target_id=case_id, case_id=case_id)
        if status and status != case["status"]:
            cur.execute(
                "UPDATE cases SET status = %s, closed_at = CASE WHEN %s = 'closed' THEN now() END, "
                "updated_at = now() WHERE case_id = %s",
                (status, status, case_id),
            )
            audit(cur, request, "case.close" if status == "closed" else "case.reopen", actor_id=user.id,
                  target_type="case", target_id=case_id, case_id=case_id)


class DeleteCase(BaseModel):
    name: str = Field(max_length=300)


@router.delete("/{case_id}", status_code=204)
def delete_case(request: Request, case_id: str, body: DeleteCase, user: CurrentUser = Depends(current_user)) -> None:
    """Everything in the case goes, with the key that opens its files (FR-72)."""
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _owned_case(cur, case_id)
    CaseRepository(user_id=user.id).delete_case(case_id, confirm_name=body.name)
    with db_session(user_id=user.id) as conn, conn.cursor() as cur:
        audit(cur, request, "case.delete", actor_id=user.id, target_type="case", target_id=case_id, case_id=case_id)


# --- The owner manages Juniors and Clerks (FR-19) ---------------------------------


@router.get("/{case_id}/member-candidates")
def member_candidates(case_id: str, user: CurrentUser = Depends(current_user)) -> list[dict]:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _owned_case(cur, case_id)
        cur.execute(
            """
            SELECT id, name, role FROM users
            WHERE role IN ('junior', 'clerk') AND status = 'active'
              AND id NOT IN (SELECT user_id FROM case_members WHERE case_id = %s)
            ORDER BY lower(name)
            """,
            (case_id,),
        )
        return cur.fetchall()


def _managed_member(cur, case_id: str, member_id: str) -> None:
    refuse_closed(_owned_case(cur, case_id))
    cur.execute("SELECT role, status FROM users WHERE id = %s", (member_id,))
    member = cur.fetchone()
    if member is None:
        raise not_found("User")
    if member["role"] not in ("junior", "clerk"):
        raise ApiError(403, "forbidden", "You can add or remove Juniors and Clerks. Ask your Admin for others.")


@router.put("/{case_id}/members/{member_id}", status_code=204)
def add_member(
    request: Request, case_id: str, member_id: str, user: CurrentUser = Depends(current_user)
) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _managed_member(cur, case_id, member_id)
        cur.execute(
            "INSERT INTO case_members (case_id, user_id, added_by) "
            "SELECT %s, id, %s FROM users WHERE id = %s AND status = 'active' "
            "ON CONFLICT (case_id, user_id) DO NOTHING",
            (case_id, user.id, member_id),
        )
        audit(cur, request, "case.grant_access", actor_id=user.id, target_type="user", target_id=member_id, case_id=case_id)


@router.delete("/{case_id}/members/{member_id}", status_code=204)
def remove_member(
    request: Request, case_id: str, member_id: str, user: CurrentUser = Depends(current_user)
) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _managed_member(cur, case_id, member_id)
        cur.execute("DELETE FROM case_members WHERE case_id = %s AND user_id = %s", (case_id, member_id))
        if cur.rowcount == 0:
            raise not_found("Case member")
        audit(cur, request, "case.remove_access", actor_id=user.id, target_type="user", target_id=member_id, case_id=case_id)
