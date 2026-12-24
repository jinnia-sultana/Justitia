"""One call that fills the dashboard, and the notifications it polls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from psycopg.rows import dict_row

from backend.api.errors import not_found
from backend.api.routes.admin import USER_COLUMNS, INVITATION_COLUMNS, month_start, usage_between
from backend.api.routes.cases import CASE_LIST_SQL
from backend.api.session import CurrentUser, current_user, polling_user
from backend.db.connection import db_session

router = APIRouter()

PANEL_ROWS = 20


def _rows(cur, query: str, params: tuple = ()) -> list[dict]:
    cur.execute(query, params)
    return cur.fetchall()


def _my_cases(cur, user: CurrentUser) -> dict:
    if user.role == "admin":
        return {"cases": _rows(cur, "SELECT * FROM admin_list_cases()"), "can_create": False}
    return {"cases": _rows(cur, CASE_LIST_SQL), "can_create": user.role == "senior"}


def _notifications(cur) -> dict:
    # The join drops anything about a case the user has since been removed from.
    items = _rows(
        cur,
        """
        SELECT n.id, n.kind, n.case_id, c.name AS case_name, n.target_id, n.read_at, n.created_at
        FROM notifications n LEFT JOIN cases c ON c.case_id = n.case_id
        WHERE n.case_id IS NULL OR c.case_id IS NOT NULL
        ORDER BY n.read_at IS NOT NULL, n.id DESC LIMIT %s
        """,
        (PANEL_ROWS,),
    )
    unread = _rows(
        cur,
        """
        SELECT count(*) AS n FROM notifications n LEFT JOIN cases c ON c.case_id = n.case_id
        WHERE n.read_at IS NULL AND (n.case_id IS NULL OR c.case_id IS NOT NULL)
        """,
    )[0]["n"]
    return {"items": items, "unread": unread}


def _ocr_review(cur) -> dict:
    return {
        "documents": _rows(
            cur,
            """
            SELECT d.doc_id, d.filename, d.case_id, c.name AS case_name,
                   array_agg(p.page_number ORDER BY p.page_number) AS pages
            FROM case_document_pages p
            JOIN case_documents d ON d.doc_id = p.doc_id
            JOIN cases c ON c.case_id = d.case_id
            WHERE p.needs_review
            GROUP BY d.doc_id, d.filename, d.case_id, c.name, d.created_at
            ORDER BY d.created_at LIMIT %s
            """,
            (PANEL_ROWS,),
        )
    }


def _processing(cur) -> dict:
    return {
        "documents": _rows(
            cur,
            """
            SELECT d.doc_id, d.filename, d.status, d.case_id, c.name AS case_name, d.created_at
            FROM case_documents d JOIN cases c ON c.case_id = d.case_id
            WHERE d.status IN ('queued', 'processing', 'failed')
            ORDER BY d.status = 'failed' DESC, d.created_at LIMIT %s
            """,
            (PANEL_ROWS,),
        )
    }


def _research(cur) -> dict:
    return {
        "tasks": _rows(
            cur,
            """
            SELECT t.task_id, t.case_id, c.name AS case_name, t.status, t.current_step, t.steps_used,
                   t.tokens_in + t.tokens_out AS tokens, t.stop_reason, t.created_at
            FROM research_tasks t JOIN cases c ON c.case_id = t.case_id
            ORDER BY t.status IN ('queued', 'running') DESC, t.created_at DESC LIMIT %s
            """,
            (PANEL_ROWS,),
        )
    }


def _arguments(cur) -> dict:
    items = _rows(
        cur,
        """
        SELECT a.argument_id, a.case_id, c.name AS case_name, a.version_id, a.side,
               a.title, a.support_label, a.impact_status, a.insufficient_material, a.updated_at
        FROM case_arguments a JOIN cases c ON c.case_id = a.case_id
        ORDER BY a.impact_status IN ('compromised', 'weakened') DESC, a.updated_at DESC
        LIMIT %s
        """,
        (PANEL_ROWS,),
    )
    return {"available": True, "items": items}


def _users_and_invitations(cur) -> dict:
    counts = _rows(
        cur,
        """
        SELECT count(*) FILTER (WHERE status = 'active') AS active,
               count(*) FILTER (WHERE status = 'deactivated') AS deactivated,
               count(*) FILTER (WHERE status = 'active' AND locked_until > now()) AS locked
        FROM users
        """,
    )[0]
    return {
        "counts": counts,
        "locked": _rows(cur, f"SELECT {USER_COLUMNS} FROM users WHERE locked_until > now() AND status = 'active' LIMIT %s", (PANEL_ROWS,)),
        "pending": _rows(
            cur,
            f"SELECT {INVITATION_COLUMNS} FROM invitations i "
            "WHERE i.purpose = 'invite' AND i.status = 'pending' ORDER BY i.created_at DESC LIMIT %s",
            (PANEL_ROWS,),
        ),
    }


def _security_activity(cur) -> dict:
    return {
        "entries": _rows(
            cur,
            """
            SELECT a.id, a.at, a.action, a.result, u.name AS actor_name
            FROM audit_log a LEFT JOIN users u ON u.id = a.actor_id
            WHERE a.action IN ('auth.sign_in', 'auth.sign_in_recovery', 'auth.password',
                               'auth.code', 'auth.recovery_key')
            ORDER BY a.id DESC LIMIT %s
            """,
            (PANEL_ROWS,),
        )
    }


def _usage_this_month(cur) -> dict:
    start = month_start(datetime.now(timezone.utc).date())
    return usage_between(cur, start, start + timedelta(days=32))["totals"]


def _installation(cur) -> dict:
    library = _rows(
        cur,
        "SELECT (SELECT count(*) FROM legal_provisions) AS provisions, "
        "(SELECT count(*) FROM legal_documents WHERE library_scope = 'shared_base') AS judgments, "
        "(SELECT max(retrieved_at) FROM provision_versions) AS updated_at",
    )[0]
    newest = _rows(cur, "SELECT status, error, created_at FROM backup_runs ORDER BY id DESC LIMIT 1")
    finished = _rows(
        cur,
        "SELECT finished_at, file_name, size_bytes FROM backup_runs WHERE status = 'finished' ORDER BY id DESC LIMIT 1",
    )
    backup = {"newest": next(iter(newest), None), "last_finished": next(iter(finished), None)}
    return {"library": library, "backup": backup}


@router.get("/dashboard")
def dashboard(user: CurrentUser = Depends(current_user)) -> dict:
    """Every panel this role may see, and no key for the ones it may not."""
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        panels = {"my_cases": _my_cases(cur, user), "notifications": _notifications(cur)}
        if user.role == "admin":
            panels["users"] = _users_and_invitations(cur)
            panels["security"] = _security_activity(cur)
            panels["usage"] = _usage_this_month(cur)
            panels["installation"] = _installation(cur)
        else:
            panels["ocr_review"] = _ocr_review(cur)
            panels["processing"] = _processing(cur)
        if user.role in ("senior", "junior"):
            panels["research"] = _research(cur)
            panels["arguments"] = _arguments(cur) | {"can_decide": user.role == "senior"}
    return {"role": user.role, "panels": panels}


@router.get("/notifications")
def notifications(user: CurrentUser = Depends(polling_user)) -> dict:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        return _notifications(cur)


@router.post("/notifications/{notification_id}/read", status_code=204)
def mark_read(notification_id: int, user: CurrentUser = Depends(current_user)) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE notifications SET read_at = COALESCE(read_at, now()) WHERE id = %s", (notification_id,)
        )
        if cur.rowcount == 0:
            raise not_found("Notification")
