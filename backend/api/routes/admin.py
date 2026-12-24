"""Admin: users, invitations, case access, the audit log and the usage report."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from backend.api import accounts
from backend.api.audit import audit
from backend.api.errors import ApiError, not_found
from backend.api.fields import Email, Role
from backend.api.session import CurrentUser, require_admin
from backend.db.connection import db_session
from backend.research.budgets import ResearchBudgetRepository
from backend.research.schemas import ResearchBudgetUpdate

router = APIRouter(prefix="/admin")

RESET_LINK_HOURS = 24


class NewInvitation(BaseModel):
    email: Email
    role: Role
    expiry_hours: Literal[24, 72, 168] = 72
    case_ids: list[str] = Field(default_factory=list, max_length=500)


class UserChange(BaseModel):
    role: Role | None = None
    status: Literal["active", "deactivated"] | None = None


class Transfer(BaseModel):
    new_owner_id: str
    keep_previous_owner: bool = False


def _admin_db(admin: CurrentUser):
    return db_session(user_id=admin.id)


def _get_user(cur, user_id: str) -> dict:
    cur.execute("SELECT * FROM users WHERE id = %s FOR UPDATE", (user_id,))
    user = cur.fetchone()
    if user is None:
        raise not_found("User")
    return user


def _find_case(cur, case_id: str) -> dict:
    cur.execute("SELECT * FROM admin_list_cases() WHERE case_id = %s", (case_id,))
    case = cur.fetchone()
    if case is None:
        raise not_found("Case")
    return case


# --- Users ------------------------------------------------------------------------

USER_COLUMNS = """
    id, email, name, role, status, created_at, must_reenroll_2fa, failed_logins,
    CASE WHEN locked_until > now() THEN locked_until END AS locked_until
"""


@router.get("/users")
def list_users(admin: CurrentUser = Depends(require_admin)) -> list[dict]:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {USER_COLUMNS} FROM users ORDER BY status, lower(name)")
        return cur.fetchall()


@router.patch("/users/{user_id}")
def change_user(
    request: Request, user_id: str, body: UserChange, admin: CurrentUser = Depends(require_admin)
) -> dict:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        # Every change that could remove an Admin takes these row locks first, in one
        # order, so two Admins acting at once cannot both pass the check below (FR-09).
        cur.execute(
            "SELECT id FROM users WHERE role = 'admin' AND status = 'active' ORDER BY id FOR UPDATE"
        )
        admins = {row["id"] for row in cur.fetchall()}
        if admin.id not in admins:
            raise ApiError(403, "forbidden", "You are no longer an active Admin.")
        user = _get_user(cur, user_id)
        role = body.role or user["role"]
        status = body.status or user["status"]
        if user_id in admins and (role != "admin" or status != "active") and len(admins) == 1:
            raise ApiError(409, "last_admin", "This is the last active Admin. Make someone else an Admin first.")
        if role != user["role"]:
            _change_role(cur, request, admin, user, role)
        if status != user["status"]:
            _change_status(cur, request, admin, user_id, status)
        cur.execute(f"SELECT {USER_COLUMNS} FROM users WHERE id = %s", (user_id,))
        return cur.fetchone()


def _change_role(cur, request: Request, admin: CurrentUser, user: dict, role: str) -> None:
    cur.execute("SELECT count(*) AS n FROM admin_list_cases() WHERE owner_user_id = %s", (user["id"],))
    owned = cur.fetchone()["n"]
    if owned and role != "senior":
        raise ApiError(
            409, "owns_cases",
            f"{user['name']} still owns {owned} case{'s' if owned != 1 else ''}. "
            "Transfer them to another Senior advocate first.",
        )
    # A trigger updates this user's access on each case to fit the new role.
    cur.execute(
        "UPDATE users SET role = %s, session_version = session_version + 1 WHERE id = %s",
        (role, user["id"]),
    )
    audit(cur, request, "user.change_role", actor_id=admin.id, target_type="user", target_id=user["id"])


def _change_status(cur, request: Request, admin: CurrentUser, user_id: str, status: str) -> None:
    cur.execute(
        "UPDATE users SET status = %s, session_version = session_version + 1 WHERE id = %s",
        (status, user_id),
    )
    if status == "deactivated":
        cur.execute(
            "UPDATE invitations SET status = 'revoked' "
            "WHERE user_id = %s AND purpose = 'login_reset' AND status = 'pending'",
            (user_id,),
        )
    action = "user.deactivate" if status == "deactivated" else "user.reactivate"
    audit(cur, request, action, actor_id=admin.id, target_type="user", target_id=user_id)


@router.post("/users/{user_id}/unlock", status_code=204)
def unlock_user(request: Request, user_id: str, admin: CurrentUser = Depends(require_admin)) -> None:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        _get_user(cur, user_id)
        cur.execute("UPDATE users SET failed_logins = 0, locked_until = NULL WHERE id = %s", (user_id,))
        audit(cur, request, "user.unlock", actor_id=admin.id, target_type="user", target_id=user_id)


@router.post("/users/{user_id}/reset-link", status_code=201)
def send_reset_link(request: Request, user_id: str, admin: CurrentUser = Depends(require_admin)) -> dict:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        user = _get_user(cur, user_id)
        if user["status"] != "active":
            raise ApiError(409, "deactivated", "Reactivate this user before sending a reset link.")
        link_id, token = accounts.issue_link(
            cur, purpose="login_reset", email=user["email"], role=user["role"], user_id=user_id,
            expiry_hours=RESET_LINK_HOURS, invited_by=admin.id,
        )
        audit(cur, request, "user.send_reset_link", actor_id=admin.id, target_type="user", target_id=user_id)
    error = accounts.deliver_link(link_id, "login_reset", user["email"], token, RESET_LINK_HOURS)
    return {"id": link_id, "email_error": error}


# --- Case access ------------------------------------------------------------------


@router.get("/cases")
def list_all_cases(admin: CurrentUser = Depends(require_admin)) -> list[dict]:
    """Names and members of every case, never contents."""
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM admin_list_cases()")
        return cur.fetchall()


@router.put("/users/{user_id}/cases/{case_id}", status_code=204)
def grant_case(
    request: Request, user_id: str, case_id: str, admin: CurrentUser = Depends(require_admin)
) -> None:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        user = _get_user(cur, user_id)
        _find_case(cur, case_id)
        if user["role"] == "admin":
            raise ApiError(422, "admin_no_cases", "Admins cannot be given access to case contents.")
        if user["status"] != "active":
            raise ApiError(409, "deactivated", "Reactivate this user before giving case access.")
        cur.execute(
            "INSERT INTO case_members (case_id, user_id, added_by) VALUES (%s, %s, %s) "
            "ON CONFLICT (case_id, user_id) DO NOTHING",
            (case_id, user_id, admin.id),
        )
        audit(cur, request, "case.grant_access", actor_id=admin.id, target_type="user",
              target_id=user_id, case_id=case_id)


@router.delete("/users/{user_id}/cases/{case_id}", status_code=204)
def remove_case(
    request: Request, user_id: str, case_id: str, admin: CurrentUser = Depends(require_admin)
) -> None:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        if _find_case(cur, case_id)["owner_user_id"] == user_id:
            raise ApiError(409, "is_owner", "This user owns the case. Transfer it to someone else first.")
        cur.execute("DELETE FROM case_members WHERE case_id = %s AND user_id = %s", (case_id, user_id))
        if cur.rowcount == 0:
            raise not_found("Case access")
        audit(cur, request, "case.remove_access", actor_id=admin.id, target_type="user",
              target_id=user_id, case_id=case_id)


@router.post("/cases/{case_id}/transfer", status_code=204)
def transfer_case(
    request: Request, case_id: str, body: Transfer, admin: CurrentUser = Depends(require_admin)
) -> None:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        new_owner = _get_user(cur, body.new_owner_id)
        if new_owner["role"] != "senior" or new_owner["status"] != "active":
            raise ApiError(422, "not_senior", "Choose an active Senior advocate.", "new_owner_id")
        cur.execute(
            "SELECT admin_transfer_case(%s, %s, %s) AS found",
            (case_id, body.new_owner_id, body.keep_previous_owner),
        )
        if not cur.fetchone()["found"]:
            raise not_found("Case")
        audit(cur, request, "case.transfer", actor_id=admin.id, target_type="user",
              target_id=body.new_owner_id, case_id=case_id)


# --- Backups (FR-75). The backup service does the work; the dashboard shows how it went. ---


@router.post("/backups", status_code=202)
def start_backup(request: Request, admin: CurrentUser = Depends(require_admin)) -> None:
    with _admin_db(admin) as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO backup_runs (requested_by) VALUES (%s) ON CONFLICT DO NOTHING", (admin.id,))
        if cur.rowcount == 0:
            raise ApiError(409, "backup_active", "A backup is already waiting or running.")
        audit(cur, request, "backup.start", actor_id=admin.id)


# --- Invitations ------------------------------------------------------------------

INVITATION_COLUMNS = """
    i.id, i.email, i.role, i.case_ids, i.expiry_hours, i.expires_at, i.created_at, i.emailed_at, i.email_error,
    CASE WHEN i.status = 'pending' AND i.expires_at <= now() THEN 'expired' ELSE i.status END AS status
"""


@router.get("/invitations")
def list_invitations(admin: CurrentUser = Depends(require_admin)) -> list[dict]:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"SELECT {INVITATION_COLUMNS} FROM invitations i WHERE i.purpose = 'invite' "
            "ORDER BY i.created_at DESC LIMIT 500"
        )
        return cur.fetchall()


def _invite_and_send(request: Request, admin: CurrentUser, body: NewInvitation, *, action: str,
                     replaces: str | None = None) -> dict:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        if replaces is not None:
            cur.execute(
                "UPDATE invitations SET status = CASE WHEN expires_at <= now() THEN 'expired' ELSE 'revoked' END "
                "WHERE id = %s AND status = 'pending'", (replaces,)
            )
            if cur.rowcount == 0:
                raise ApiError(409, "not_pending", "This invitation is no longer pending.")
        cur.execute("SELECT 1 FROM users WHERE email = %s", (body.email,))
        if cur.fetchone():
            raise ApiError(409, "account_exists", "Someone with this email already has an account.", "email")
        cur.execute(
            "SELECT 1 FROM invitations WHERE email = %s AND purpose = 'invite' AND status = 'pending' "
            "AND expires_at > now()", (body.email,)
        )
        if cur.fetchone():
            raise ApiError(409, "already_invited", "This email has a pending invitation. Resend it instead.", "email")
        if body.role == "admin" and body.case_ids:
            raise ApiError(422, "admin_no_cases", "Admins cannot be given access to case contents.", "case_ids")
        cur.execute("SELECT case_id FROM admin_list_cases() WHERE case_id = ANY(%s)", (body.case_ids,))
        case_ids = [row["case_id"] for row in cur.fetchall()]
        # A resend may name a case that has since been deleted; a new invite may not.
        if replaces is None and len(case_ids) != len(set(body.case_ids)):
            raise ApiError(422, "unknown_case", "One of the chosen cases no longer exists.", "case_ids")
        link_id, token = accounts.issue_link(
            cur, purpose="invite", email=body.email, role=body.role, expiry_hours=body.expiry_hours,
            invited_by=admin.id, case_ids=case_ids,
        )
        audit(cur, request, action, actor_id=admin.id, target_type="invitation", target_id=link_id)
    accounts.deliver_link(link_id, "invite", body.email, token, body.expiry_hours)
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {INVITATION_COLUMNS} FROM invitations i WHERE i.id = %s", (link_id,))
        return cur.fetchone()


@router.post("/invitations", status_code=201)
def invite(request: Request, body: NewInvitation, admin: CurrentUser = Depends(require_admin)) -> dict:
    return _invite_and_send(request, admin, body, action="invite.send")


@router.post("/invitations/{invitation_id}/resend", status_code=201)
def resend(request: Request, invitation_id: str, admin: CurrentUser = Depends(require_admin)) -> dict:
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT email, role, expiry_hours, case_ids FROM invitations WHERE id = %s AND purpose = 'invite'",
            (invitation_id,),
        )
        old = cur.fetchone()
    if old is None:
        raise not_found("Invitation")
    return _invite_and_send(
        request, admin, NewInvitation(**old), action="invite.resend", replaces=invitation_id
    )


@router.delete("/invitations/{invitation_id}", status_code=204)
def revoke(request: Request, invitation_id: str, admin: CurrentUser = Depends(require_admin)) -> None:
    with _admin_db(admin) as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE invitations SET status = 'revoked' "
            "WHERE id = %s AND purpose = 'invite' AND status = 'pending'", (invitation_id,)
        )
        if cur.rowcount == 0:
            raise ApiError(409, "not_pending", "This invitation is no longer pending.")
        audit(cur, request, "invite.revoke", actor_id=admin.id, target_type="invitation", target_id=invitation_id)


# --- Audit log and usage ----------------------------------------------------------

AUDIT_PAGE = 100


@router.get("/audit")
def audit_log(
    user_id: str | None = None,
    case_id: str | None = None,
    action: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    before: int | None = None,
    admin: CurrentUser = Depends(require_admin),
) -> dict:
    """Newest first. `action` matches one event, or a whole group such as "auth"."""
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT a.id, a.at, a.actor_id, u.name AS actor_name, a.action, a.target_type, a.target_id,
                   t.name AS target_name, a.case_id, c.name AS case_name, a.ip, a.result
            FROM audit_log a
            LEFT JOIN users u ON u.id = a.actor_id
            LEFT JOIN users t ON a.target_type = 'user' AND t.id = a.target_id
            LEFT JOIN admin_list_cases() c ON c.case_id = a.case_id
            WHERE (%(user)s::text IS NULL OR a.actor_id = %(user)s
                   OR (a.target_type = 'user' AND a.target_id = %(user)s))
              AND (%(case)s::text IS NULL OR a.case_id = %(case)s)
              AND (%(action)s::text IS NULL OR a.action = %(action)s
                   OR split_part(a.action, '.', 1) = %(action)s)
              AND (%(from)s::date IS NULL OR a.at >= %(from)s::date)
              AND (%(to)s::date IS NULL OR a.at < %(to)s::date + 1)
              AND (%(before)s::bigint IS NULL OR a.id < %(before)s)
            ORDER BY a.id DESC LIMIT %(limit)s
            """,
            {"user": user_id or None, "case": case_id or None, "action": action or None,
             "from": date_from, "to": date_to, "before": before, "limit": AUDIT_PAGE + 1},
        )
        rows = cur.fetchall()
        cur.execute("SELECT DISTINCT action FROM audit_log ORDER BY action")
        actions = [row["action"] for row in cur.fetchall()]
    more = len(rows) > AUDIT_PAGE
    rows = rows[:AUDIT_PAGE]
    return {"entries": rows, "next_before": rows[-1]["id"] if more else None, "actions": actions}


def month_start(day: date) -> datetime:
    return datetime(day.year, day.month, 1, tzinfo=timezone.utc)


def usage_between(cur, start: datetime, end: datetime) -> dict:
    cur.execute("SELECT * FROM admin_research_usage(%s, %s)", (start, end))
    tasks = cur.fetchall()
    reasons: dict[str, int] = {}
    for task in tasks:
        task["cost_usd"] = float(task["cost_usd"])
        reason = task["stop_reason"] or task["status"]
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "tasks": tasks,
        "totals": {
            "tasks": len(tasks),
            "tokens": sum(t["tokens_in"] + t["tokens_out"] for t in tasks),
            "cost_usd": round(sum(t["cost_usd"] for t in tasks), 4),
            "avg_latency_ms": round(sum(t["latency_ms"] for t in tasks) / len(tasks)) if tasks else 0,
            "stop_reasons": reasons,
        },
    }


@router.get("/usage")
def usage(month: date | None = None, admin: CurrentUser = Depends(require_admin)) -> dict:
    """Research usage for the month containing `month`, by task, with totals for the year before it."""
    start = month_start(month or datetime.now(timezone.utc).date())
    end = month_start((start + timedelta(days=32)).date())
    year_ago = start.replace(year=start.year - 1)
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        report = usage_between(cur, start, end)
        cur.execute(
            """
            SELECT to_char(date_trunc('month', created_at AT TIME ZONE 'UTC'), 'YYYY-MM') AS month,
                   count(*) AS tasks, sum(tokens_in + tokens_out)::bigint AS tokens,
                   sum(cost_usd)::float AS cost_usd, avg(latency_ms)::bigint AS avg_latency_ms
            FROM admin_research_usage(%s, %s) GROUP BY 1 ORDER BY 1 DESC
            """,
            (year_ago, end),
        )
        report["months"] = cur.fetchall()
    report["month"] = start.date().isoformat()[:7]
    return report


_budget_repo = ResearchBudgetRepository()


def _admin_case_exists(cur, case_id: str) -> bool:
    cur.execute("SELECT 1 FROM admin_list_cases() WHERE case_id = %s", (case_id,))
    return cur.fetchone() is not None


@router.get("/research-budgets")
def get_research_budgets(admin: CurrentUser = Depends(require_admin)) -> dict:
    """Return global default research budget and all per-case overrides (FR-45, NFR-12)."""
    default_budget = _budget_repo.get_default_budget(user_id=admin.id)
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT setting_id, case_id, max_steps, max_tokens, max_cost_usd, updated_by, updated_at
            FROM research_budget_settings
            WHERE case_id IS NOT NULL
            ORDER BY updated_at DESC, case_id ASC
            """
        )
        overrides = [
            {
                **r,
                "max_cost_usd": str(r["max_cost_usd"]),
                "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
            }
            for r in cur.fetchall()
        ]
    return {
        "default": default_budget.model_dump(mode="json"),
        "overrides": overrides,
    }


@router.put("/research-budgets")
def update_default_research_budget(
    request: Request,
    body: ResearchBudgetUpdate,
    admin: CurrentUser = Depends(require_admin),
) -> dict:
    """Update global default max steps, max tokens, and max cost per research task (FR-45)."""
    updated = _budget_repo.update_default_budget(body, admin_user_id=admin.id)
    with _admin_db(admin) as conn, conn.cursor() as cur:
        audit(
            cur,
            request,
            "admin.research_budget.update",
            actor_id=admin.id,
            target_type="research_budget",
            target_id="default",
        )
    return updated.model_dump(mode="json")


@router.get("/research-budgets/{case_id}")
def get_case_research_budget(case_id: str, admin: CurrentUser = Depends(require_admin)) -> dict:
    """Return effective research budget and whether a per-case override is set."""
    with _admin_db(admin) as conn, conn.cursor(row_factory=dict_row) as cur:
        if not _admin_case_exists(cur, case_id):
            raise not_found("Case")
        cur.execute(
            "SELECT 1 FROM research_budget_settings WHERE case_id = %s",
            (case_id,),
        )
        has_override = cur.fetchone() is not None
    effective = _budget_repo.get_effective_budget(case_id, user_id=admin.id)
    return {
        "case_id": case_id,
        "has_override": has_override,
        "budget": effective.model_dump(mode="json"),
    }


@router.put("/research-budgets/{case_id}")
def set_case_research_budget(
    request: Request,
    case_id: str,
    body: ResearchBudgetUpdate,
    admin: CurrentUser = Depends(require_admin),
) -> dict:
    """Set or update a per-case research budget override (FR-45, NFR-12)."""
    with _admin_db(admin) as conn, conn.cursor() as cur:
        if not _admin_case_exists(cur, case_id):
            raise not_found("Case")
    updated = _budget_repo.set_case_budget(case_id, body, admin_user_id=admin.id)
    with _admin_db(admin) as conn, conn.cursor() as cur:
        audit(
            cur,
            request,
            "admin.research_budget.update",
            actor_id=admin.id,
            target_type="research_budget",
            target_id=updated.setting_id,
            case_id=case_id,
        )
    return updated.model_dump(mode="json")


@router.delete("/research-budgets/{case_id}", status_code=204)
def delete_case_research_budget(
    request: Request,
    case_id: str,
    admin: CurrentUser = Depends(require_admin),
) -> None:
    """Clear a per-case research budget override so the case uses global defaults."""
    deleted = _budget_repo.clear_case_budget(case_id, admin_user_id=admin.id)
    if not deleted:
        raise not_found("Case research budget override")
    with _admin_db(admin) as conn, conn.cursor() as cur:
        audit(
            cur,
            request,
            "admin.research_budget.delete",
            actor_id=admin.id,
            target_type="research_budget",
            target_id=f"case:{case_id}",
            case_id=case_id,
        )

