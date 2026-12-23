"""Advocate corrections & separate overlay layer (FR-41, FR-21, NFR-02, NFR-05).

Human edits are stored exclusively in `advocate_corrections` and overlaid on
read so system-generated graph/analysis rows are never mutated or conflated
with advocate corrections.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any, Literal, Mapping, Sequence

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from backend.cases.errors import CaseClosedError, CaseNotFoundError, CaseWorkspaceError
from backend.db.connection import db_session

logger = logging.getLogger("justitia.cases.corrections")

CorrectionAction = Literal[
    "edit",
    "merge",
    "split",
    "status_override",
    "link_add",
    "link_remove",
    "dismiss",
]


def _log_event(event: str, **fields: Any) -> None:
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


class AdvocateCorrectionCreate(BaseModel):
    target_type: str
    target_id: str
    action: CorrectionAction
    payload: dict[str, Any] = Field(default_factory=dict)
    note: str | None = None
    created_by: str | None = None


class AdvocateCorrectionRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    correction_id: str
    case_id: str
    target_type: str
    target_id: str
    action: CorrectionAction
    payload: dict[str, Any] = Field(default_factory=dict)
    note: str | None = None
    created_by: str | None = None
    created_at: datetime
    reverted_at: datetime | None = None


class AdvocateCorrectionRepository:
    """RLS-isolated repository for separate advocate corrections (FR-41)."""

    def __init__(self, *, user_id: str | None = None) -> None:
        self._user_id = user_id

    def _resolve_user_id(self, user_id: str | None = None) -> str | None:
        return user_id if user_id is not None else self._user_id

    @staticmethod
    def _require_open_case(cur, case_id: str) -> None:
        cur.execute("SELECT status FROM cases WHERE case_id = %s", (case_id,))
        row = cur.fetchone()
        if row is None:
            raise CaseNotFoundError(f"Case not found: {case_id}")
        if row["status"] == "closed":
            raise CaseClosedError(f"Case {case_id} is closed and read-only.")

    def add_correction(
        self,
        case_id: str,
        data: AdvocateCorrectionCreate,
        *,
        correction_id: str | None = None,
        user_id: str | None = None,
    ) -> AdvocateCorrectionRecord:
        cid = (correction_id or f"cor_{uuid.uuid4().hex}").strip()
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_open_case(cur, case_id)
                cur.execute(
                    """
                    INSERT INTO advocate_corrections (
                        correction_id, case_id, target_type, target_id,
                        action, payload, note, created_by
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        cid,
                        case_id,
                        data.target_type.strip().lower(),
                        data.target_id.strip(),
                        data.action,
                        Jsonb(data.payload),
                        data.note,
                        data.created_by,
                    ),
                )
                row = cur.fetchone()
        _log_event(
            "advocate_correction_added",
            case_id=case_id,
            correction_id=cid,
            target_type=data.target_type,
            action=data.action,
        )
        return AdvocateCorrectionRecord.model_validate(row)

    def list_corrections(
        self,
        case_id: str,
        *,
        include_reverted: bool = False,
        target_type: str | None = None,
        target_id: str | None = None,
        user_id: str | None = None,
    ) -> list[AdvocateCorrectionRecord]:
        clauses = ["case_id = %s"]
        params: list[Any] = [case_id]
        if not include_reverted:
            clauses.append("reverted_at IS NULL")
        if target_type:
            clauses.append("target_type = %s")
            params.append(target_type.strip().lower())
        if target_id:
            clauses.append("target_id = %s")
            params.append(target_id.strip())
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"""
                    SELECT * FROM advocate_corrections
                    WHERE {' AND '.join(clauses)}
                    ORDER BY created_at ASC, correction_id ASC
                    """,
                    tuple(params),
                )
                rows = cur.fetchall()
        return [AdvocateCorrectionRecord.model_validate(r) for r in rows]

    def revert_correction(
        self,
        case_id: str,
        correction_id: str,
        *,
        user_id: str | None = None,
    ) -> AdvocateCorrectionRecord:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_open_case(cur, case_id)
                cur.execute(
                    """
                    UPDATE advocate_corrections
                    SET reverted_at = COALESCE(reverted_at, now())
                    WHERE case_id = %s AND correction_id = %s
                    RETURNING *
                    """,
                    (case_id, correction_id),
                )
                row = cur.fetchone()
                if row is None:
                    raise CaseWorkspaceError(f"Correction not found: {correction_id}")
        _log_event("advocate_correction_reverted", case_id=case_id, correction_id=correction_id)
        return AdvocateCorrectionRecord.model_validate(row)


def apply_corrections_overlay(
    items: Sequence[Mapping[str, Any]],
    corrections: Sequence[AdvocateCorrectionRecord],
    *,
    id_field: str,
    target_type: str,
) -> list[dict[str, Any]]:
    """Overlay active advocate corrections WITHOUT modifying original system fields (FR-41)."""
    t_norm = target_type.strip().lower()
    by_target: dict[str, list[AdvocateCorrectionRecord]] = {}
    for corr in corrections:
        if corr.reverted_at is not None:
            continue
        if corr.target_type.strip().lower() == t_norm:
            by_target.setdefault(corr.target_id, []).append(corr)

    overlaid: list[dict[str, Any]] = []
    for item in items:
        copy = dict(item)
        item_id = str(copy.get(id_field) or "")
        matched = by_target.get(item_id, [])

        overrides_payload: dict[str, Any] = {}
        is_dismissed = False
        advocate_entries: list[dict[str, Any]] = []
        for corr in matched:
            advocate_entries.append(
                {
                    "correction_id": corr.correction_id,
                    "source": "advocate",
                    "action": corr.action,
                    "payload": corr.payload,
                    "note": corr.note,
                    "created_by": corr.created_by,
                    "created_at": corr.created_at.isoformat(),
                }
            )
            if corr.action == "dismiss":
                is_dismissed = True
            elif corr.action in ("edit", "status_override") and isinstance(corr.payload, dict):
                overrides_payload.update(corr.payload)

        copy["source"] = "system"
        copy["has_advocate_correction"] = bool(advocate_entries)
        copy["is_dismissed_by_advocate"] = is_dismissed
        copy["advocate_overrides"] = advocate_entries
        copy["effective_overrides"] = overrides_payload
        overlaid.append(copy)
    return overlaid
