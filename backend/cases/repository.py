"""RLS-enforced Case Workspace repository (FR-18-FR-22, FR-24, FR-29, FR-30, FR-72).

All database access runs exclusively through `db_session(case_id=...)` under the
non-superuser application role. Logs emit only IDs, counts, and statuses (NFR-05).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.cases.errors import (
    CaseClosedError,
    CaseConfirmationError,
    CaseNotFoundError,
    CaseWorkspaceError,
    DocumentNotFoundError,
)
from backend.cases.schemas import (
    CaseCreate,
    CaseDocumentRecord,
    CaseMemberRecord,
    CaseMemberRole,
    CaseProgressSummary,
    CaseRecord,
    CaseUpdate,
    DocumentStatus,
    DocumentType,
)
from backend.cases.validation import validate_upload_file
from backend.db.connection import db_session
from backend.storage.base import FileStorage, make_doc_storage_key
from backend.storage.factory import get_file_storage

logger = logging.getLogger("justitia.cases.repository")

_ALLOWED_CASE_UPDATE_FIELDS = frozenset(
    {
        "name",
        "thana",
        "district",
        "court",
        "case_numbers",
        "incident_date",
        "fir_date",
        "charge_sheet_date",
        "charge_framed_date",
        "relevant_dates",
        "charged_sections",
        "jurisdiction",
    }
)


def _log_event(event: str, **fields: Any) -> None:
    """Emit structured metadata-only logs (never case text or file contents, NFR-05)."""
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


class CaseRepository:
    """Manages cases, memberships, documents, local-only propagation, and deletions."""

    def __init__(
        self,
        storage: FileStorage | None = None,
        *,
        user_id: str | None = None,
    ) -> None:
        self._storage = storage
        self._user_id = user_id

    def _resolve_user_id(self, user_id: str | None = None) -> str | None:
        return user_id if user_id is not None else self._user_id

    @property
    def storage(self) -> FileStorage:
        if self._storage is None:
            self._storage = get_file_storage()
        return self._storage

    @staticmethod
    def _fetch_case_in_tx(cur, case_id: str) -> dict[str, Any] | None:
        cur.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
        return cur.fetchone()

    def _require_case_in_tx(cur_or_self, cur, case_id: str, *, require_open: bool = False) -> dict[str, Any]:
        del cur_or_self
        row = CaseRepository._fetch_case_in_tx(cur, case_id)
        if row is None:
            raise CaseNotFoundError(f"Case not found: {case_id}")
        if require_open and row["status"] == "closed":
            raise CaseClosedError(f"Case {case_id} is closed and read-only.")
        return row

    # =========================================================================
    # Cases (FR-18, FR-19, FR-20, FR-21, FR-22, FR-72)
    # =========================================================================

    def create_case(
        self,
        payload: CaseCreate,
        *,
        case_id: str | None = None,
        user_id: str | None = None,
    ) -> CaseRecord:
        new_case_id = (case_id or str(uuid.uuid4())).strip()
        if not new_case_id:
            raise CaseWorkspaceError("case_id must not be empty.")

        actor_id = self._resolve_user_id(user_id) or payload.owner_user_id
        with db_session(case_id=new_case_id, user_id=actor_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    INSERT INTO cases (
                        case_id, name, thana, district, court, case_numbers,
                        incident_date, fir_date, charge_sheet_date, charge_framed_date,
                        relevant_dates, charged_sections, jurisdiction, owner_user_id
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        new_case_id,
                        payload.name,
                        payload.thana,
                        payload.district,
                        payload.court,
                        list(payload.case_numbers),
                        payload.incident_date,
                        payload.fir_date,
                        payload.charge_sheet_date,
                        payload.charge_framed_date,
                        Jsonb(payload.relevant_dates),
                        list(payload.charged_sections),
                        payload.jurisdiction,
                        payload.owner_user_id,
                    ),
                )
                row = cur.fetchone()
                if payload.owner_user_id:
                    cur.execute(
                        """
                        INSERT INTO case_members (case_id, user_id, role, added_by)
                        VALUES (%s, %s, 'senior_advocate', %s)
                        ON CONFLICT (case_id, user_id)
                        DO UPDATE SET role = 'senior_advocate'
                        """,
                        (new_case_id, payload.owner_user_id, payload.owner_user_id),
                    )
        _log_event("case_created", case_id=new_case_id, has_owner=bool(payload.owner_user_id))
        return CaseRecord.model_validate(row)

    def get_case(self, case_id: str, *, user_id: str | None = None) -> CaseRecord | None:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                row = self._fetch_case_in_tx(cur, case_id)
        return CaseRecord.model_validate(row) if row else None

    def list_cases_for_user(self, user_id: str) -> list[CaseProgressSummary]:
        with db_session(case_id=None, user_id=user_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT * FROM list_user_cases(%s)", (user_id,))
                rows = cur.fetchall()
        return [CaseProgressSummary.model_validate(r) for r in rows]

    def update_case(
        self,
        case_id: str,
        patch: CaseUpdate,
        *,
        user_id: str | None = None,
    ) -> CaseRecord:
        provided = {
            k: getattr(patch, k)
            for k in patch.model_fields_set
            if k in _ALLOWED_CASE_UPDATE_FIELDS
        }
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                existing = self._require_case_in_tx(cur, case_id, require_open=True)
                if not provided:
                    return CaseRecord.model_validate(existing)

                assignments: list[str] = []
                params: list[Any] = []
                for field, value in provided.items():
                    if field == "relevant_dates":
                        params.append(Jsonb(value or {}))
                    elif field in ("case_numbers", "charged_sections"):
                        params.append(list(value or []))
                    else:
                        params.append(value)
                    assignments.append(f"{field} = %s")
                assignments.append("updated_at = now()")
                params.append(case_id)

                cur.execute(
                    f"UPDATE cases SET {', '.join(assignments)} WHERE case_id = %s RETURNING *",
                    tuple(params),
                )
                row = cur.fetchone()
        _log_event("case_updated", case_id=case_id, field_count=len(provided))
        return CaseRecord.model_validate(row)

    def close_case(self, case_id: str, *, user_id: str | None = None) -> CaseRecord:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id)
                cur.execute(
                    """
                    UPDATE cases
                    SET status = 'closed',
                        closed_at = COALESCE(closed_at, now()),
                        updated_at = now()
                    WHERE case_id = %s
                    RETURNING *
                    """,
                    (case_id,),
                )
                row = cur.fetchone()
        _log_event("case_closed", case_id=case_id)
        return CaseRecord.model_validate(row)

    def reopen_case(self, case_id: str, *, user_id: str | None = None) -> CaseRecord:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id)
                cur.execute(
                    """
                    UPDATE cases
                    SET status = 'open',
                        closed_at = NULL,
                        updated_at = now()
                    WHERE case_id = %s
                    RETURNING *
                    """,
                    (case_id,),
                )
                row = cur.fetchone()
        _log_event("case_reopened", case_id=case_id)
        return CaseRecord.model_validate(row)

    def transfer_case_ownership(
        self,
        case_id: str,
        new_owner_user_id: str,
        *,
        acted_by: str | None = None,
        user_id: str | None = None,
    ) -> CaseRecord:
        new_owner = (new_owner_user_id or "").strip()
        if not new_owner:
            raise CaseWorkspaceError("new_owner_user_id must not be empty.")

        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id)
                cur.execute(
                    """
                    UPDATE cases
                    SET owner_user_id = %s,
                        updated_at = now()
                    WHERE case_id = %s
                    RETURNING *
                    """,
                    (new_owner, case_id),
                )
                row = cur.fetchone()
                cur.execute(
                    """
                    INSERT INTO case_members (case_id, user_id, role, added_by)
                    VALUES (%s, %s, 'senior_advocate', %s)
                    ON CONFLICT (case_id, user_id)
                    DO UPDATE SET role = 'senior_advocate'
                    """,
                    (case_id, new_owner, acted_by),
                )
        _log_event("case_ownership_transferred", case_id=case_id, new_owner_user_id=new_owner)
        return CaseRecord.model_validate(row)

    def delete_case(
        self,
        case_id: str,
        *,
        confirm_name: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        storage_keys: list[str] = []
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                existing = self._require_case_in_tx(cur, case_id)
                if not confirm_name or confirm_name.strip() != existing["name"].strip():
                    raise CaseConfirmationError(
                        "Case deletion confirmation name does not match the case name."
                    )

                cur.execute(
                    "SELECT storage_key FROM case_documents WHERE case_id = %s",
                    (case_id,),
                )
                storage_keys.extend(r["storage_key"] for r in cur.fetchall() if r["storage_key"])

                cur.execute(
                    "SELECT page_image_key FROM case_document_pages WHERE case_id = %s AND page_image_key IS NOT NULL",
                    (case_id,),
                )
                storage_keys.extend(r["page_image_key"] for r in cur.fetchall() if r["page_image_key"])

                cur.execute(
                    "DELETE FROM passages WHERE case_id = %s AND library_scope = 'case'",
                    (case_id,),
                )
                deleted_passages = cur.rowcount

                cur.execute(
                    "DELETE FROM legal_documents WHERE case_id = %s AND library_scope = 'case'",
                    (case_id,),
                )
                deleted_legal_docs = cur.rowcount

                cur.execute("DELETE FROM cases WHERE case_id = %s", (case_id,))
                deleted_cases = cur.rowcount

        deleted_objects = self.storage.delete_prefix(f"cases/{case_id}")
        for key in storage_keys:
            if self.storage.delete(key):
                deleted_objects += 1

        _log_event(
            "case_deleted",
            case_id=case_id,
            deleted_cases=deleted_cases,
            deleted_legal_docs=deleted_legal_docs,
            deleted_passages=deleted_passages,
            deleted_objects=deleted_objects,
        )
        return {
            "case_id": case_id,
            "deleted_cases": deleted_cases,
            "deleted_legal_docs": deleted_legal_docs,
            "deleted_passages": deleted_passages,
            "deleted_storage_objects": deleted_objects,
        }

    # =========================================================================
    # Case Members (FR-19)
    # =========================================================================

    def add_member(
        self,
        case_id: str,
        user_id: str,
        role: CaseMemberRole,
        *,
        added_by: str | None = None,
        actor_user_id: str | None = None,
    ) -> CaseMemberRecord:
        clean_uid = (user_id or "").strip()
        if not clean_uid:
            raise CaseWorkspaceError("user_id must not be empty.")

        with db_session(case_id=case_id, user_id=self._resolve_user_id(actor_user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    """
                    INSERT INTO case_members (case_id, user_id, role, added_by)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (case_id, user_id)
                    DO UPDATE SET role = EXCLUDED.role, added_by = EXCLUDED.added_by
                    RETURNING *
                    """,
                    (case_id, clean_uid, role, added_by),
                )
                row = cur.fetchone()
                cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))
        _log_event("case_member_added", case_id=case_id, user_id=clean_uid, role=role)
        return CaseMemberRecord.model_validate(row)

    def remove_member(
        self,
        case_id: str,
        user_id: str,
        *,
        actor_user_id: str | None = None,
    ) -> bool:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(actor_user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                case_row = self._require_case_in_tx(cur, case_id, require_open=True)
                if case_row["owner_user_id"] and case_row["owner_user_id"] == user_id:
                    raise CaseWorkspaceError(
                        "Cannot remove the current case owner. Transfer ownership first."
                    )
                cur.execute(
                    "DELETE FROM case_members WHERE case_id = %s AND user_id = %s",
                    (case_id, user_id),
                )
                removed = cur.rowcount > 0
                if removed:
                    cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))
        _log_event("case_member_removed", case_id=case_id, user_id=user_id, removed=removed)
        return removed

    def list_members(
        self,
        case_id: str,
        *,
        user_id: str | None = None,
    ) -> list[CaseMemberRecord]:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT * FROM case_members WHERE case_id = %s ORDER BY added_at ASC, user_id ASC",
                    (case_id,),
                )
                rows = cur.fetchall()
        return [CaseMemberRecord.model_validate(r) for r in rows]

    # =========================================================================
    # Case Documents (FR-23, FR-24, FR-27, FR-29, FR-30)
    # =========================================================================

    def register_document(
        self,
        case_id: str,
        filename: str,
        content: bytes,
        *,
        doc_type: DocumentType = "other",
        mime_type: str | None = None,
        local_only: bool = False,
        uploaded_by: str | None = None,
        doc_id: str | None = None,
        max_bytes: int | None = None,
        user_id: str | None = None,
    ) -> CaseDocumentRecord:
        canonical_mime, canonical_ext = validate_upload_file(
            filename,
            content,
            mime_type=mime_type,
            max_bytes=max_bytes,
        )
        scoped_uid = self._resolve_user_id(user_id)

        # Fail fast if case does not exist or is closed before writing to storage.
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)

        new_doc_id = (doc_id or f"cdoc_{uuid.uuid4().hex}").strip()
        if not new_doc_id:
            raise CaseWorkspaceError("doc_id must not be empty.")
        digest = hashlib.sha256(content).hexdigest()
        storage_key = make_doc_storage_key(case_id, new_doc_id, canonical_ext)

        self.storage.put(storage_key, content, content_type=canonical_mime)
        try:
            with db_session(case_id=case_id, user_id=scoped_uid) as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    self._require_case_in_tx(cur, case_id, require_open=True)
                    cur.execute(
                        """
                        INSERT INTO case_documents (
                            doc_id, case_id, filename, mime_type, file_size_bytes,
                            sha256, storage_key, doc_type, local_only, status, uploaded_by
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, 'queued', %s
                        )
                        RETURNING *
                        """,
                        (
                            new_doc_id,
                            case_id,
                            filename.strip(),
                            canonical_mime,
                            len(content),
                            digest,
                            storage_key,
                            doc_type,
                            bool(local_only),
                            uploaded_by,
                        ),
                    )
                    row = cur.fetchone()
                    cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))
        except Exception:
            try:
                self.storage.delete(storage_key)
            except Exception:
                pass
            raise

        _log_event(
            "case_document_registered",
            case_id=case_id,
            doc_id=new_doc_id,
            doc_type=doc_type,
            mime_type=canonical_mime,
            size_bytes=len(content),
            local_only=bool(local_only),
            status="queued",
        )
        return CaseDocumentRecord.model_validate(row)

    def get_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        user_id: str | None = None,
    ) -> CaseDocumentRecord | None:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT * FROM case_documents WHERE case_id = %s AND doc_id = %s",
                    (case_id, doc_id),
                )
                row = cur.fetchone()
        return CaseDocumentRecord.model_validate(row) if row else None

    def list_documents(
        self,
        case_id: str,
        *,
        user_id: str | None = None,
    ) -> list[CaseDocumentRecord]:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT * FROM case_documents WHERE case_id = %s ORDER BY created_at DESC, doc_id ASC",
                    (case_id,),
                )
                rows = cur.fetchall()
        return [CaseDocumentRecord.model_validate(r) for r in rows]

    def update_document_type(
        self,
        case_id: str,
        doc_id: str,
        doc_type: DocumentType,
        *,
        user_id: str | None = None,
    ) -> CaseDocumentRecord:
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    """
                    UPDATE case_documents
                    SET doc_type = %s,
                        updated_at = now()
                    WHERE case_id = %s AND doc_id = %s
                    RETURNING *
                    """,
                    (doc_type, case_id, doc_id),
                )
                row = cur.fetchone()
                if row is None:
                    raise DocumentNotFoundError(f"Document not found: {doc_id}")
        _log_event("case_document_type_updated", case_id=case_id, doc_id=doc_id, doc_type=doc_type)
        return CaseDocumentRecord.model_validate(row)

    def set_document_local_only(
        self,
        case_id: str,
        doc_id: str,
        local_only: bool,
        *,
        user_id: str | None = None,
    ) -> CaseDocumentRecord:
        flag = bool(local_only)
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    """
                    UPDATE case_documents
                    SET local_only = %s,
                        updated_at = now()
                    WHERE case_id = %s AND doc_id = %s
                    RETURNING *
                    """,
                    (flag, case_id, doc_id),
                )
                row = cur.fetchone()
                if row is None:
                    raise DocumentNotFoundError(f"Document not found: {doc_id}")

                cur.execute(
                    """
                    UPDATE legal_documents
                    SET is_local_only = %s
                    WHERE case_id = %s AND doc_id = %s AND library_scope = 'case'
                    """,
                    (flag, case_id, doc_id),
                )
                cur.execute(
                    """
                    UPDATE passages
                    SET is_local_only = %s
                    WHERE case_id = %s AND doc_id = %s AND library_scope = 'case'
                    """,
                    (flag, case_id, doc_id),
                )
                if flag:
                    cur.execute(
                        "SELECT to_regclass('public.case_passage_extractions') AS tbl"
                    )
                    if cur.fetchone()["tbl"] is not None:
                        cur.execute(
                            """
                            DELETE FROM case_passage_extractions
                            WHERE case_id = %s AND doc_id = %s
                            """,
                            (case_id, doc_id),
                        )
        _log_event("case_document_local_only_set", case_id=case_id, doc_id=doc_id, local_only=flag)
        return CaseDocumentRecord.model_validate(row)

    def update_document_status(
        self,
        case_id: str,
        doc_id: str,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
        page_count: int | None = None,
        ocr_avg_confidence: float | None = None,
        has_handwriting: bool | None = None,
        has_low_confidence_pages: bool | None = None,
        user_id: str | None = None,
    ) -> CaseDocumentRecord:
        assignments = ["status = %s", "error_message = %s", "updated_at = now()"]
        params: list[Any] = [status, error_message]

        if page_count is not None:
            assignments.append("page_count = %s")
            params.append(int(page_count))
        if ocr_avg_confidence is not None:
            assignments.append("ocr_avg_confidence = %s")
            params.append(float(ocr_avg_confidence))
        if has_handwriting is not None:
            assignments.append("has_handwriting = %s")
            params.append(bool(has_handwriting))
        if has_low_confidence_pages is not None:
            assignments.append("has_low_confidence_pages = %s")
            params.append(bool(has_low_confidence_pages))
        if status in ("needs_review", "done", "failed"):
            assignments.append("processed_at = now()")

        params.extend([case_id, doc_id])

        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"""
                    UPDATE case_documents
                    SET {', '.join(assignments)}
                    WHERE case_id = %s AND doc_id = %s
                    RETURNING *
                    """,
                    tuple(params),
                )
                row = cur.fetchone()
                if row is None:
                    raise DocumentNotFoundError(f"Document not found: {doc_id}")
        _log_event("case_document_status_updated", case_id=case_id, doc_id=doc_id, status=status)
        return CaseDocumentRecord.model_validate(row)

    def delete_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        user_id: str | None = None,
    ) -> bool:
        storage_key: str | None = None
        page_keys: list[str] = []
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    "SELECT storage_key FROM case_documents WHERE case_id = %s AND doc_id = %s",
                    (case_id, doc_id),
                )
                doc_row = cur.fetchone()
                if doc_row is None:
                    return False
                storage_key = doc_row["storage_key"]

                cur.execute(
                    """
                    SELECT page_image_key FROM case_document_pages
                    WHERE case_id = %s AND doc_id = %s AND page_image_key IS NOT NULL
                    """,
                    (case_id, doc_id),
                )
                page_keys = [r["page_image_key"] for r in cur.fetchall() if r["page_image_key"]]

                cur.execute(
                    "DELETE FROM passages WHERE case_id = %s AND doc_id = %s AND library_scope = 'case'",
                    (case_id, doc_id),
                )
                deleted_passages = cur.rowcount

                cur.execute(
                    "DELETE FROM legal_documents WHERE case_id = %s AND doc_id = %s AND library_scope = 'case'",
                    (case_id, doc_id),
                )
                cur.execute(
                    "DELETE FROM case_documents WHERE case_id = %s AND doc_id = %s",
                    (case_id, doc_id),
                )
                cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))

        if storage_key:
            self.storage.delete(storage_key)
        for pk in page_keys:
            self.storage.delete(pk)
        self.storage.delete_prefix(f"cases/{case_id}/pages/{doc_id}")

        _log_event(
            "case_document_deleted",
            case_id=case_id,
            doc_id=doc_id,
            deleted_passages=deleted_passages,
        )
        return True
