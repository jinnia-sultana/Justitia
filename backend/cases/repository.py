"""RLS-enforced Case Workspace repository (FR-18-FR-22, FR-24, FR-29, FR-30, FR-72).

All database access runs exclusively through `db_session(case_id=...)` under the
non-superuser application role. Logs emit only IDs, counts, and statuses (NFR-05).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any, Sequence

from cryptography.exceptions import InvalidTag
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.api.security import new_wrapped_case_key, unwrap_case_key
from backend.cases.errors import (
    CaseClosedError,
    CaseConfirmationError,
    CaseNotFoundError,
    CasePermissionError,
    CaseWorkspaceError,
    DocumentNotFoundError,
    DocumentStateError,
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
    PreExtractedPage,
)
from backend.cases.validation import validate_upload_file
from backend.db.connection import db_session
from backend.storage.base import (
    FileStorage,
    StorageCorruptError,
    StorageUnavailableError,
    make_doc_storage_key,
)
from backend.storage.encrypted import EncryptedFileStorage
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
    def _objects(self) -> FileStorage:
        """The store itself, for deleting. Contents only ever go through `files()`."""
        if self._storage is None:
            self._storage = get_file_storage()
        return self._storage

    def files(self, user_id: str | None = None) -> FileStorage:
        """Case files, encrypted with each case's key and opened as this user (NFR-03)."""
        scoped_uid = self._resolve_user_id(user_id)
        return EncryptedFileStorage(self._objects, lambda case_id: self._case_key(case_id, scoped_uid))

    @staticmethod
    def _case_key(case_id: str, user_id: str | None) -> bytes:
        query = "SELECT dek_wrapped FROM cases WHERE case_id = %s"
        with db_session(case_id=case_id, user_id=user_id) as conn:
            row = conn.execute(query, (case_id,)).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Case not found: {case_id}")
            if row[0] is None:  # a case from before keys existed
                conn.execute("SELECT set_missing_case_key(%s, %s)", (case_id, new_wrapped_case_key(case_id)))
                row = conn.execute(query, (case_id,)).fetchone()
        try:
            return unwrap_case_key(row[0], case_id)
        except InvalidTag:
            raise StorageCorruptError(f"The master key does not open the key of case {case_id}") from None

    @staticmethod
    def _plan_deletion(cur, prefixes: Sequence[str]) -> None:
        cur.executemany("INSERT INTO storage_deletions (prefix) VALUES (%s)", [(p,) for p in prefixes])

    def _delete_objects(self, prefixes: Sequence[str]) -> int:
        """Delete now if the store answers; the worker finishes the planned deletion otherwise."""
        deleted = 0
        try:
            for prefix in prefixes:
                deleted += self._objects.delete_prefix(prefix)
        except StorageUnavailableError:
            _log_event("storage_deletion_postponed", prefixes=len(prefixes))
        return deleted

    def finish_planned_deletions(self) -> int:
        """Delete what an earlier deletion left behind. Run by the worker."""
        with db_session() as conn:
            due = conn.execute(
                "SELECT id, prefix FROM storage_deletions WHERE delete_after < now() ORDER BY id LIMIT 100"
            ).fetchall()
        for deletion_id, prefix in due:
            self._objects.delete_prefix(prefix)
            with db_session() as conn:
                conn.execute("DELETE FROM storage_deletions WHERE id = %s", (deletion_id,))
        return len(due)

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
        owner_id = payload.owner_user_id or actor_id
        with db_session(case_id=new_case_id, user_id=actor_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    INSERT INTO cases (
                        case_id, name, thana, district, court, case_numbers,
                        incident_date, fir_date, charge_sheet_date, charge_framed_date,
                        relevant_dates, charged_sections, jurisdiction, owner_user_id,
                        dek_wrapped
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s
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
                        owner_id,
                        new_wrapped_case_key(new_case_id),
                    ),
                )
                row = cur.fetchone()
                if owner_id:
                    cur.execute(
                        """
                        INSERT INTO case_members (case_id, user_id, role, added_by)
                        VALUES (%s, %s, 'senior_advocate', %s)
                        ON CONFLICT (case_id, user_id)
                        DO UPDATE SET role = 'senior_advocate'
                        """,
                        (new_case_id, owner_id, owner_id),
                    )
        _log_event("case_created", case_id=new_case_id, has_owner=bool(owner_id))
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

    def delete_case(
        self,
        case_id: str,
        *,
        confirm_name: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Remove the case, its data key and everything in it (FR-72)."""
        files = [f"cases/{case_id}"]
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                existing = self._require_case_in_tx(cur, case_id)
                if not confirm_name or confirm_name.strip() != existing["name"].strip():
                    raise CaseConfirmationError(
                        "Case deletion confirmation name does not match the case name."
                    )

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
                if deleted_cases == 0:
                    raise CasePermissionError("Only the case owner can delete the case.")
                self._plan_deletion(cur, files)

        deleted_objects = self._delete_objects(files)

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
        browser_pages: Sequence[PreExtractedPage] | None = None,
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

        self.files(scoped_uid).put(storage_key, content, content_type=canonical_mime)
        try:
            with db_session(case_id=case_id, user_id=scoped_uid) as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    self._require_case_in_tx(cur, case_id, require_open=True)
                    cur.execute(
                        """
                        INSERT INTO case_documents (
                            doc_id, case_id, filename, mime_type, file_size_bytes,
                            sha256, storage_key, doc_type, local_only, status, uploaded_by,
                            queued_by, browser_pages
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, 'queued', %s,
                            %s, %s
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
                            scoped_uid,
                            Jsonb([p.model_dump() for p in browser_pages]) if browser_pages else None,
                        ),
                    )
                    row = cur.fetchone()
                    cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))
        except Exception:
            try:
                self._objects.delete(storage_key)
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
                    cur.execute("SELECT forget_document_extractions(%s, %s)", (case_id, doc_id))
        _log_event("case_document_local_only_set", case_id=case_id, doc_id=doc_id, local_only=flag)
        return CaseDocumentRecord.model_validate(row)

    def set_document_type(
        self, case_id: str, doc_id: str, doc_type: DocumentType, *, user_id: str | None = None
    ) -> None:
        """Change the type (FR-23). Its citations name the type, so indexed text is indexed again."""
        scoped_uid = self._resolve_user_id(user_id)
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    "SELECT doc_type, status FROM case_documents WHERE case_id = %s AND doc_id = %s FOR UPDATE",
                    (case_id, doc_id),
                )
                doc = cur.fetchone()
                if doc is None:
                    raise DocumentNotFoundError(f"Document not found: {doc_id}")
                if doc["doc_type"] == doc_type:
                    return
                if doc["status"] == "processing":
                    raise DocumentStateError("This document is being read. Change its type when that is done.")
                cur.execute(
                    "UPDATE case_documents SET doc_type = %s, updated_at = now() WHERE doc_id = %s",
                    (doc_type, doc_id),
                )
                if doc["status"] in ("done", "needs_review"):
                    cur.execute(
                        "UPDATE case_documents SET status = 'queued', work = 'index', queued_by = %s, attempts = 0"
                        " WHERE doc_id = %s",
                        (scoped_uid, doc_id),
                    )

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
        claim_id: str | None = None,
        user_id: str | None = None,
    ) -> CaseDocumentRecord:
        """Record progress. With `claim_id`, only while that worker still holds the document."""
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
            assignments += ["processed_at = now()", "heartbeat_at = NULL", "claim_id = NULL"]
        if status in ("needs_review", "done"):
            assignments.append("browser_pages = NULL")

        params.extend([case_id, doc_id, claim_id, claim_id])

        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"""
                    UPDATE case_documents
                    SET {', '.join(assignments)}
                    WHERE case_id = %s AND doc_id = %s AND (%s::uuid IS NULL OR claim_id = %s::uuid)
                    RETURNING *
                    """,
                    tuple(params),
                )
                row = cur.fetchone()
                if row is None:
                    raise DocumentNotFoundError(f"Document not found: {doc_id}")
        _log_event("case_document_status_updated", case_id=case_id, doc_id=doc_id, status=status)
        return CaseDocumentRecord.model_validate(row)

    def browser_pages(self, case_id: str, doc_id: str, *, user_id: str | None = None) -> list[PreExtractedPage]:
        """The text layer that came with the upload and has not been used yet (FR-25)."""
        with db_session(case_id=case_id, user_id=self._resolve_user_id(user_id)) as conn:
            row = conn.execute(
                "SELECT browser_pages FROM case_documents WHERE case_id = %s AND doc_id = %s", (case_id, doc_id)
            ).fetchone()
        return [PreExtractedPage.model_validate(p) for p in (row and row[0]) or []]

    def retry_document(self, case_id: str, doc_id: str, *, user_id: str | None = None) -> None:
        """Queue a failed document again (FR-27). It resumes the work that failed."""
        scoped_uid = self._resolve_user_id(user_id)
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                self._require_case_in_tx(cur, case_id, require_open=True)
                cur.execute(
                    """
                    UPDATE case_documents
                    SET status = 'queued', queued_by = %s, attempts = 0, heartbeat_at = NULL,
                        claim_id = NULL, error_message = NULL, updated_at = now()
                    WHERE case_id = %s AND doc_id = %s AND status = 'failed'
                    """,
                    (scoped_uid, case_id, doc_id),
                )
                if cur.rowcount == 0:
                    raise DocumentStateError("Only a document that failed can be tried again.")
        _log_event("case_document_queued", case_id=case_id, doc_id=doc_id, work="retry")

    def delete_document(
        self,
        case_id: str,
        doc_id: str,
        *,
        user_id: str | None = None,
    ) -> bool:
        """Remove the document and all that came from it, and flag arguments that used it (FR-30)."""
        from backend.research.argument_map import ArgumentMapService  # it imports this package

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
                files = [doc_row["storage_key"], f"cases/{case_id}/pages/{doc_id}"]
                flagged = ArgumentMapService().flag_deleted_document(
                    cur, case_id, doc_id, user_id=self._resolve_user_id(user_id)
                )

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
                if cur.rowcount == 0:  # raising also brings the passages back
                    raise CasePermissionError("Only advocates on the case can delete its documents.")
                self._plan_deletion(cur, files)
                cur.execute("UPDATE cases SET updated_at = now() WHERE case_id = %s", (case_id,))

        self._delete_objects(files)

        _log_event(
            "case_document_deleted",
            case_id=case_id,
            doc_id=doc_id,
            deleted_passages=deleted_passages,
            flagged_arguments=flagged,
        )
        return True
