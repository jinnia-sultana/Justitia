"""Case documents: upload, status, corrections, download and deletion (FR-23 to FR-30)."""

from __future__ import annotations

from pathlib import PurePath
from typing import Annotated, AsyncIterator
from urllib.parse import quote

from fastapi import APIRouter, Depends, Request, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from backend.api.audit import audit
from backend.api.errors import ApiError, not_found
from backend.api.routes.cases import open_case, refuse_closed
from backend.api.session import CurrentUser, current_user
from backend.cases import CaseRepository, PreExtractedPage, get_max_upload_bytes, save_page_correction
from backend.cases.schemas import DocumentType
from backend.db.connection import db_session
from backend.storage import StorageCorruptError

MAX_TEXT_LAYER_BYTES = 32 * 1024 * 1024
MAX_PAGES = 5000


def _member(case_id: str, user: CurrentUser = Depends(current_user)) -> CurrentUser:
    """A dependency, so that a non-member gets 404 before anything they sent is read."""
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        open_case(cur, case_id)
    return user


router = APIRouter(prefix="/cases/{case_id}/documents")
Member = Annotated[CurrentUser, Depends(_member)]
PageText = Annotated[str, Field(max_length=200_000)]


# --- What the interface says about a failure. The stored error can hold technical detail. ---

_PROBLEMS = {
    "WorkerStopped": "Reading this file stopped before it finished, several times.",
    "StorageUnavailableError": "The file store did not answer.",
    "StorageCorruptError": "The stored file is damaged. Upload it again.",
    "FileNotFoundError": "The stored file is missing. Upload it again.",
    "FileDataError": "The file is damaged or is not a real PDF.",
    "EmptyFileError": "The file is damaged or is not a real PDF.",
    "UnidentifiedImageError": "The image is damaged and cannot be opened.",
    "OSError": "Text recognition could not load its model. Tell your Admin.",
    "ModuleNotFoundError": "Text recognition is not installed on the server. Tell your Admin.",
}


def _explained(document: dict) -> dict:
    """The document with `problem`, a sentence for people, in place of the stored error."""
    kind, _, detail = (document.pop("error_message") or "").partition(": ")
    if document["status"] != "failed":
        problem = None
    elif kind == "DocumentValidationError":
        problem = detail
    else:
        problem = _PROBLEMS.get(kind, "Something went wrong while reading this file.")
    return {**document, "problem": problem}


# --- Listing and uploading -----------------------------------------------------------


@router.get("")
def list_documents(case_id: str, user: Member) -> list[dict]:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT doc_id, filename, doc_type, status, page_count, local_only, created_at, error_message
            FROM case_documents WHERE case_id = %s ORDER BY created_at DESC LIMIT 1000
            """,
            (case_id,),
        )
        documents = cur.fetchall()
    return [_explained(d) for d in documents]


class _InMemoryParser(MultiPartParser):
    """Keeps the upload in memory: the standard parser writes it to disk unencrypted."""

    spool_max_size = 0  # never roll over


class _UploadFields(BaseModel):
    doc_type: DocumentType = "other"
    local_only: bool = False


_PAGES = TypeAdapter(Annotated[list[PreExtractedPage], Field(max_length=MAX_PAGES)])


async def _read_upload(request: Request) -> tuple[UploadFile, _UploadFields, list[PreExtractedPage]]:
    limit = get_max_upload_bytes()
    too_large = ApiError(
        413, "too_large", f"This file is larger than the limit of {limit // 1024**2} MB.", "file"
    )

    async def body() -> AsyncIterator[bytes]:
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit + MAX_TEXT_LAYER_BYTES:
                raise too_large
            yield chunk

    unreadable = ApiError(422, "invalid", "The upload could not be read. Try again.", "file")
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise unreadable
    try:
        form = await _InMemoryParser(
            request.headers, body(), max_files=1, max_fields=3, max_part_size=MAX_TEXT_LAYER_BYTES
        ).parse()
    except MultiPartException:
        raise unreadable from None
    file = form.get("file")
    if not isinstance(file, UploadFile) or not file.filename:
        raise ApiError(422, "invalid", "Choose a file.", "file")
    if (file.size or 0) > limit:
        raise too_large
    try:
        fields = _UploadFields.model_validate({k: v for k, v in form.items() if k in _UploadFields.model_fields})
        pages = await run_in_threadpool(_PAGES.validate_json, form.get("pages") or "[]")
    except ValidationError as exc:
        field = str(exc.errors()[0]["loc"][0]) if exc.errors()[0]["loc"] else None
        raise ApiError(422, "invalid", "This value is not allowed.", field) from None
    return file, fields, pages


@router.post("", status_code=201)
async def upload_document(request: Request, case_id: str, user: Member) -> dict:
    """Multipart: `file`, `doc_type`, `local_only` and `pages`, the text pdf.js found (FR-25)."""

    def refuse_if_closed() -> None:
        with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
            refuse_closed(open_case(cur, case_id))

    await run_in_threadpool(refuse_if_closed)  # before the browser sends 100 MB for nothing
    file, fields, pages = await _read_upload(request)

    def store() -> dict:
        document = CaseRepository(user_id=user.id).register_document(
            case_id,
            PurePath(file.filename.replace("\\", "/")).name[-255:],
            file.file.read(),
            mime_type=None,  # decided from the content and the extension, not the browser's guess
            doc_type=fields.doc_type,
            local_only=fields.local_only,
            uploaded_by=user.id,
            browser_pages=pages,
        )
        _record(request, user, "document.upload", case_id, document.doc_id)
        return {"doc_id": document.doc_id}

    return await run_in_threadpool(store)


def _record(request: Request, user: CurrentUser, action: str, case_id: str, doc_id: str) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor() as cur:
        audit(cur, request, action, actor_id=user.id, target_type="document", target_id=doc_id, case_id=case_id)


# --- One document ----------------------------------------------------------------------


def _document(cur, case_id: str, doc_id: str) -> dict:
    cur.execute(
        """
        SELECT d.doc_id, d.filename, d.mime_type, d.file_size_bytes, d.doc_type, d.status, d.page_count,
               d.local_only, d.created_at, d.error_message, d.storage_key, u.name AS uploaded_by_name
        FROM case_documents d LEFT JOIN users u ON u.id = d.uploaded_by
        WHERE d.case_id = %s AND d.doc_id = %s
        """,
        (case_id, doc_id),
    )
    document = cur.fetchone()
    if document is None:
        raise not_found("Document")
    return document


@router.get("/{doc_id}")
def view_document(case_id: str, doc_id: str, user: Member) -> dict:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        document = _document(cur, case_id, doc_id)
        cur.execute(
            """
            SELECT page_number, source_mode, needs_review, is_handwritten, ocr_confidence,
                   corrected_at IS NOT NULL AS corrected
            FROM case_document_pages WHERE case_id = %s AND doc_id = %s ORDER BY page_number
            """,
            (case_id, doc_id),
        )
        pages = cur.fetchall()
    del document["storage_key"]
    return {**_explained(document), "pages": pages}


class DocumentChange(BaseModel):
    doc_type: DocumentType | None = None
    local_only: bool | None = None


@router.patch("/{doc_id}", status_code=204)
def change_document(request: Request, case_id: str, doc_id: str, body: DocumentChange, user: Member) -> None:
    repo = CaseRepository(user_id=user.id)
    if body.local_only is not None:
        repo.set_document_local_only(case_id, doc_id, body.local_only)
        _record(request, user, f"document.{'mark' if body.local_only else 'unmark'}_local_only", case_id, doc_id)
    if body.doc_type is not None:
        repo.set_document_type(case_id, doc_id, body.doc_type)
        _record(request, user, "document.change_type", case_id, doc_id)


@router.post("/{doc_id}/retry", status_code=204)
def retry_document(request: Request, case_id: str, doc_id: str, user: Member) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _document(cur, case_id, doc_id)
    CaseRepository(user_id=user.id).retry_document(case_id, doc_id)
    _record(request, user, "document.retry", case_id, doc_id)


@router.delete("/{doc_id}", status_code=204)
def delete_document(request: Request, case_id: str, doc_id: str, user: Member) -> None:
    if not CaseRepository(user_id=user.id).delete_document(case_id, doc_id):
        raise not_found("Document")
    _record(request, user, "document.delete", case_id, doc_id)


def _file(user: CurrentUser, storage_key: str) -> bytes:
    try:
        return CaseRepository(user_id=user.id).files().get(storage_key)
    except FileNotFoundError:
        raise StorageCorruptError("The file is missing from the store") from None


@router.get("/{doc_id}/file")
def download_document(request: Request, case_id: str, doc_id: str, user: Member) -> Response:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        document = _document(cur, case_id, doc_id)
    content = _file(user, document["storage_key"])
    _record(request, user, "document.download", case_id, doc_id)
    disposition = f"attachment; filename*=UTF-8''{quote(document['filename'], safe='')}"
    return Response(content, media_type=document["mime_type"], headers={"Content-Disposition": disposition})


# --- Pages: the text next to the scan (FR-28) -------------------------------------------


def _page(cur, case_id: str, doc_id: str, page_number: int) -> dict:
    cur.execute(
        """
        SELECT page_number, source_mode, raw_text, corrected_text, needs_review, is_handwritten,
               ocr_confidence, page_image_key
        FROM case_document_pages WHERE case_id = %s AND doc_id = %s AND page_number = %s
        """,
        (case_id, doc_id, page_number),
    )
    page = cur.fetchone()
    if page is None:
        raise not_found("Page")
    return page


@router.get("/{doc_id}/pages/{page_number}")
def view_page(request: Request, case_id: str, doc_id: str, page_number: int, user: Member) -> dict:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        page = _page(cur, case_id, doc_id, page_number)
        audit(cur, request, "document.view_page", actor_id=user.id, target_type="document", target_id=doc_id,
              case_id=case_id)
    has_image = page.pop("page_image_key") is not None
    return {**page, "has_image": has_image}


@router.get("/{doc_id}/pages/{page_number}/image")
def page_image(case_id: str, doc_id: str, page_number: int, user: Member) -> Response:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        key = _page(cur, case_id, doc_id, page_number)["page_image_key"]
    if key is None:
        raise not_found("Page scan")
    return Response(_file(user, key), media_type="image/png")


class Correction(BaseModel):
    text: PageText


@router.put("/{doc_id}/pages/{page_number}", status_code=204)
def correct_page(
    request: Request, case_id: str, doc_id: str, page_number: int, body: Correction, user: Member
) -> None:
    with db_session(user_id=user.id) as conn, conn.cursor(row_factory=dict_row) as cur:
        _page(cur, case_id, doc_id, page_number)
    save_page_correction(
        CaseRepository(user_id=user.id), case_id, doc_id, page_number, body.text, corrected_by=user.id
    )
    _record(request, user, "document.correct_page", case_id, doc_id)
