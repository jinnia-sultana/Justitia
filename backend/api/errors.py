"""One error shape for the whole API: {"error": {"code", "message", "field"}}."""

from __future__ import annotations

import json
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.cases.errors import (
    CaseClosedError,
    CaseConfirmationError,
    CaseNotFoundError,
    CasePermissionError,
    DocumentNotFoundError,
    DocumentStateError,
    DocumentValidationError,
)
from backend.storage.base import StorageCorruptError, StorageUnavailableError

logger = logging.getLogger("justitia.api")


class ApiError(Exception):
    """An expected refusal. `field` names the form field the message belongs to."""

    def __init__(self, status: int, code: str, message: str, field: str | None = None) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message
        self.field = field


def not_found(what: str) -> ApiError:
    return ApiError(404, "not_found", f"{what} not found.")


def case_closed() -> ApiError:
    return ApiError(409, "case_closed", "This case is closed. Reopen it to make changes.")


# What the case and storage code raises, as answers. None keeps the error's own message.
_CASE_ERRORS: dict[type[Exception], tuple[int, str, str | None, str | None]] = {
    CaseNotFoundError: (404, "not_found", "Case not found.", None),
    DocumentNotFoundError: (404, "not_found", "Document not found.", None),
    CasePermissionError: (403, "forbidden", None, None),
    CaseClosedError: (409, "case_closed", case_closed().message, None),
    DocumentStateError: (409, "document_busy", None, None),
    CaseConfirmationError: (422, "invalid", "This does not match the case name.", "name"),
    DocumentValidationError: (422, "invalid", None, "file"),
    StorageUnavailableError: (503, "storage_unavailable", "The file store does not answer. Try again in a minute.", None),
    StorageCorruptError: (500, "file_damaged", "This file cannot be opened. Tell your Admin.", None),
}


def _body(code: str, message: str, field: str | None) -> dict:
    return {"error": {"code": code, "message": message, "field": field}}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(_body(exc.code, exc.message, exc.field), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default body echoes the submitted value, which here can be a password.
        first = exc.errors()[0]
        field = next((str(p) for p in reversed(first["loc"]) if isinstance(p, str)), None)
        message = first["msg"].removeprefix("Value error, ")
        return JSONResponse(_body("invalid", message, field), status_code=422)

    for error_type, (status, code, message, field) in _CASE_ERRORS.items():

        def _case_error(_: Request, exc: Exception, status=status, code=code, message=message, field=field):
            if status >= 500:
                logger.error(json.dumps({"event": code, "error_type": type(exc).__name__}))
            return JSONResponse(_body(code, message or str(exc), field), status_code=status)

        app.exception_handler(error_type)(_case_error)
