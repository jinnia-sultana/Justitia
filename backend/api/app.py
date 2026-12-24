"""FastAPI application. Run with: uvicorn backend.api.app:app"""

from __future__ import annotations

import logging

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from backend.api.config import get_settings
from backend.api.errors import install_error_handlers
from backend.api.routes import admin, auth, cases, dashboard, documents, me, research
from backend.db.connection import db_session

# Invitation and reset tokens are part of the path, so request lines must not be logged.
logging.getLogger("uvicorn.access").disabled = True


def create_app() -> FastAPI:
    get_settings()  # refuse to start without a valid master key
    app = FastAPI(title="Justitia", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.limiter = auth.limiter
    install_error_handlers(app)

    @app.exception_handler(RateLimitExceeded)
    def _rate_limited(_: Request, __: RateLimitExceeded) -> JSONResponse:
        message = "Too many attempts from this network. Wait a minute and try again."
        return JSONResponse(
            {"error": {"code": "rate_limited", "message": message, "field": None}}, status_code=429
        )

    @app.middleware("http")
    async def _no_store(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    api = APIRouter(prefix="/api")
    for module in (auth, me, admin, cases, documents, dashboard, research):
        api.include_router(module.router)

    @api.get("/health")
    def health() -> dict:
        with db_session() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok"}

    app.include_router(api)
    return app


app = create_app()
