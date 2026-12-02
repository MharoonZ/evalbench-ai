"""FastAPI application factory."""

from __future__ import annotations

import importlib
import logging
import pkgutil
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text

from evalbench_api import __version__
from evalbench_api.config import get_settings
from evalbench_api.db import get_engine
from evalbench_api.errors import envelope, install_error_handlers

API_PREFIX = "/api/v1"
log = logging.getLogger("evalbench.api")

DESCRIPTION = """
EvalBench AI — reproducible evaluation of LLMs, coding agents, RAG pipelines, inference endpoints and
classical ML models.

* All errors use the envelope `{"error": {"code", "message", "details"}}`.
* List endpoints return `{"items", "total", "limit", "offset"}`.
* Authenticate with `X-API-Key` (or `Authorization: Bearer`), unless the server runs in local demo mode.
* Results produced by the deterministic mock provider are flagged `is_mock` / `is_synthetic`.
"""


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="EvalBench AI API",
        version=__version__,
        description=DESCRIPTION,
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
        openapi_url=f"{API_PREFIX}/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Disposition", "X-Request-ID", "Idempotent-Replay", "X-Dataset-Fingerprint", "X-Content-SHA256",
            "X-Records", "X-Excluded-No-Winner", "X-Excluded-Unresolved", "X-EvalBench-Is-Mock",
        ],
    )

    @app.middleware("http")
    async def _limits_and_request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        limit = get_settings().max_request_bytes
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                too_large = int(declared) > limit
            except ValueError:
                return JSONResponse(envelope("bad_request", "invalid Content-Length header"), status_code=400)
            if too_large:
                return JSONResponse(envelope("payload_too_large", f"request body exceeds {limit} bytes"), status_code=413)
        elif request.method in {"POST", "PUT", "PATCH"}:
            # chunked upload without a declared length: enforce the limit while reading
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > limit:
                    return JSONResponse(envelope("payload_too_large", f"request body exceeds {limit} bytes"), status_code=413)
            request._body = bytes(body)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    install_error_handlers(app)

    api = APIRouter(prefix=API_PREFIX)

    @api.get("/health", tags=["meta"])
    def health() -> dict[str, Any]:
        """Liveness plus dependency status."""
        db_ok = True
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        s = get_settings()
        return {
            "status": "ok" if db_ok else "degraded",
            "version": __version__,
            "database": "ok" if db_ok else "unreachable",
            "execution_mode": s.execution_mode,
            "auth_mode": s.auth_mode,
        }

    import evalbench_api.routers as routers_pkg

    for mod in sorted(pkgutil.iter_modules(routers_pkg.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{routers_pkg.__name__}.{mod.name}")
        router = getattr(module, "router", None)
        if router is not None:
            api.include_router(router)
    app.include_router(api)
    return app


app = create_app()
