"""HTTP front-end of the sandbox runner: ``python -m sandbox_runner.service`` (default port 8090).

This is the only service that talks to Docker. It is therefore root-equivalent on its host and must sit
on a private network: every endpoint except the bare liveness probe requires the shared token
(``EVALBENCH_SANDBOX_TOKEN``, sent as ``X-Sandbox-Token``), and the process refuses to start without a
token unless it is bound to a loopback address.

Endpoints
    GET  /health       liveness only, no details, no auth
    GET  /v1/status    Docker / image availability (auth)
    POST /v1/execute   run a :class:`SandboxJob` (JSON), returns a :class:`SandboxResult` (auth)
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from eval_engine.agents.sandbox import (
    CommandNotAllowed,
    SandboxError,
    SandboxExecutor,
    SandboxJob,
    SandboxUnavailable,
)
from eval_engine.providers.redaction import redact
from sandbox_runner.runner import DockerSandbox

log = logging.getLogger("evalbench.sandbox.service")

TOKEN_HEADER = "X-Sandbox-Token"  # noqa: S105 - header name, not a credential
DEFAULT_PORT = 8090
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024 * 1024
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ServiceConfigError(RuntimeError):
    pass


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": redact(message)}}, status_code=status)


def create_app(
    sandbox: SandboxExecutor | None = None,
    *,
    token: str | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    max_concurrent_jobs: int = 4,
    allow_unauthenticated: bool = False,
) -> FastAPI:
    """Build the service. Without ``token`` the app only works when ``allow_unauthenticated`` is set, which
    :func:`main` does exclusively for loopback binds."""
    if not token and not allow_unauthenticated:
        raise ServiceConfigError("a sandbox token is required (EVALBENCH_SANDBOX_TOKEN)")
    runner: SandboxExecutor = sandbox or DockerSandbox()
    slots = threading.BoundedSemaphore(max_concurrent_jobs)
    app = FastAPI(title="EvalBench sandbox runner", docs_url=None, redoc_url=None, openapi_url=None)

    def authorized(request: Request) -> bool:
        if not token:
            return True
        supplied = request.headers.get(TOKEN_HEADER, "")
        return hmac.compare_digest(supplied.encode(), token.encode())

    async def read_body(request: Request) -> bytes | None:
        """Read at most ``max_request_bytes``; ``None`` means the limit was exceeded."""
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > max_request_bytes):
            return None
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > max_request_bytes:
                return None
        return bytes(body)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/status")
    async def status(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "unauthorized", f"missing or invalid {TOKEN_HEADER} header")
        current = await run_in_threadpool(runner.status)
        return current.model_dump(mode="json")

    @app.post("/v1/execute")
    async def execute(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "unauthorized", f"missing or invalid {TOKEN_HEADER} header")
        body = await read_body(request)
        if body is None:
            return _error(413, "payload_too_large", f"request body exceeds {max_request_bytes} bytes")
        try:
            job = SandboxJob.model_validate(json.loads(body))
        except (ValueError, ValidationError) as exc:
            return _error(422, "invalid_job", f"invalid job: {str(exc)[:1000]}")
        if not slots.acquire(blocking=False):
            return _error(429, "busy", f"all {max_concurrent_jobs} sandbox slots are in use; retry later")
        try:
            result = await run_in_threadpool(runner.run, job)
        except CommandNotAllowed as exc:
            return _error(422, "command_not_allowed", str(exc))
        except SandboxError as exc:
            return _error(422, "invalid_job", str(exc))
        except SandboxUnavailable as exc:
            return _error(503, "sandbox_unavailable", str(exc))
        finally:
            slots.release()
        return result.model_dump(mode="json")

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sandbox_runner.service", description=__doc__.split("\n")[0])
    parser.add_argument("--host", default=os.environ.get("EVALBENCH_SANDBOX_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EVALBENCH_SANDBOX_PORT", DEFAULT_PORT)))
    parser.add_argument("--max-request-bytes", type=int, default=int(os.environ.get("EVALBENCH_SANDBOX_MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES)))
    parser.add_argument("--max-concurrent-jobs", type=int, default=int(os.environ.get("EVALBENCH_SANDBOX_MAX_JOBS", 4)))
    args = parser.parse_args(argv)
    token = os.environ.get("EVALBENCH_SANDBOX_TOKEN") or None
    loopback = args.host in LOOPBACK_HOSTS
    if not token and not loopback:
        parser.exit(2, f"refusing to listen on {args.host} without EVALBENCH_SANDBOX_TOKEN: this service controls Docker.\n")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not token:
        log.warning("no EVALBENCH_SANDBOX_TOKEN set: accepting unauthenticated requests on loopback only")
    sandbox = DockerSandbox()
    try:
        removed = sandbox.cleanup_stale()
        if removed:
            log.info("removed %d stale sandbox container(s)", removed)
    except SandboxUnavailable as exc:
        log.warning("Docker is not available yet: %s", exc)
    import uvicorn

    app = create_app(
        sandbox, token=token, max_request_bytes=args.max_request_bytes, max_concurrent_jobs=args.max_concurrent_jobs,
        allow_unauthenticated=loopback,
    )  # fmt: skip
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
