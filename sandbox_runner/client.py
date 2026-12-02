"""HTTP client for the sandbox-runner service; implements the same protocol as the local library."""

from __future__ import annotations

from typing import Any

import httpx

from eval_engine.agents.sandbox import (
    CommandNotAllowed,
    SandboxError,
    SandboxJob,
    SandboxResult,
    SandboxStatus,
    SandboxUnavailable,
)
from sandbox_runner.service import TOKEN_HEADER


class SandboxClient:
    """Talks to ``sandbox_runner.service``. Every transport or server problem becomes
    :class:`SandboxUnavailable`, so callers fail closed exactly as with the in-process sandbox."""

    def __init__(self, base_url: str, token: str | None = None, *, timeout_s: float = 60.0, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {TOKEN_HEADER: token} if token else {}
        self._timeout_s = timeout_s
        self._client = client or httpx.Client(trust_env=False)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(self, method: str, path: str, *, json_body: Any = None, timeout: float) -> Any:
        try:
            response = self._client.request(method, f"{self.base_url}{path}", json=json_body, headers=self._headers, timeout=timeout)
        except httpx.HTTPError as exc:
            raise SandboxUnavailable(f"sandbox runner at {self.base_url} is unreachable: {type(exc).__name__}: {exc}") from exc
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if response.status_code == 200:
            return payload
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        message = str(error.get("message") or f"HTTP {response.status_code}")
        code = error.get("code")
        if code == "command_not_allowed":
            raise CommandNotAllowed(message)
        if response.status_code in (413, 422):
            raise SandboxError(message)
        if response.status_code == 401:
            raise SandboxUnavailable("sandbox runner rejected the token (check EVALBENCH_SANDBOX_TOKEN on both sides)")
        raise SandboxUnavailable(f"sandbox runner error ({response.status_code}): {message}")

    def status(self) -> SandboxStatus:
        try:
            status = SandboxStatus.model_validate(self._request("GET", "/v1/status", timeout=min(self._timeout_s, 30.0)))
        except SandboxUnavailable as exc:
            return SandboxStatus(available=False, reason=str(exc), mode="remote")
        status.mode = "remote"
        return status

    def run(self, job: SandboxJob) -> SandboxResult:
        # the server enforces the job's own limits; allow for image preparation on top of them
        timeout = job.limits.timeout_s + self._timeout_s + 600.0
        return SandboxResult.model_validate(self._request("POST", "/v1/execute", json_body=job.model_dump(mode="json"), timeout=timeout))
