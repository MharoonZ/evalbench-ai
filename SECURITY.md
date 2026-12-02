# Security

EvalBench AI is designed for **authorized evaluation workloads on infrastructure you control**
(local machines, private CI, a trusted team server). It is not hardened for hostile multi-tenant use.

## Threat model

| Asset | Threat | Mitigation |
|-------|--------|------------|
| Provider API keys | Leak through DB, logs, API responses or the browser | Keys are never stored: a model config only names an environment variable (`api_key_env`), restricted to an allowlist so arbitrary server variables cannot be exfiltrated to a user-chosen endpoint. A redaction filter scrubs key-shaped strings and known secret values from logs, traces and sandbox output. |
| Host machine | Model-generated code execution | Generated code runs only in `sandbox_runner` containers: one container per attempt, non-root UID, `--network none`, `--cap-drop ALL`, `no-new-privileges`, read-only root filesystem, tmpfs scratch, memory/CPU/PID/time limits, no host bind mounts, forced cleanup. If Docker is unavailable the runner refuses to execute — there is **no host fallback**. |
| Docker socket | Container escape via socket | Only the `sandbox-runner` service can reach Docker. The API, workers, web app and evaluation containers never mount the socket. |
| Judge integrity | Prompt injection from evaluated output or retrieved documents | Untrusted text is wrapped in per-request random delimiters, declared as data, and never mixed with instructions; judge output is schema-validated and out-of-range scores are rejected. |
| Test integrity | Candidate patch edits the tests or the harness | Patches touching protected paths are rejected; held-out tests are injected after the patch and are never visible to the agent; protected files are hash-checked before execution. |
| API | Oversized bodies, unauthenticated access, replayed requests | Request size limit middleware, API-key authentication (hashed at rest) with roles, idempotency keys, audit log. |
| Server-side requests | SSRF through user-defined model endpoints | Optional endpoint host allowlist (`EVALBENCH_ALLOWED_ENDPOINT_HOSTS`); documented below. |

## Important limitations

- **Docker is not a sufficient boundary for hostile multi-tenant workloads.** Containers share the host
  kernel. Before exposing code execution to untrusted users, run attempts inside gVisor, Kata Containers or
  Firecracker microVMs, on dedicated hosts, with egress filtering.
- The `sandbox-runner` service needs Docker access and is therefore root-equivalent on its host. Keep it on
  a private network with its shared token set, or run it against a rootless / remote Docker daemon.
- Tests run in the same container as the candidate code. A malicious candidate could try to forge test
  reports; exit codes and JUnit output are cross-checked, but treat results from adversarial code as advisory.
- `EVALBENCH_AUTH_MODE=disabled` exists for the local offline demo only. Never expose it to a network.
- Safety evaluations use synthetic secrets and mock tools only. Do not point them at systems you do not own.

## Reporting a vulnerability

Open a private security advisory on the repository. Please do not file public issues for vulnerabilities.
