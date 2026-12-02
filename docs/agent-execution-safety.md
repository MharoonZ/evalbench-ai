# Agent execution safety

EvalBench evaluates code written by models: candidate patches and, in agent mode, commands an agent decides
to run. That code is **untrusted**. This document describes where it runs, what contains it, how each
control is tested, and — just as important — what the controls do *not* give you.

> **Read this first.** The sandbox is ordinary Docker with a hardened configuration. Containers share the
> host kernel, so **ordinary Docker isolation is not a sufficient security boundary for hostile
> multi-tenant workloads**. It is appropriate for evaluating models on infrastructure you control. If
> people you do not trust can submit code, or if a kernel escape would be costly, run the evaluation
> containers under **gVisor**, **Kata Containers** or in **Firecracker microVMs** (see
> [Stronger isolation](#stronger-isolation)), on dedicated hosts with egress filtering.

## Components and trust boundaries

```
API / workers (no Docker access)                 sandbox-runner (the only Docker client)        Docker daemon
┌──────────────────────────────┐  HTTP + token  ┌─────────────────────────────────────┐ CLI    ┌───────────────────────────┐
│ eval_engine.agents           │ ─────────────▶ │ sandbox_runner.service               │ ─────▶ │ one container per job     │
│  validate patch, apply it to │  SandboxJob    │ sandbox_runner.runner.DockerSandbox  │        │ uid 1000, no network,     │
│  an in-memory workspace,     │ ◀───────────── │  validate → prepare image → run →    │        │ read-only root, tmpfs,    │
│  parse + score results       │  SandboxResult │  always remove                       │        │ cgroup limits             │
└──────────────────────────────┘                └─────────────────────────────────────┘        └───────────────────────────┘
```

* `eval_engine/agents` is pure Python. It never executes candidate code and never writes it to the host
  filesystem: a workspace is a `{path: bytes}` mapping in memory, patches are applied by a pure-Python
  implementation (no `git apply`, no `patch`), and the agent's file tools edit that mapping.
* `sandbox_runner` is the only component that runs untrusted code, and it does so only inside containers.
  It drives the `docker` CLI through `subprocess` with argv lists — never a shell, never the Docker SDK.
* The engine depends on the sandbox only through the two-method `SandboxExecutor` protocol
  (`run(job)`, `status()`), implemented by `DockerSandbox` (in-process), `SandboxClient` (HTTP) and by
  scripted fakes in unit tests.

### Fail closed

If Docker is missing, the daemon is unreachable, the image cannot be built, the container cannot be
started, the runner service is unreachable or the token is wrong, the executor raises
`SandboxUnavailable`. **There is no code path that executes a job's commands on the host**:
`sandbox_runner/runner.py` contains exactly two process-spawning calls and both have an argv that starts
with the docker binary. Callers turn the error into "unavailable" (API: HTTP 503 at request time or a
`FAILED` attempt with the reason; CLI: exit code 5); they never turn it into a score.

## Threat model

| # | Threat | Control |
|---|--------|---------|
| T1 | Candidate code reads or modifies host files, credentials or other workloads | No bind mounts, no volumes, read-only root filesystem, non-root uid, all capabilities dropped, default seccomp profile, `no-new-privileges` |
| T2 | Candidate code exfiltrates data or attacks the network | `--network none` during every untrusted execution |
| T3 | Candidate code takes over Docker | The Docker socket is never mounted; only the runner process talks to the daemon |
| T4 | Secrets leak into the container | The container environment is an explicit constant list; host variables are never forwarded; the docker client itself gets only daemon-connection variables |
| T5 | Resource exhaustion (CPU, memory, processes, disk, time, output) | cgroup limits for memory (+swap), CPUs and pids; tmpfs size limits; wall-clock kill; bounded output capture; bounded request and archive sizes |
| T6 | State leaks between attempts | One fresh container per job; nothing persists; forced removal also after timeouts and errors |
| T7 | Hostile patch or archive escapes the workspace | Structural validation (absolute paths, `..`, `.git`, symlinks, submodules, binary blobs); archives are parsed in memory and re-packed; nothing is extracted on the host |
| T8 | Candidate tampers with the tests or the harness | Protected paths (tests, `conftest.py`, pytest/packaging config, `sitecustomize.py`, `*.pth`), hash verification before execution, held-out tests injected only afterwards and only into their own container |
| T9 | Candidate forges test results | JUnit report is cross-checked against the runner's exit code; inconsistent results are not scored (see residual risks) |
| T10 | Dependency installation executes untrusted code | Dependencies are installed only in a separate preparation stage from the task's declared package list, wheels only, never during execution |
| T11 | Agent runs arbitrary commands | Allowlisted command shapes, argv lists only, validated before a container exists |
| T12 | Abuse of the runner service | Shared-token authentication, refuses to start unauthenticated on a non-loopback address, request size limit, concurrency limit |
| T13 | Secrets in logs and traces | All captured output passes through `redact()` and `bounded()` |

Out of scope: kernel vulnerabilities and container-runtime escapes (mitigate with the stronger runtimes
below), side channels (timing, cache), and denial of service against the Docker daemon itself by a task
author — task authors are trusted to define commands and package lists.

## Isolation controls and how each is tested

The container is created with these flags (`sandbox_runner.runner.container_flags`; the list is also
recorded verbatim in `sandbox_info.flags` of every result):

```
docker run --detach
  --name evalbench-sbx-<job>-<random>
  --label evalbench.sandbox=1 --label evalbench.job=<job id> --label evalbench.created=<epoch>
  --pull never
  --network none
  --user 1000:1000
  --cap-drop ALL
  --security-opt no-new-privileges
  --read-only
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=<tmp_mb>m,uid=1000,gid=1000,mode=1777
  --tmpfs /workspace:rw,noexec,nosuid,nodev,size=<workspace_mb>m,uid=1000,gid=1000,mode=0755
  --memory <memory_mb>m --memory-swap <memory_mb>m
  --cpus <cpus>
  --pids-limit <pids>
  --ulimit core=0 --ulimit nofile=1024:1024
  --ipc private --shm-size 16m
  --log-driver none
  --hostname sandbox
  --workdir /workspace
  --stop-signal KILL
  --entrypoint sleep
  [--runtime <EVALBENCH_SANDBOX_RUNTIME>]
  --env HOME=/tmp --env PATH=/usr/local/bin:/usr/bin:/bin --env LANG=C.UTF-8 --env TZ=UTC --env NO_COLOR=1
  --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 --env PYTHONHASHSEED=0 [--env <task var>=<value> ...]
  <image> <timeout + 20>
```

The container's main process is `sleep <timeout + 20>`, so it disappears on its own even if the runner
crashes. The workspace is streamed in with `docker exec --interactive <name> tar -x -f - -C /workspace`
(the tar process runs as uid 1000 inside the container, so the files are owned by the sandbox user);
each allowlisted command then runs via `docker exec --workdir /workspace <name> <argv...>`; finally
`docker rm --force --volumes <name>` runs in a `finally` block.

Never present: `--privileged`, `-v` / `--volume` / `--mount`, `--device`, `--cap-add`, `--pid`/`--network`
host modes, `--volumes-from`, and bare `--env NAME` (which would copy a host value).

All tests below live in `tests/security/`. Tests marked 🐳 run real containers
(`@pytest.mark.sandbox`, skipped automatically without Docker); the others need no Docker.

| Control | Test (file `test_security_sandbox_isolation.py` unless noted) |
|---------|------|
| One fresh container per attempt/job | 🐳 `test_every_job_gets_a_fresh_container`, 🐳 `test_live_container_configuration_as_seen_by_the_daemon` (exactly one container per job) |
| Non-root uid | 🐳 `test_runs_as_non_root_user` (uid/gid 1000, `setuid(0)` fails), 🐳 live `Config.User` |
| Never privileged | 🐳 live `HostConfig.Privileged is False`; 🐳 `test_all_capabilities_dropped_and_no_new_privileges` (seccomp filter active); `tests/unit/sandbox/test_sandbox_runner_unit.py::test_container_flags_contain_every_isolation_control` |
| No host bind mounts, no volumes | 🐳 `test_no_host_bind_mounts_and_no_docker_socket` (every mount in `/proc/self/mountinfo` is overlay, kernel-virtual or tmpfs), 🐳 live `HostConfig.Binds` / `Mounts` empty |
| Workspace materialized as sandbox uid | 🐳 `test_workspace_is_materialized_owned_by_the_sandbox_user` |
| `--network none` | 🐳 `test_no_network` (only `lo`, connect and DNS fail), 🐳 live `NetworkMode == "none"` |
| `--cap-drop ALL` | 🐳 `test_all_capabilities_dropped_and_no_new_privileges` (all five capability sets are 0, `mknod` fails) |
| `no-new-privileges` | 🐳 same test (`NoNewPrivs: 1`), 🐳 live `SecurityOpt` |
| Read-only root filesystem | 🐳 `test_root_filesystem_is_read_only` |
| Size-limited tmpfs `/tmp` | 🐳 `test_tmp_is_a_size_limited_tmpfs` (16 MiB write into a 4 MiB tmpfs fails with ENOSPC; `noexec`, `nosuid`) |
| Memory limit, swap disabled | 🐳 `test_memory_limit_is_enforced`, 🐳 live `Memory == MemorySwap` |
| CPU limit | 🐳 live `NanoCpus` |
| PID limit | 🐳 `test_pid_limit_stops_fork_bombs` |
| Wall-clock timeout, kill | 🐳 `test_wall_clock_timeout_kills_and_cleans_up` (also kills forked children; later commands are skipped), 🐳 `test_per_command_timeout` |
| Host environment not passed in | 🐳 `test_host_environment_is_not_passed_in` (a host secret variable is set for the test and must be invisible; the full variable set is compared against the explicit list); `test_sandbox_runner_unit.py::test_environment_is_always_passed_as_explicit_name_value_pairs`, `::test_docker_client_environment_excludes_host_secrets` |
| Cleanup always (success, command failure, timeout, error) | 🐳 `test_cleanup_after_success_error_and_command_failure` (no containers and no volumes left), 🐳 timeout test, 🐳 `test_stale_containers_from_a_crashed_runner_are_swept`; `test_sandbox_runner_unit.py::test_container_is_removed_even_when_materialization_fails`, `::test_failed_container_start_is_unavailable_and_still_cleans_up` |
| Output bounded and redacted | 🐳 `test_output_is_bounded_and_redacted` (3 MB of output kept to 10 kB head+tail; an API-key-shaped string is replaced), 🐳 `test_output_files_are_bounded`; `test_sandbox_runner_unit.py::test_capture_bounds_memory_and_marks_truncation` |
| Docker socket never mounted | 🐳 `test_no_host_bind_mounts_and_no_docker_socket` |
| Dependencies only in the preparation stage | 🐳 `test_candidate_cannot_install_packages_at_run_time`, 🐳 `test_dependency_preparation_stage_builds_a_cached_derived_image`; `test_sandbox_runner_unit.py::test_package_requirements_that_could_smuggle_options_or_shell_are_rejected` |
| Allowlisted command shapes | `tests/unit/agents/test_coding_evaluation.py::test_everything_else_is_rejected`, `test_sandbox_runner_unit.py::test_invalid_jobs_are_rejected_before_docker_is_touched` |
| Fail closed, no host execution | `test_security_fail_closed.py` (missing/broken/non-executable docker binary, daemon down, build failure, start failure — a marker file that host execution would create must not exist; CLI exits 5; evaluator propagates) |
| No shell, no docker-py, argv always starts with the docker binary | `test_security_fail_closed.py::test_no_shell_no_docker_sdk_no_dynamic_execution`, `::test_every_process_started_by_the_runner_is_the_docker_cli`, `::test_only_two_modules_spawn_processes_and_only_trusted_binaries` (AST checks of the source) |
| Hostile patches and archives | `test_security_patch_safety.py` (13 path/symlink/binary attacks → `patch_rejected`; 10 test/harness tampering attempts → `integrity_violation`; hostile tar members rejected before Docker is contacted) |
| Service authentication and size limits | `tests/unit/sandbox/test_sandbox_service.py` |

### Why tmpfs instead of a named volume

The workspace lives in a tmpfs that belongs to the container. Compared with a named volume this (a) has a
hard size limit, so candidate code cannot fill the host disk, (b) is charged to the container's memory
cgroup, (c) leaves nothing to clean up on the host — removing the container removes the data — and (d)
is never visible to any other container. The cost: workspace bytes count against the memory limit, so a
task with a large repository needs `limits.memory_mb` raised accordingly (`workspace_mb` defaults to 128).

### Dependency preparation stage

Evaluation containers have no network, so nothing can be installed while candidate code runs. Instead:

1. The base image is built from `infrastructure/sandbox/Dockerfile` on first use and tagged
   `evalbench-sandbox:py312-<first 12 hex of sha256(Dockerfile)>` (Python 3.12 slim, pytest, ruff, user
   `sandbox` uid 1000, `/workspace`).
2. If a task lists `setup.packages`, a derived image
   `evalbench-sandbox-deps:<first 16 hex of sha256(base tag + sorted packages)>` is built once and reused.
   Requirements must match `name[extras]<specifiers>`; URLs, paths and options are rejected, and pip runs
   with `--only-binary :all:` so no package build script runs.

This stage has network access and runs only the trusted, task-defined package list — never candidate
code. Hosts behind a TLS-inspecting proxy can pass a CA bundle (`EVALBENCH_SANDBOX_BUILD_CA_BUNDLE`, or
the conventional `PIP_CERT` / `REQUESTS_CA_BUNDLE`); it is supplied as a BuildKit secret mount and is not
stored in any image layer. Images are never pulled implicitly at run time (`--pull never`).

### Command allowlist

Only these shapes run (argv lists; there is no shell at any layer):

```
python -m pytest [args...]          pytest [args...]
python -m ruff check|format [...]   ruff check|format [...]
python <relative/file.py> [args...]
```

A task can add argv prefixes with `allowed_commands` (for example `["python", "-m", "mypackage"]`). Shells,
`env`, `sudo`, `pip`, network tools, `python -c` and bare `python` can never be allowlisted. Arguments may
not contain `..` segments or absolute paths outside `/workspace` and `/tmp`. The allowlist keeps agents
on predictable rails; it is not the containment boundary — the container is.

### Test integrity

* Protected by default: the task's `protected_paths`, its public tests, every held-out test path, and
  `conftest.py`, `pytest.ini`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `sitecustomize.py`,
  `usercustomize.py`, `*.pth` anywhere in the tree.
* A patch touching a protected path is rejected before it is applied (`integrity_violation`). The agent's
  file tools refuse such writes. Independently of how a workspace was produced, the SHA-256 of every
  protected file is compared against the pristine snapshot before anything is executed.
* Held-out tests are not part of the repository, never appear in prompts or tool results, and are overlaid
  only in the container that runs them. The public tests and the linter run in a *different* container,
  so code triggered by public tests cannot read or influence the held-out run.
* These outcomes are recorded results (`outcome` field, no scores), not crashes.

## The runner service

`python -m sandbox_runner.service` (default `127.0.0.1:8090`).

| Endpoint | Auth | Purpose |
|----------|------|---------|
| `GET /health` | none | liveness only (`{"status": "ok"}`) |
| `GET /v1/status` | token | Docker version, base image, availability |
| `POST /v1/execute` | token | body: `SandboxJob` JSON (base64 workspace tar, optional patch, overlay files, commands, packages, limits); response: `SandboxResult` |

* The token comes from `EVALBENCH_SANDBOX_TOKEN` and is sent as `X-Sandbox-Token` (compared in constant
  time). Without a token the process **refuses to start** unless bound to a loopback address.
* Requests larger than `EVALBENCH_SANDBOX_MAX_REQUEST_BYTES` (default 32 MiB) get 413, also when sent
  chunked. At most `EVALBENCH_SANDBOX_MAX_JOBS` (default 4) jobs run concurrently; further requests get 429.
* Invalid jobs (unsafe archive, patch, command) get 422 before Docker is contacted; Docker problems get 503.

## Residual risks

1. **Shared kernel.** A kernel or runtime vulnerability can defeat every control above. This is the
   reason for the recommendation at the top.
2. **Tests share a container with candidate code.** The test runner imports the candidate, so candidate
   code runs with the same uid in the same container as the tests and can, in principle, monkeypatch the
   test framework, overwrite the JUnit file or call `os._exit(0)`. Cross-checking exit code and report
   catches clumsy forgeries only. Treat scores of adversarial code as advisory; for high-stakes use, run
   the tests from a separate, trusted process against the candidate over a narrow interface.
3. **The runner is root-equivalent.** Whoever can call the runner's API or reach the Docker socket
   controls the host. Keep the service on a private network with a strong token, or point it at a
   rootless or remote daemon.
4. **Held-out tests appear in results.** Failure messages and logs of the held-out run are stored with
   the attempt and shown to API users. Do not feed attempt details back to the model under evaluation.
5. **Resource accounting is approximate.** Peak memory and CPU time come from the container's cgroup and
   include the test runner; when a container is killed they are reported as `null` with the reason.
6. **Timeouts kill the whole container.** A per-command timeout cannot kill only one `docker exec`
   process tree, so later commands of that job are reported as skipped.
7. **Preparation stage trusts the package index.** Wheels are not executed at install time, but they are
   imported at test time inside the sandbox — pin versions in `setup.packages`.
8. **Git clones run on the host.** `repo.url` tasks use the host's `git` (hooks disabled, symlinks not
   materialized, content never executed). This path needs network access and is exercised in tests only
   against a local `file://` repository.

## Stronger isolation

Set `EVALBENCH_SANDBOX_RUNTIME` to an OCI runtime registered with the daemon; it is passed as
`--runtime` and recorded in `sandbox_info.runtime`:

| Runtime | Value | Notes |
|---------|-------|-------|
| gVisor | `runsc` | user-space kernel; good default for untrusted code |
| Kata Containers | `kata` / `kata-runtime` | each container in a lightweight VM |
| Firecracker | via Kata (`kata-fc`) or firecracker-containerd | microVM per container |

These were **not exercised** in the development environment of this repository (only runc was
available); the flag is plumbed through and unit-tested, the runtimes themselves are not.

## Operational guidance

* Run `sandbox-runner` as its own service; mount the Docker socket **only** there. API, workers and the
  web app must not have it. Prefer a dedicated host or VM for the Docker daemon used by the runner.
* Always set `EVALBENCH_SANDBOX_TOKEN` (long, random) on the runner and the same value as
  `EVALBENCH_SANDBOX_TOKEN` for API and workers, together with `EVALBENCH_SANDBOX_URL`.
* `EVALBENCH_SANDBOX_LOCAL=true` makes the API process drive Docker itself. It exists for local
  development and tests; do not use it in a shared deployment (it makes the API root-equivalent).
* Pre-build the image (`evalbench coding sandbox-check`) so the first evaluation does not wait for a build,
  and so the runner does not need registry access later.
* Give the runner's Docker host no route to internal networks; evaluation containers have no network, but
  image builds do.
* Stale containers (label `evalbench.sandbox=1`) are swept when the service starts
  (`DockerSandbox.cleanup_stale`). `docker ps -a --filter label=evalbench.sandbox=1` should be empty when idle.
* Without Docker (for example on a locked-down CI runner) nothing executes. Produce results elsewhere with
  `evalbench coding run --json --out results.json` and import them
  (`POST /api/v1/coding/tasks/{id}/attempts/import`); imported attempts are flagged
  `result_source="imported"`, `manifest.verified=false`.

## Environment variables

| Variable | Used by | Meaning |
|----------|---------|---------|
| `EVALBENCH_SANDBOX_URL` | API, workers | Base URL of the runner service (e.g. `http://sandbox-runner:8090`) |
| `EVALBENCH_SANDBOX_TOKEN` | API, workers, runner | Shared token |
| `EVALBENCH_SANDBOX_LOCAL` | API, workers | `true`: use Docker in-process (development only). Ignored when a URL is set |
| `EVALBENCH_SANDBOX_HOST` / `EVALBENCH_SANDBOX_PORT` | runner | Bind address (default `127.0.0.1`) and port (default `8090`) |
| `EVALBENCH_SANDBOX_MAX_REQUEST_BYTES` / `EVALBENCH_SANDBOX_MAX_JOBS` | runner | Request size limit, concurrent jobs |
| `EVALBENCH_SANDBOX_IMAGE` | runner / local | Use this pre-built image instead of building from the Dockerfile (never pulled implicitly) |
| `EVALBENCH_SANDBOX_DOCKERFILE` | runner / local | Alternative Dockerfile for the base image |
| `EVALBENCH_SANDBOX_RUNTIME` | runner / local | OCI runtime (`runsc`, `kata`, ...) |
| `EVALBENCH_SANDBOX_BUILD_CA_BUNDLE` | runner / local | CA bundle for the preparation stage only |
| `EVALBENCH_DOCKER_BIN` | runner / local | Path of the docker CLI (default `docker`) |
| `DOCKER_HOST`, `DOCKER_CONTEXT`, `DOCKER_CONFIG`, `DOCKER_TLS_VERIFY`, `DOCKER_CERT_PATH` | runner / local | Passed to the docker client to select the daemon |
