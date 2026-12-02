"""Docker-backed sandbox: the only code in the platform that executes untrusted programs.

Design rules (each has a test in ``tests/security``):

* The ``docker`` CLI is driven through :mod:`subprocess` with argv lists — never a shell, never docker-py.
* One fresh container per job. It is created locked down (see :func:`container_flags`), receives the
  workspace as a tar stream over stdin into a size-limited tmpfs, runs the allowlisted commands via
  ``docker exec`` and is force-removed in a ``finally`` block, also after timeouts and errors.
* There are no host bind mounts and no volumes at all, so nothing of the host filesystem (in particular
  not the Docker socket) is reachable and candidate code cannot fill the host disk.
* The container environment is an explicit, minimal list. Host environment variables are never forwarded.
* If Docker cannot be used for any reason, :class:`SandboxUnavailable` is raised. There is no fallback
  that would run a job's commands on the host — this module contains no such code path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path

from eval_engine.agents.patching import (
    PatchError,
    UnsafePathError,
    apply_patch,
    normalize_relpath,
    parse_patch,
    validate_patch,
)
from eval_engine.agents.policy import validate_command, validate_prefix
from eval_engine.agents.sandbox import (
    SCRATCH_DIR,
    WORKSPACE_DIR,
    CommandResult,
    ResourceLimits,
    ResourceUsage,
    SandboxCommand,
    SandboxError,
    SandboxInfo,
    SandboxJob,
    SandboxResult,
    SandboxStatus,
    SandboxUnavailable,
)
from eval_engine.agents.snapshot import SnapshotError, files_to_tar, tar_to_files
from eval_engine.providers.redaction import bounded, redact

log = logging.getLogger("evalbench.sandbox")

RUNNER_VERSION = "1"
SANDBOX_UID = 1000
SANDBOX_GID = 1000
LABEL = "evalbench.sandbox=1"
IMAGE_REPOSITORY = "evalbench-sandbox"
DEPS_REPOSITORY = "evalbench-sandbox-deps"
DEFAULT_DOCKERFILE = Path(__file__).resolve().parents[1] / "infrastructure" / "sandbox" / "Dockerfile"
MAX_OUTPUT_FILE_BYTES = 2_000_000
KEEPALIVE_GRACE_S = 20
# Everything a container may see of "the environment". Deliberately tiny and constant.
BASE_ENV = {
    "HOME": SCRATCH_DIR,
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "TZ": "UTC",
    "NO_COLOR": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONHASHSEED": "0",
}
RESERVED_ENV = frozenset({"HOME", "PATH"})
# What the docker *client* process may inherit from the host: how to reach the daemon, nothing else.
_CLIENT_ENV_KEYS = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH")
_PACKAGE_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(\[[A-Za-z0-9,._-]{1,64}\])?"
    r"((==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!_-]{1,32}(,(==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!_-]{1,32}){0,4})?$"
)
_USAGE_PROBE = """
import json
def read(*paths):
    for p in paths:
        try:
            with open(p) as fh:
                return fh.read()
        except OSError:
            pass
    return None
out = {}
peak = read("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
if peak and peak.strip().isdigit():
    out["peak_memory_bytes"] = int(peak)
v2 = read("/sys/fs/cgroup/cpu.stat")
v1 = read("/sys/fs/cgroup/cpuacct/cpuacct.usage", "/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage")
if v2 and "usage_usec" in v2:
    out["cpu_time_s"] = int(v2.split("usage_usec", 1)[1].split()[0]) / 1e6
elif v1 and v1.strip().isdigit():
    out["cpu_time_s"] = int(v1) / 1e9
print(json.dumps(out))
"""
_BUILD_LOCK = threading.Lock()


def validate_packages(packages: list[str]) -> list[str]:
    """Normalize a task's package list. Only plain ``name[extras]<specifier>`` requirements are accepted:
    no URLs, paths, options or shell metacharacters — the list ends up in a Dockerfile ``RUN`` line."""
    cleaned = []
    for raw in packages:
        spec = raw.strip().replace(" ", "")
        if not _PACKAGE_RE.match(spec):
            raise SandboxError(f"unsupported package requirement {raw!r} (only name[extras] with version specifiers)")
        cleaned.append(spec)
    return sorted(set(cleaned), key=str.lower)


def container_flags(limits: ResourceLimits, env: dict[str, str], *, name: str, job_id: str, runtime: str | None = None) -> list[str]:
    """The complete ``docker run`` flag list for an evaluation container.

    Kept as a pure function so the exact isolation settings can be asserted in tests and are recorded
    verbatim with every result. Note what is *absent*: ``--privileged``, ``-v``/``--mount``, ``--device``,
    ``--cap-add``, ``--pid=host``/``--network=host`` and bare ``--env NAME`` (which would inherit a host
    value) never appear.
    """
    owner = f"uid={SANDBOX_UID},gid={SANDBOX_GID}"
    memory = f"{limits.memory_mb}m"
    flags = [
        "--name", name,
        "--label", LABEL,
        "--label", f"evalbench.job={job_id}",
        "--label", f"evalbench.created={int(time.time())}",
        "--pull", "never",
        "--network", "none",
        "--user", f"{SANDBOX_UID}:{SANDBOX_GID}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", f"{SCRATCH_DIR}:rw,noexec,nosuid,nodev,size={limits.tmp_mb}m,{owner},mode=1777",
        "--tmpfs", f"{WORKSPACE_DIR}:rw,noexec,nosuid,nodev,size={limits.workspace_mb}m,{owner},mode=0755",
        "--memory", memory,
        "--memory-swap", memory,
        "--cpus", str(limits.cpus),
        "--pids-limit", str(limits.pids),
        "--ulimit", "core=0",
        "--ulimit", "nofile=1024:1024",
        "--ipc", "private",
        "--shm-size", "16m",
        "--log-driver", "none",
        "--hostname", "sandbox",
        "--workdir", WORKSPACE_DIR,
        "--stop-signal", "KILL",
        "--entrypoint", "sleep",
    ]  # fmt: skip
    if runtime:
        flags += ["--runtime", runtime]
    for key in sorted(env):
        flags += ["--env", f"{key}={env[key]}"]
    return flags


class _Capture(threading.Thread):
    """Drains a pipe keeping only the first and last ``limit/2`` bytes, so output size is bounded in
    memory no matter how much a command prints."""

    def __init__(self, stream: object, limit: int) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._half = max(1, limit // 2)
        self._head = bytearray()
        self._tail = bytearray()
        self.total = 0

    def run(self) -> None:
        while True:
            try:
                chunk = self._stream.read(65536)  # type: ignore[attr-defined]
            except (OSError, ValueError):
                break
            if not chunk:
                break
            self.total += len(chunk)
            room = self._half - len(self._head)
            if room > 0:
                self._head += chunk[:room]
                chunk = chunk[room:]
            if chunk:
                self._tail += chunk
                if len(self._tail) > self._half:
                    del self._tail[: len(self._tail) - self._half]

    def text(self, limit: int) -> tuple[str, bool]:
        kept = len(self._head) + len(self._tail)
        truncated = self.total > kept
        raw = bytes(self._head)
        if truncated:
            raw += f"\n... [{self.total - kept} bytes truncated] ...\n".encode()
        raw += bytes(self._tail)
        return bounded(redact(raw.decode("utf-8", errors="replace")), limit), truncated


class DockerSandbox:
    """Runs :class:`SandboxJob` objects in locked-down Docker containers."""

    def __init__(
        self,
        *,
        docker_bin: str | None = None,
        image: str | None = None,
        dockerfile: str | Path | None = None,
        runtime: str | None = None,
        build_ca_bundle: str | Path | None = None,
        build_timeout_s: float = 900.0,
    ) -> None:
        env = os.environ
        self.docker_bin = docker_bin or env.get("EVALBENCH_DOCKER_BIN") or "docker"
        self._image_override = image or env.get("EVALBENCH_SANDBOX_IMAGE") or None
        self._dockerfile = Path(dockerfile or env.get("EVALBENCH_SANDBOX_DOCKERFILE") or DEFAULT_DOCKERFILE)
        self.runtime = runtime or env.get("EVALBENCH_SANDBOX_RUNTIME") or None
        # CA bundle for the *preparation* stage only (pip behind a TLS-inspecting proxy). Public
        # certificates, not a secret; passed as a BuildKit secret mount so it never lands in a layer.
        bundle = build_ca_bundle or env.get("EVALBENCH_SANDBOX_BUILD_CA_BUNDLE") or env.get("PIP_CERT") or env.get("REQUESTS_CA_BUNDLE")
        self._build_ca = Path(bundle) if bundle and Path(bundle).is_file() else None
        self.build_timeout_s = build_timeout_s
        self._known_images: set[str] = set()  # positive cache; a vanished image fails `run --pull never`
        self._version: tuple[float, str] | None = None

    # ------------------------------------------------------------------ docker CLI plumbing
    def _client_env(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in _CLIENT_ENV_KEYS if k in os.environ}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["DOCKER_BUILDKIT"] = "1"
        return env

    def _docker(self, args: list[str], *, input: bytes | None = None, timeout: float = 60.0) -> subprocess.CompletedProcess[bytes]:
        """Run the docker CLI. Any inability to do so is :class:`SandboxUnavailable` (fail closed)."""
        try:
            return subprocess.run(
                [self.docker_bin, *args], input=input, capture_output=True, timeout=timeout, env=self._client_env(), check=False
            )
        except FileNotFoundError as exc:
            raise SandboxUnavailable(f"docker executable not found ({self.docker_bin}); the sandbox cannot run anything") from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxUnavailable(f"docker did not respond within {timeout:.0f}s ({' '.join(args[:2])})") from exc
        except OSError as exc:
            raise SandboxUnavailable(f"docker cannot be executed: {exc}") from exc

    @staticmethod
    def _err(done: subprocess.CompletedProcess[bytes]) -> str:
        return redact((done.stderr or done.stdout or b"").decode("utf-8", errors="replace").strip())[-600:]

    def docker_version(self) -> str:
        if self._version is not None and time.monotonic() - self._version[0] < 30:
            return self._version[1]
        done = self._docker(["version", "--format", "{{.Server.Version}}"], timeout=20)
        if done.returncode != 0 or not done.stdout.strip():
            raise SandboxUnavailable(f"Docker daemon is not reachable: {self._err(done) or 'no server version reported'}")
        self._version = (time.monotonic(), done.stdout.decode().strip())
        return self._version[1]

    # ------------------------------------------------------------------ images (preparation stage)
    def base_image(self) -> str:
        if self._image_override:
            return self._image_override
        try:
            digest = hashlib.sha256(self._dockerfile.read_bytes()).hexdigest()[:12]
        except OSError as exc:
            raise SandboxUnavailable(
                f"sandbox Dockerfile not found at {self._dockerfile}; set EVALBENCH_SANDBOX_DOCKERFILE or EVALBENCH_SANDBOX_IMAGE"
            ) from exc
        return f"{IMAGE_REPOSITORY}:py312-{digest}"

    def image_exists(self, tag: str) -> bool:
        if tag in self._known_images:
            return True
        if self._docker(["image", "inspect", "--format", "{{.Id}}", tag], timeout=30).returncode != 0:
            return False
        self._known_images.add(tag)
        return True

    def _build(self, tag: str, dockerfile: bytes) -> None:
        args = ["build", "--quiet", "--tag", tag, "--label", "evalbench.sandbox.image=1"]
        if self._build_ca is not None:
            args += ["--secret", f"id=pip_ca,src={self._build_ca}"]
        done = self._docker([*args, "-"], input=dockerfile, timeout=self.build_timeout_s)
        if done.returncode != 0:
            raise SandboxUnavailable(f"could not build sandbox image {tag}: {self._err(done)}")

    def ensure_base_image(self) -> str:
        """Return the base image tag, building it from ``infrastructure/sandbox/Dockerfile`` on first use."""
        tag = self.base_image()
        if self.image_exists(tag):
            return tag
        if self._image_override:
            raise SandboxUnavailable(f"configured sandbox image '{tag}' is not present locally (images are never pulled implicitly)")
        with _BUILD_LOCK:
            if not self.image_exists(tag):
                log.info("building sandbox base image %s", tag)
                self._build(tag, self._dockerfile.read_bytes())
        return tag

    def prepare_image(self, packages: list[str]) -> str:
        """The dependency *preparation stage*: the only place where network access is used.

        Returns the image to run a job in. Without packages that is the base image. With packages a
        derived image is built once and cached under a tag keyed by ``sha256(base image + packages)``.
        Only the task's declared package list runs here — never candidate code — and pip is restricted
        to wheels (``--only-binary :all:``) so no package build script executes either.
        """
        wanted = validate_packages(packages)
        base = self.ensure_base_image()
        if not wanted:
            return base
        key = hashlib.sha256((base + "\n" + "\n".join(wanted)).encode()).hexdigest()[:16]
        tag = f"{DEPS_REPOSITORY}:{key}"
        if self.image_exists(tag):
            return tag
        quoted = " ".join(f"'{p}'" for p in wanted)  # validate_packages guarantees no quote characters
        dockerfile = (
            f"FROM {base}\n"
            "USER root\n"
            "RUN --mount=type=secret,id=pip_ca,required=false "
            "if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; "
            f"pip install --only-binary :all: {quoted}\n"
            f"USER {SANDBOX_UID}:{SANDBOX_GID}\n"
        )
        with _BUILD_LOCK:
            if not self.image_exists(tag):
                log.info("preparing dependency image %s for %s", tag, wanted)
                self._build(tag, dockerfile.encode())
        return tag

    # ------------------------------------------------------------------ status
    def status(self) -> SandboxStatus:
        isolation = [
            "fresh container per job", "non-root uid 1000", "network none", "cap-drop ALL", "no-new-privileges",
            "read-only rootfs", "tmpfs /tmp and /workspace (size-limited)", "memory/cpu/pids limits", "no bind mounts",
        ]  # fmt: skip
        try:
            version = self.docker_version()
            tag = self.base_image()
            present = self.image_exists(tag)
        except SandboxUnavailable as exc:
            return SandboxStatus(available=False, reason=str(exc), mode="local", runtime=self.runtime)
        if not present and self._image_override:
            return SandboxStatus(
                available=False, reason=f"configured sandbox image '{tag}' is not present locally", mode="local",
                docker_version=version, base_image=tag, base_image_present=False, runtime=self.runtime,
            )  # fmt: skip
        return SandboxStatus(
            available=True,
            reason=None if present else "base image will be built on first use",
            mode="local", docker_version=version, base_image=tag, base_image_present=present, runtime=self.runtime, isolation=isolation,
        )  # fmt: skip

    # ------------------------------------------------------------------ job execution
    @staticmethod
    def _materialize(job: SandboxJob) -> bytes:
        """Build the sanitized workspace archive in memory (parse → patch → overlay → re-pack).

        The archive handed to the container is always one *we* generated: regular files and directories
        only, owned by the sandbox uid. The patch is applied in pure Python; nothing is executed.
        """
        try:
            files = tar_to_files(job.workspace_bytes(), max_bytes=job.limits.workspace_mb * 1024 * 1024)
            if job.patch:
                parsed = parse_patch(job.patch)
                violations = validate_patch(parsed)
                if violations:
                    raise SandboxError("unsafe patch: " + "; ".join(f"{v.path}: {v.message}" for v in violations))
                files = apply_patch(files, parsed)
            for path, content in job.overlay_files.items():
                files[normalize_relpath(path)] = content.encode("utf-8")
        except (SnapshotError, PatchError, UnsafePathError) as exc:
            raise SandboxError(str(exc)) from exc
        if sum(len(v) for v in files.values()) > job.limits.workspace_mb * 1024 * 1024:
            raise SandboxError(f"workspace exceeds the {job.limits.workspace_mb} MiB limit")
        return files_to_tar(files, uid=SANDBOX_UID, gid=SANDBOX_GID)

    @staticmethod
    def _output_path(path: str) -> str:
        if path.startswith("/"):
            parts = path.split("/")
            if ".." in parts or not (path.startswith(SCRATCH_DIR + "/") or path.startswith(WORKSPACE_DIR + "/")):
                raise SandboxError(f"output file {path!r} must be inside {SCRATCH_DIR} or {WORKSPACE_DIR}")
            return path
        try:
            return f"{WORKSPACE_DIR}/{normalize_relpath(path)}"
        except UnsafePathError as exc:
            raise SandboxError(f"unsafe output file path: {exc}") from exc

    def _exec(self, name: str, command: SandboxCommand, timeout: float, limits: ResourceLimits) -> CommandResult:
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                [self.docker_bin, "exec", "--workdir", WORKSPACE_DIR, name, *command.argv],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self._client_env(),
            )  # fmt: skip
        except OSError as exc:
            raise SandboxUnavailable(f"docker cannot be executed: {exc}") from exc
        out, err = _Capture(proc.stdout, limits.max_output_bytes), _Capture(proc.stderr, limits.max_output_bytes)
        out.start()
        err.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            # Killing the client would leave the process running inside; kill the whole container.
            self._docker(["kill", name], timeout=30)
            proc.kill()
            proc.wait()
        out.join(timeout=10)
        err.join(timeout=10)
        stdout, out_truncated = out.text(limits.max_output_bytes)
        stderr, err_truncated = err.text(limits.max_output_bytes)
        return CommandResult(
            name=command.name,
            argv=command.argv,
            exit_code=None if timed_out else proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=out_truncated,
            stderr_truncated=err_truncated,
            duration_s=time.monotonic() - started,
            timed_out=timed_out,
        )

    def _read_file(self, name: str, path: str) -> str | None:
        done = self._docker(["exec", "--workdir", "/", name, "head", "-c", str(MAX_OUTPUT_FILE_BYTES + 1), path], timeout=30)
        if done.returncode != 0 or len(done.stdout) > MAX_OUTPUT_FILE_BYTES:
            return None
        return done.stdout.decode("utf-8", errors="replace")

    def _usage(self, name: str, alive: bool, limits: ResourceLimits) -> ResourceUsage:
        usage = ResourceUsage(memory_limit_bytes=limits.memory_mb * 1024 * 1024)
        inspected = self._docker(["inspect", "--format", "{{.State.OOMKilled}}", name], timeout=30)
        if inspected.returncode == 0:
            usage.oom_killed = inspected.stdout.decode().strip() == "true"
        else:
            usage.notes.append("OOM state unavailable: container could not be inspected")
        if not alive:
            usage.notes.append("cpu time and peak memory not measured: the container was killed before it could be probed")
            return usage
        # -I: isolated mode, so nothing in the candidate's workspace or environment can be imported.
        probe = self._docker(["exec", "--workdir", "/", name, "python", "-I", "-c", _USAGE_PROBE], timeout=30)
        try:
            data = json.loads(probe.stdout.decode()) if probe.returncode == 0 else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            usage.notes.append("cpu time and peak memory not measured: the cgroup probe failed")
            return usage
        if isinstance(data.get("peak_memory_bytes"), int):
            usage.peak_memory_bytes = data["peak_memory_bytes"]
        else:
            usage.notes.append("peak memory not measured: no cgroup memory peak file")
        if isinstance(data.get("cpu_time_s"), int | float):
            usage.cpu_time_s = float(data["cpu_time_s"])
        else:
            usage.notes.append("cpu time not measured: no cgroup cpu accounting file")
        return usage

    def _remove(self, name: str) -> bool:
        for _ in range(2):
            try:
                done = self._docker(["rm", "--force", "--volumes", name], timeout=60)
            except SandboxUnavailable:
                continue
            if done.returncode == 0 or b"No such container" in done.stderr:
                return True
        log.error("could not remove sandbox container %s", name)
        return False

    def run(self, job: SandboxJob) -> SandboxResult:
        """Execute ``job`` in a fresh container and always remove the container afterwards."""
        limits = job.limits
        # 1. Everything that can be rejected without Docker is rejected first.
        for prefix in job.allowed_commands:
            validate_prefix(prefix)
        for command in job.commands:
            validate_command(command.argv, job.allowed_commands)
        outputs = {path: self._output_path(path) for path in job.output_files}
        reserved = RESERVED_ENV & set(job.env)
        if reserved:
            raise SandboxError(f"environment variables {sorted(reserved)} cannot be overridden")
        validate_packages(job.packages)
        archive = self._materialize(job)

        # 2. Preparation stage (network allowed, trusted inputs only): make sure the image exists.
        version = self.docker_version()
        prepare_started = time.monotonic()
        image = self.prepare_image(job.packages)
        prepare_time = time.monotonic() - prepare_started

        # 3. Untrusted execution stage.
        name = f"evalbench-sbx-{job.job_id[:24]}-{secrets.token_hex(4)}"
        env = {**BASE_ENV, **job.env}
        flags = container_flags(limits, env, name=name, job_id=job.job_id, runtime=self.runtime)
        info = SandboxInfo(
            runner_version=RUNNER_VERSION, docker_version=version, image=image, base_image=self.base_image(), runtime=self.runtime,
            user=f"{SANDBOX_UID}:{SANDBOX_GID}", flags=_public_flags(flags),
        )  # fmt: skip
        result = SandboxResult(job_id=job.job_id, status="completed", sandbox=info, prepare_time_s=prepare_time)
        started = time.monotonic()
        try:
            keepalive = str(int(limits.timeout_s) + KEEPALIVE_GRACE_S)  # the container dies by itself even if we crash
            created = self._docker(["run", "--detach", *flags, image, keepalive], timeout=120)
            if created.returncode != 0:
                raise SandboxUnavailable(f"could not start a sandbox container: {self._err(created)}")
            copied = self._docker(["exec", "--interactive", name, "tar", "-x", "-f", "-", "-C", WORKSPACE_DIR], input=archive, timeout=120)
            if copied.returncode != 0:
                raise SandboxError(f"could not materialize the workspace in the sandbox: {self._err(copied)}")
            deadline = time.monotonic() + limits.timeout_s
            alive = True
            for command in job.commands:
                remaining = deadline - time.monotonic()
                if not alive or remaining <= 0:
                    reason = "the sandbox was killed after an earlier command timed out" if not alive else "the job time limit was reached"
                    result.commands.append(CommandResult(name=command.name, argv=command.argv, skipped_reason=reason))
                    result.status = "timeout"
                    continue
                budget = min(command.timeout_s or limits.command_timeout_s or limits.timeout_s, remaining)
                done = self._exec(name, command, budget, limits)
                result.commands.append(done)
                if done.timed_out:
                    alive = False
                    result.status = "timeout"
            for original, resolved in outputs.items():
                result.output_files[original] = self._read_file(name, resolved) if alive else None
            result.usage = self._usage(name, alive, limits)
            result.usage.wall_time_s = time.monotonic() - started
        finally:
            info.container_removed = self._remove(name)
        return result

    # ------------------------------------------------------------------ housekeeping
    def list_containers(self, job_id: str | None = None) -> list[str]:
        args = ["ps", "--all", "--quiet", "--filter", f"label={LABEL}"]
        if job_id:
            args += ["--filter", f"label=evalbench.job={job_id}"]
        done = self._docker(args, timeout=30)
        if done.returncode != 0:
            raise SandboxUnavailable(f"cannot list containers: {self._err(done)}")
        return done.stdout.decode().split()

    def cleanup_stale(self, max_age_s: float = 7200.0) -> int:
        """Remove sandbox containers left behind by a crashed runner. Returns how many were removed."""
        done = self._docker(["ps", "--all", "--filter", f"label={LABEL}", "--format", '{{.Names}}\t{{.Label "evalbench.created"}}'], timeout=30)
        if done.returncode != 0:
            raise SandboxUnavailable(f"cannot list containers: {self._err(done)}")
        removed = 0
        now = time.time()
        for line in done.stdout.decode().splitlines():
            name, _, created = line.partition("\t")
            if name and created.isdigit() and now - int(created) > max_age_s and self._remove(name):
                removed += 1
        return removed


def _public_flags(flags: list[str]) -> list[str]:
    """Flags as recorded in results: values of ``--env`` are hidden (names stay visible)."""
    out: list[str] = []
    hide = False
    for flag in flags:
        key = flag.split("=", 1)[0]
        out.append(f"{key}=<set>" if hide and key not in BASE_ENV else flag)
        hide = flag == "--env"
    return out
