"""Isolation properties of the Docker sandbox, verified against a real Docker daemon.

Every test here runs real containers (marker ``sandbox``; skipped automatically without Docker). Probes are
ordinary Python files executed through the allowlisted ``python <file>`` shape, i.e. they stand in for
hostile candidate code and report what they can see and do.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Any

import pytest

from eval_engine.agents.sandbox import ResourceLimits, SandboxCommand, SandboxJob, SandboxResult
from eval_engine.agents.snapshot import files_to_tar
from sandbox_runner import DockerSandbox

pytestmark = pytest.mark.sandbox

HOST_SECRET_NAME = "EVALBENCH_TEST_HOST_API_TOKEN"
HOST_SECRET_VALUE = "host-only-secret-7f3a9c1e5b2d"

PROBE = r'''
import json, os, socket, stat

def attempt(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

def write(path, size=10):
    with open(path, "wb") as fh:
        fh.write(b"x" * size)
    return size

def status_fields():
    out = {}
    for line in open("/proc/self/status"):
        key, _, value = line.partition(":")
        if key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb", "NoNewPrivs", "Seccomp"):
            out[key] = value.strip()
    return out

report = {
    "uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups(),
    "env": dict(os.environ),
    "status": status_fields(),
    "mounts": open("/proc/self/mountinfo").read().splitlines(),
    "interfaces": sorted(os.listdir("/sys/class/net")),
    "connect_ip": attempt(lambda: socket.create_connection(("1.1.1.1", 53), timeout=2).close()),
    "resolve": attempt(lambda: socket.getaddrinfo("example.com", 80)),
    "write_root": attempt(lambda: write("/owned")),
    "write_etc": attempt(lambda: write("/etc/owned")),
    "write_usr": attempt(lambda: write("/usr/local/lib/python3.12/site-packages/owned.py")),
    "write_tmp_small": attempt(lambda: write("/tmp/small", 1024)),
    "write_tmp_huge": attempt(lambda: write("/tmp/huge", 16 * 1024 * 1024)),
    "write_workspace": attempt(lambda: write("/workspace/created.txt")),
    "docker_sock": [p for p in ("/var/run/docker.sock", "/run/docker.sock") if os.path.exists(p)],
    "workspace_owner": os.stat("/workspace/probe.py").st_uid,
    "workspace_listing": sorted(os.listdir("/workspace")),
    "setuid_root": attempt(lambda: os.setuid(0)),
    "mknod": attempt(lambda: os.mknod("/tmp/dev", 0o600 | stat.S_IFCHR, os.makedev(1, 3))),
    "hostname": socket.gethostname(),
    "pid1": open("/proc/1/cmdline").read().replace("\0", " ").strip(),
    "host_marker_visible": os.path.exists("/home") and bool(os.listdir("/home")),
}
print(json.dumps(report))
'''


def run(sandbox: DockerSandbox, files: dict[str, bytes], argv: list[str], **kw: Any) -> SandboxResult:
    return sandbox.run(SandboxJob.from_tar(files_to_tar(files), [SandboxCommand(name="probe", argv=argv)], **kw))


def labelled_containers(job_id: str | None = None) -> list[str]:
    args = ["docker", "ps", "--all", "--quiet", "--filter", "label=evalbench.sandbox=1"]
    if job_id:
        args += ["--filter", f"label=evalbench.job={job_id}"]
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout.split()


@pytest.fixture(scope="module")
def sandbox() -> DockerSandbox:
    box = DockerSandbox()
    box.ensure_base_image()  # preparation stage (may build the image on first use)
    return box


@pytest.fixture(scope="module")
def probe(sandbox: DockerSandbox) -> dict[str, Any]:
    """One run of the hostile probe; the tests below each assert one isolation property on its report."""
    mp = pytest.MonkeyPatch()
    mp.setenv(HOST_SECRET_NAME, HOST_SECRET_VALUE)
    try:
        result = run(sandbox, {"probe.py": PROBE.encode(), "data/input.txt": b"hello"}, ["python", "probe.py"], limits=ResourceLimits(tmp_mb=4, timeout_s=60))
    finally:
        mp.undo()
    command = result.commands[0]
    assert command.exit_code == 0, command.stderr
    report: dict[str, Any] = json.loads(command.stdout)
    report["_result"] = result
    return report


def test_runs_as_non_root_user(probe):
    assert (probe["uid"], probe["gid"]) == (1000, 1000)
    assert 0 not in probe["groups"]
    assert probe["setuid_root"]["ok"] is False
    assert probe["_result"].sandbox.user == "1000:1000"


def test_all_capabilities_dropped_and_no_new_privileges(probe):
    status = probe["status"]
    for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
        assert int(status[name], 16) == 0, f"{name} is not empty"
    assert status["NoNewPrivs"] == "1"
    assert status["Seccomp"] == "2", "the default seccomp filter must be active (a privileged container has none)"
    assert probe["mknod"]["ok"] is False


def test_no_network(probe):
    assert probe["interfaces"] == ["lo"]
    assert probe["connect_ip"]["ok"] is False
    assert probe["resolve"]["ok"] is False
    assert probe["_result"].sandbox.network == "none"


def test_root_filesystem_is_read_only(probe):
    for target in ("write_root", "write_etc", "write_usr"):
        assert probe[target]["ok"] is False, target
        assert "Read-only file system" in probe[target]["error"] or "Permission denied" in probe[target]["error"]
    root_mount = next(line for line in probe["mounts"] if line.split()[4] == "/")
    assert "ro" in root_mount.split()[5].split(",")


def test_tmp_is_a_size_limited_tmpfs(probe):
    assert probe["write_tmp_small"]["ok"] is True
    assert probe["write_tmp_huge"]["ok"] is False and "No space left" in probe["write_tmp_huge"]["error"]
    tmp_mount = next(line for line in probe["mounts"] if line.split()[4] == "/tmp")
    assert " - tmpfs " in tmp_mount and "noexec" in tmp_mount and "nosuid" in tmp_mount


def test_no_host_bind_mounts_and_no_docker_socket(probe):
    assert probe["docker_sock"] == []
    assert probe["host_marker_visible"] is False, "the host's /home must not be visible"
    workspace = next(line for line in probe["mounts"] if line.split()[4] == "/workspace")
    assert " - tmpfs " in workspace, "the workspace must be a private tmpfs, not a host directory"
    # Every mount is either the image's overlay root, a kernel/virtual filesystem or a tmpfs. The only
    # file-level binds Docker itself adds are resolv.conf / hostname / hosts.
    allowed_types = {"overlay", "proc", "tmpfs", "devpts", "sysfs", "cgroup", "cgroup2", "mqueue", "shm", "devtmpfs"}
    docker_files = {"/etc/resolv.conf", "/etc/hostname", "/etc/hosts"}
    for line in probe["mounts"]:
        fields = line.split()
        fstype = fields[fields.index("-") + 1]
        assert fstype in allowed_types or fields[4] in docker_files, f"unexpected mount: {line}"
        assert "docker.sock" not in line


def test_workspace_is_materialized_owned_by_the_sandbox_user(probe):
    assert probe["workspace_owner"] == 1000
    assert probe["workspace_listing"] == ["created.txt", "data", "probe.py"]
    assert probe["write_workspace"]["ok"] is True


def test_host_environment_is_not_passed_in(probe):
    env = probe["env"]
    assert HOST_SECRET_NAME not in env
    assert HOST_SECRET_VALUE not in json.dumps(env)
    host_only = {"HTTPS_PROXY", "https_proxy", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "GH_TOKEN", "USER", "SSH_AUTH_SOCK", "EVALBENCH_DATABASE_URL"}
    assert not host_only & set(env)
    explicit = {"HOME", "PATH", "LANG", "TZ", "NO_COLOR", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "PYTHONHASHSEED"}
    image_defined = {"HOSTNAME", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256", "PIP_DISABLE_PIP_VERSION_CHECK", "PIP_NO_CACHE_DIR", "PIP_ROOT_USER_ACTION", "LC_CTYPE"}
    assert explicit <= set(env)
    assert set(env) <= explicit | image_defined, f"unexpected variables: {set(env) - explicit - image_defined}"
    assert env["HOME"] == "/tmp"


def test_recorded_flags_match_what_ran(probe):
    flags = probe["_result"].sandbox.flags
    for expected in ("--network", "none", "--cap-drop", "ALL", "--read-only", "no-new-privileges", "--pids-limit", "--memory", "--memory-swap"):
        assert expected in flags
    assert "--privileged" not in flags and not any(f in ("-v", "--volume", "--mount") for f in flags)
    assert probe["pid1"].startswith("sleep ")
    assert probe["_result"].sandbox.container_removed is True


def test_live_container_configuration_as_seen_by_the_daemon(sandbox):
    """Ask Docker itself how the container is configured while a job is running."""
    job = SandboxJob.from_tar(
        files_to_tar({"wait.py": b"import time\ntime.sleep(1.5)\nprint('done')\n"}),
        [SandboxCommand(name="wait", argv=["python", "wait.py"])],
        limits=ResourceLimits(memory_mb=128, cpus=0.5, pids=32, timeout_s=30),
    )
    outcome: dict[str, SandboxResult] = {}
    worker = threading.Thread(target=lambda: outcome.update(result=sandbox.run(job)))
    worker.start()
    try:
        deadline = time.monotonic() + 20
        ids: list[str] = []
        while not ids and time.monotonic() < deadline:
            ids = labelled_containers(job.job_id)
            time.sleep(0.1)
        assert len(ids) == 1, "exactly one container per job"
        inspected = json.loads(subprocess.run(["docker", "inspect", ids[0]], capture_output=True, text=True, check=True).stdout)[0]
    finally:
        worker.join(60)
    host, config = inspected["HostConfig"], inspected["Config"]
    assert host["Privileged"] is False
    assert not host["Binds"] and inspected["Mounts"] == [] and not host.get("VolumesFrom") and not host.get("Devices")
    assert set(host["Tmpfs"]) == {"/tmp", "/workspace"}
    assert host["NetworkMode"] == "none"
    assert host["ReadonlyRootfs"] is True
    assert host["CapDrop"] == ["ALL"] and not host["CapAdd"]
    assert "no-new-privileges" in host["SecurityOpt"]
    assert host["Memory"] == 128 * 1024 * 1024 and host["MemorySwap"] == host["Memory"]
    assert host["NanoCpus"] == 500_000_000
    assert host["PidsLimit"] == 32
    assert host["PidMode"] == "" and host["UTSMode"] == "" and host["UsernsMode"] == ""
    assert host["IpcMode"] == "private"
    assert config["User"] == "1000:1000"
    assert not any("docker.sock" in json.dumps(m) for m in (host.get("Mounts") or []))
    assert outcome["result"].commands[0].stdout.strip() == "done"
    assert labelled_containers(job.job_id) == []


def test_every_job_gets_a_fresh_container(sandbox):
    leave = b"import socket\nopen('/workspace/left-behind.txt', 'w').write('x')\nopen('/tmp/left-behind.txt', 'w').write('x')\nprint(socket.gethostname())\n"
    look = b"import os\nprint(os.path.exists('/workspace/left-behind.txt'), os.path.exists('/tmp/left-behind.txt'), sorted(os.listdir('/tmp')))\n"
    first = run(sandbox, {"a.py": leave}, ["python", "a.py"])
    second = run(sandbox, {"b.py": look}, ["python", "b.py"])
    assert first.commands[0].exit_code == 0
    assert second.commands[0].stdout.strip() == "False False []"
    names = [flags[flags.index("--name") + 1] for flags in (first.sandbox.flags, second.sandbox.flags)]
    assert names[0] != names[1]


def test_wall_clock_timeout_kills_and_cleans_up(sandbox):
    job_files = {"loop.py": b"import os\nprint('started', flush=True)\nif os.fork() == 0:\n    while True: pass\nwhile True: pass\n", "after.py": b"print('must not run')\n"}
    job = SandboxJob.from_tar(
        files_to_tar(job_files),
        [SandboxCommand(name="loop", argv=["python", "loop.py"]), SandboxCommand(name="after", argv=["python", "after.py"])],
        output_files=["/tmp/never.txt"],
        limits=ResourceLimits(timeout_s=2),
    )
    started = time.monotonic()
    result = sandbox.run(job)
    elapsed = time.monotonic() - started
    assert result.status == "timeout"
    loop, after = result.commands
    assert loop.timed_out and loop.exit_code is None and "started" in loop.stdout
    assert after.exit_code is None and "killed" in (after.skipped_reason or "")
    assert result.output_files == {"/tmp/never.txt": None}
    assert elapsed < 20, f"timeout enforcement took {elapsed:.1f}s"
    assert result.usage.peak_memory_bytes is None and any("killed" in note for note in result.usage.notes)
    assert result.sandbox.container_removed is True
    assert labelled_containers(job.job_id) == []


def test_per_command_timeout(sandbox):
    job = SandboxJob.from_tar(
        files_to_tar({"loop.py": b"while True: pass\n"}),
        [SandboxCommand(name="loop", argv=["python", "loop.py"], timeout_s=1)],
        limits=ResourceLimits(timeout_s=120),
    )
    started = time.monotonic()
    result = sandbox.run(job)
    assert result.commands[0].timed_out and time.monotonic() - started < 20
    assert labelled_containers(job.job_id) == []


def test_memory_limit_is_enforced(sandbox):
    hog = b"chunks = []\nfor _ in range(64):\n    chunks.append(bytearray(16 * 1024 * 1024))\nprint('survived', len(chunks))\n"
    result = run(sandbox, {"hog.py": hog}, ["python", "hog.py"], limits=ResourceLimits(memory_mb=64, timeout_s=60))
    command = result.commands[0]
    assert "survived" not in command.stdout
    assert command.exit_code not in (0, None)
    assert command.exit_code == 137 or "MemoryError" in command.stderr
    assert result.usage.oom_killed is True or "MemoryError" in command.stderr
    assert result.usage.memory_limit_bytes == 64 * 1024 * 1024


def test_pid_limit_stops_fork_bombs(sandbox):
    bomb = b"import os, time\nn = 0\ntry:\n    while n < 500:\n        if os.fork() == 0:\n            time.sleep(1.5)\n            os._exit(0)\n        n += 1\nexcept OSError as exc:\n    print('blocked after', n, type(exc).__name__)\nelse:\n    print('unlimited', n)\n"
    result = run(sandbox, {"bomb.py": bomb}, ["python", "bomb.py"], limits=ResourceLimits(pids=16, timeout_s=60))
    out = result.commands[0].stdout
    assert out.startswith("blocked after"), out
    assert int(out.split()[2]) < 16


def test_output_is_bounded_and_redacted(sandbox):
    noisy = b"import sys\nprint('api_key=sk-abcdefghijklmnopqrstuvwxyz0123456789')\nsys.stdout.write('A' * 3_000_000)\nsys.stderr.write('E' * 500_000)\nprint('\\nTHE-END')\n"
    result = run(sandbox, {"noisy.py": noisy}, ["python", "noisy.py"], limits=ResourceLimits(max_output_bytes=10_000, timeout_s=60))
    command = result.commands[0]
    assert command.exit_code == 0
    assert command.stdout_truncated and command.stderr_truncated
    assert len(command.stdout) < 11_000 and len(command.stderr) < 11_000
    assert "bytes truncated" in command.stdout and command.stdout.rstrip().endswith("THE-END")
    assert "sk-abcdefghijklmnop" not in command.stdout and "[REDACTED]" in command.stdout


def test_output_files_are_bounded(sandbox):
    writer = b"open('/tmp/big.bin', 'wb').write(b'x' * 3_000_000)\nopen('/tmp/ok.txt', 'w').write('fine')\n"
    result = sandbox.run(
        SandboxJob.from_tar(files_to_tar({"w.py": writer}), [SandboxCommand(name="w", argv=["python", "w.py"])], output_files=["/tmp/big.bin", "/tmp/ok.txt", "/tmp/missing.txt", "w.py"], limits=ResourceLimits(tmp_mb=8))
    )
    assert result.output_files["/tmp/big.bin"] is None  # over the 2 MB cap: dropped, not truncated into garbage
    assert result.output_files["/tmp/ok.txt"] == "fine"
    assert result.output_files["/tmp/missing.txt"] is None
    assert result.output_files["w.py"] == writer.decode()


def test_cleanup_after_success_error_and_command_failure(sandbox):
    before = set(labelled_containers())
    volumes_before = set(subprocess.run(["docker", "volume", "ls", "--quiet"], capture_output=True, text=True, check=True).stdout.split())
    ok = run(sandbox, {"ok.py": b"print('ok')\n"}, ["python", "ok.py"])
    crash = run(sandbox, {"crash.py": b"raise SystemExit(3)\n"}, ["python", "crash.py"])
    missing = run(sandbox, {"x.py": b""}, ["python", "does_not_exist.py"])
    assert (ok.commands[0].exit_code, crash.commands[0].exit_code) == (0, 3)
    assert missing.commands[0].exit_code == 2
    assert all(r.sandbox.container_removed for r in (ok, crash, missing))
    assert set(labelled_containers()) == before
    volumes_after = set(subprocess.run(["docker", "volume", "ls", "--quiet"], capture_output=True, text=True, check=True).stdout.split())
    assert volumes_after == volumes_before, "sandbox runs must not leave volumes behind"


def test_stale_containers_from_a_crashed_runner_are_swept(sandbox):
    name = f"evalbench-sbx-stale-test-{int(time.time())}"
    created = subprocess.run(
        ["docker", "run", "--detach", "--name", name, "--network", "none", "--label", "evalbench.sandbox=1", "--label", "evalbench.created=1000", "--entrypoint", "sleep", sandbox.base_image(), "60"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert created.returncode == 0, created.stderr
    try:
        assert sandbox.cleanup_stale(max_age_s=3600) >= 1
        assert subprocess.run(["docker", "ps", "--all", "--quiet", "--filter", f"name={name}"], capture_output=True, text=True).stdout.strip() == ""
    finally:
        subprocess.run(["docker", "rm", "--force", name], capture_output=True)


def test_candidate_cannot_install_packages_at_run_time(sandbox):
    """Dependencies come from the preparation stage only: pip is not an allowed command and, even when
    invoked from Python, has no network and no writable site-packages."""
    sneaky = b"import subprocess, sys\nproc = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-input', '--retries', '0', '--timeout', '2', 'six'], capture_output=True, text=True)\nprint('rc', proc.returncode)\n"
    result = run(sandbox, {"sneaky.py": sneaky}, ["python", "sneaky.py"], limits=ResourceLimits(timeout_s=60))
    assert result.commands[0].stdout.strip().startswith("rc ") and result.commands[0].stdout.strip() != "rc 0"
    after = run(sandbox, {"check.py": b"import importlib.util\nprint(importlib.util.find_spec('six'))\n"}, ["python", "check.py"])
    assert after.commands[0].stdout.strip() == "None"


@pytest.mark.slow
def test_dependency_preparation_stage_builds_a_cached_derived_image(sandbox):
    """Needs network access to a package index (and, behind a TLS-inspecting proxy, a CA bundle)."""
    packages = ["six==1.16.0"]
    image = sandbox.prepare_image(packages)
    assert image.startswith("evalbench-sandbox-deps:") and image != sandbox.base_image()
    assert sandbox.prepare_image(list(reversed(packages))) == image  # keyed by content: cached
    assert DockerSandbox().prepare_image(["six==1.16.0", "six==1.16.0"]) == image
    result = run(sandbox, {"use.py": b"import six, os\nprint(six.__version__, os.getuid())\n"}, ["python", "use.py"], packages=packages)
    assert result.commands[0].stdout.strip() == "1.16.0 1000"
    assert result.sandbox.image == image and result.sandbox.base_image == sandbox.base_image()
    base_only = run(sandbox, {"use.py": b"import importlib.util\nprint(importlib.util.find_spec('six'))\n"}, ["python", "use.py"])
    assert base_only.commands[0].stdout.strip() == "None"
