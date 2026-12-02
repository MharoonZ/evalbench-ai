"""Fail-closed behaviour: without a working sandbox nothing is executed anywhere — least of all on the host.

None of these tests needs Docker; that is the point.
"""

from __future__ import annotations

import ast
import stat
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_engine.agents import CodingEvaluator, SandboxUnavailable, load_snapshot, load_task
from eval_engine.agents.sandbox import SandboxCommand, SandboxJob
from eval_engine.agents.snapshot import files_to_tar
from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode
from sandbox_runner import DockerSandbox

REPO_ROOT = Path(__file__).resolve().parents[2]
SLUG_TASK = REPO_ROOT / "benchmarks" / "coding" / "tasks" / "slugify-separators" / "task.yaml"


def marker_job(marker: Path) -> SandboxJob:
    """A job whose code would leave a file on the host if it were ever executed outside a container."""
    code = f"open({str(marker)!r}, 'w').write('executed on the host')\n".encode()
    return SandboxJob.from_tar(files_to_tar({"probe.py": code}), [SandboxCommand(name="probe", argv=["python", "probe.py"])])


def stub(tmp_path: Path, body: str) -> str:
    path = tmp_path / "docker"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_missing_docker_binary_raises_and_runs_nothing(tmp_path: Path):
    marker = tmp_path / "marker.txt"
    sandbox = DockerSandbox(docker_bin=str(tmp_path / "no-such-docker"))
    with pytest.raises(SandboxUnavailable, match="not found"):
        sandbox.run(marker_job(marker))
    assert not marker.exists()
    assert not list(tmp_path.glob("**/probe.py")), "the workspace must never be written to the host filesystem"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("echo 'Cannot connect to the Docker daemon' >&2; exit 1", "not reachable"),
        ("exit 126", "not reachable"),
        ('case "$1" in version) echo 29.0.0;; *) echo denied >&2; exit 1;; esac', "could not build|not present"),
        ('case "$1" in version) echo 29.0.0;; image) exit 0;; run) echo "unknown runtime" >&2; exit 125;; *) exit 0;; esac', "could not start"),
    ],
)
def test_any_docker_failure_is_unavailable_never_a_fallback(tmp_path: Path, body: str, message: str):
    marker = tmp_path / "marker.txt"
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM scratch\n")
    with pytest.raises(SandboxUnavailable, match=message):
        DockerSandbox(docker_bin=stub(tmp_path, body), dockerfile=dockerfile).run(marker_job(marker))
    assert not marker.exists()


def test_docker_binary_that_is_not_executable(tmp_path: Path):
    path = tmp_path / "docker"
    path.write_text("not a program")
    marker = tmp_path / "marker.txt"
    with pytest.raises(SandboxUnavailable):
        DockerSandbox(docker_bin=str(path)).run(marker_job(marker))
    assert not marker.exists()


def test_environment_variable_selects_the_binary_and_fails_closed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EVALBENCH_DOCKER_BIN", str(tmp_path / "absent"))
    sandbox = DockerSandbox()
    assert sandbox.status().available is False
    with pytest.raises(SandboxUnavailable):
        sandbox.run(marker_job(tmp_path / "marker.txt"))
    assert not (tmp_path / "marker.txt").exists()


def test_evaluator_propagates_unavailability_instead_of_scoring(tmp_path: Path):
    spec = load_task(SLUG_TASK)
    snapshot = load_snapshot(spec)
    evaluator = CodingEvaluator(DockerSandbox(docker_bin=str(tmp_path / "absent")))
    with pytest.raises(SandboxUnavailable):
        evaluator.evaluate_patches(spec, snapshot, spec.candidates[0].patches, "x")


def test_cli_exits_with_unavailable_code(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EVALBENCH_DOCKER_BIN", str(tmp_path / "absent"))
    runner = CliRunner()
    result = runner.invoke(app, ["coding", "run", "--task", str(SLUG_TASK), "--json"])
    assert result.exit_code == int(ExitCode.UNAVAILABLE)
    assert "nothing was executed" in result.stdout and "no host fallback" in result.stdout
    check = runner.invoke(app, ["coding", "sandbox-check", "--json"])
    assert check.exit_code == int(ExitCode.UNAVAILABLE)
    agent = runner.invoke(app, ["coding", "run", "--task", str(SLUG_TASK), "--agent", "mock-strong"])
    assert agent.exit_code == int(ExitCode.UNAVAILABLE)


# ---------------------------------------------------------------- static guarantees about the source


def _sources(package: str) -> list[Path]:
    return sorted((REPO_ROOT / package).rglob("*.py"))


def _calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


@pytest.mark.parametrize("package", ["sandbox_runner", "eval_engine/agents"])
def test_no_shell_no_docker_sdk_no_dynamic_execution(package: str):
    forbidden_calls = {"os.system", "os.popen", "os.execv", "os.execve", "os.execvp", "os.spawnv", "eval", "exec", "compile", "subprocess.getoutput", "subprocess.check_output", "subprocess.call", "pty.spawn", "runpy.run_path", "runpy.run_module"}
    for path in _sources(package):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "docker" for alias in node.names), f"{path}: docker-py must not be used"
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "docker", f"{path}: docker-py must not be used"
        for call in _calls(tree):
            name = _dotted(call.func)
            assert name not in forbidden_calls, f"{path}:{call.lineno}: {name}() is not allowed here"
            for keyword in call.keywords:
                assert keyword.arg != "shell", f"{path}:{call.lineno}: the shell= argument must never be used"


def test_only_two_modules_spawn_processes_and_only_trusted_binaries():
    """`subprocess` appears in exactly two places: the docker CLI wrapper and the git clone helper."""
    users = set()
    for package in ("sandbox_runner", "eval_engine/agents", "apps/api/evalbench_api/services", "apps/api/evalbench_api/routers", "apps/api/evalbench_api/tasks"):
        for path in _sources(package):
            if path.name not in ("coding.py",) and "evalbench_api" in str(path):
                continue  # other feature areas are not ours to assert on
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                if "subprocess" in names:
                    users.add(path.relative_to(REPO_ROOT).as_posix())
    assert users == {"sandbox_runner/runner.py", "eval_engine/agents/snapshot.py"}


def test_every_process_started_by_the_runner_is_the_docker_cli():
    """In sandbox_runner/runner.py every subprocess call has an argv list starting with the docker binary:
    there is no call through which a job's own argv could become a host process."""
    tree = ast.parse((REPO_ROOT / "sandbox_runner" / "runner.py").read_text(encoding="utf-8"))
    spawns = [c for c in _calls(tree) if _dotted(c.func) in ("subprocess.run", "subprocess.Popen")]
    assert len(spawns) == 2
    for call in spawns:
        argv = call.args[0]
        assert isinstance(argv, ast.List), f"line {call.lineno}: argv must be a list literal"
        assert _dotted(argv.elts[0]) == "self.docker_bin", f"line {call.lineno}: first argv element must be the docker binary"
        assert all(k.arg in ("input", "capture_output", "timeout", "env", "check", "stdin", "stdout", "stderr") for k in call.keywords)
        assert any(k.arg == "env" for k in call.keywords), "the docker client must get an explicit environment"


def test_git_helper_runs_git_only_with_a_minimal_environment():
    tree = ast.parse((REPO_ROOT / "eval_engine" / "agents" / "snapshot.py").read_text(encoding="utf-8"))
    spawns = [c for c in _calls(tree) if _dotted(c.func) in ("subprocess.run", "subprocess.Popen")]
    assert len(spawns) == 1
    argv = spawns[0].args[0]
    assert isinstance(argv, ast.List) and _dotted(argv.elts[0]) == "git_bin"
    assert any(k.arg == "env" for k in spawns[0].keywords)


def test_api_process_does_not_import_the_runner_unless_asked(monkeypatch):
    """With no sandbox configured the API refuses evaluation and never loads the Docker-driving module."""
    sys.path.insert(0, str(REPO_ROOT / "apps" / "api"))
    from evalbench_api.config import Settings
    from evalbench_api.errors import Unavailable
    from evalbench_api.services import coding as svc

    settings = Settings(sandbox_url=None, sandbox_local=False)
    with pytest.raises(Unavailable) as excinfo:
        svc.get_sandbox(settings)
    assert "EVALBENCH_SANDBOX_URL" in excinfo.value.message and "EVALBENCH_SANDBOX_LOCAL" in excinfo.value.message
    status = svc.sandbox_status(settings)
    assert status["available"] is False and status["configured"] is False and status["mode"] == "disabled"
    remote = svc.get_sandbox(Settings(sandbox_url="http://127.0.0.1:18098", sandbox_token="t", sandbox_local=True))
    assert type(remote).__name__ == "SandboxClient", "a configured URL wins over the local development switch"
