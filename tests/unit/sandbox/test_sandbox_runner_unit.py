"""Sandbox runner logic that can be verified without a Docker daemon."""

from __future__ import annotations

import io
import os
import stat
import tarfile
from pathlib import Path

import pytest

from eval_engine.agents.sandbox import (
    ResourceLimits,
    SandboxCommand,
    SandboxError,
    SandboxJob,
    SandboxUnavailable,
)
from eval_engine.agents.snapshot import files_to_tar, tar_to_files
from sandbox_runner import DockerSandbox, container_flags, validate_packages
from sandbox_runner.runner import BASE_ENV, _Capture, _public_flags


def job(files: dict[str, bytes] | None = None, argv: list[str] | None = None, **kw: object) -> SandboxJob:
    return SandboxJob.from_tar(files_to_tar(files or {"m.py": b"print(1)\n"}), [SandboxCommand(name="c", argv=argv or ["python", "m.py"])], **kw)  # type: ignore[arg-type]


def fake_docker(tmp_path: Path, script: str) -> str:
    """A stand-in `docker` executable that records its invocations."""
    path = tmp_path / "docker"
    path.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/calls.log\n{script}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_container_flags_contain_every_isolation_control():
    limits = ResourceLimits(memory_mb=256, cpus=0.5, pids=64, tmp_mb=32, workspace_mb=48)
    flags = container_flags(limits, dict(BASE_ENV), name="n", job_id="j")
    joined = " ".join(flags)
    for expected in (
        "--network none",
        "--user 1000:1000",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--read-only",
        "--tmpfs /tmp:rw,noexec,nosuid,nodev,size=32m,uid=1000,gid=1000,mode=1777",
        "--tmpfs /workspace:rw,noexec,nosuid,nodev,size=48m,uid=1000,gid=1000,mode=0755",
        "--memory 256m",
        "--memory-swap 256m",
        "--cpus 0.5",
        "--pids-limit 64",
        "--pull never",
        "--ipc private",
        "--label evalbench.sandbox=1",
        "--label evalbench.job=j",
    ):
        assert expected in joined, expected
    forbidden = ("--privileged", "-v", "--volume", "--mount", "--device", "--cap-add", "--pid", "--volumes-from", "--net=host", "--userns", "--group-add")
    assert not any(flag in forbidden or flag.startswith(("--mount=", "--volume=", "-v=")) for flag in flags)
    assert "docker.sock" not in joined and "host" not in [flags[i + 1] for i, f in enumerate(flags) if f == "--network"]
    assert "--runtime" not in flags
    assert container_flags(limits, {}, name="n", job_id="j", runtime="runsc")[-2:] == ["--runtime", "runsc"]


def test_environment_is_always_passed_as_explicit_name_value_pairs():
    flags = container_flags(ResourceLimits(), {**BASE_ENV, "TASK_FLAG": "on"}, name="n", job_id="j")
    values = [flags[i + 1] for i, f in enumerate(flags) if f == "--env"]
    assert all("=" in v for v in values), "a bare --env NAME would inherit the host's value"
    assert sorted(v.split("=")[0] for v in values) == sorted([*BASE_ENV, "TASK_FLAG"])
    public = _public_flags(flags)
    assert "TASK_FLAG=<set>" in public and "HOME=/tmp" in public and "TASK_FLAG=on" not in public


def test_docker_client_environment_excludes_host_secrets(monkeypatch):
    monkeypatch.setenv("MY_API_TOKEN", "super-secret-value")
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    env = DockerSandbox()._client_env()
    assert "MY_API_TOKEN" not in env and "super-secret-value" not in env.values()
    assert env["DOCKER_HOST"] == "unix:///var/run/docker.sock" and env["DOCKER_BUILDKIT"] == "1"
    assert set(env) <= {"PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH", "DOCKER_BUILDKIT"}


@pytest.mark.parametrize("spec", ["requests", "requests==2.32.3", "numpy>=1.26,<3", "pydantic[email]~=2.7", " six == 1.16.0 "])
def test_valid_package_requirements(spec):
    assert validate_packages([spec]) == [spec.replace(" ", "")]


@pytest.mark.parametrize(
    "spec",
    ["", "-r requirements.txt", "--index-url=http://evil", "git+https://example.invalid/x.git", "https://example.invalid/x.whl", "./local", "pkg; rm -rf /", "pkg'", "pkg$(id)", "pkg`id`", "pkg && id", "../x", "pkg @ file:///etc"],
)
def test_package_requirements_that_could_smuggle_options_or_shell_are_rejected(spec):
    with pytest.raises(SandboxError):
        validate_packages([spec])


def test_packages_are_deduplicated_and_sorted_so_the_image_key_is_stable():
    assert validate_packages(["six==1.16.0", "attrs", "six==1.16.0"]) == ["attrs", "six==1.16.0"]


def test_materialize_sanitizes_patches_and_overlays():
    files = {"m.py": b"a\n", "tests/test_m.py": b"old\n"}
    patch = "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+b\n"
    archive = DockerSandbox._materialize(job(files, patch=patch, overlay_files={"tests/test_hidden.py": "def test(): pass\n"}))
    assert tar_to_files(archive) == {"m.py": b"b\n", "tests/test_m.py": b"old\n", "tests/test_hidden.py": b"def test(): pass\n"}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert {(m.uid, m.gid) for m in tar.getmembers()} == {(1000, 1000)}
        assert all(m.isreg() or m.isdir() for m in tar.getmembers())


@pytest.mark.parametrize(
    "kw",
    [
        {"patch": "--- a/../x\n+++ b/../x\n@@ -0,0 +1 @@\n+x\n"},
        {"patch": "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-a\n+b\n"},
        {"patch": "nonsense"},
        {"overlay_files": {"../escape.py": "x"}},
        {"overlay_files": {"/abs.py": "x"}},
    ],
)
def test_materialize_rejects_unsafe_input(kw):
    with pytest.raises(SandboxError):
        DockerSandbox._materialize(job(**kw))


def test_materialize_rejects_symlink_archives_and_oversized_workspaces():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        link = tarfile.TarInfo("link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    with pytest.raises(SandboxError, match="not a regular file"):
        DockerSandbox._materialize(SandboxJob.from_tar(buffer.getvalue(), [SandboxCommand(name="c", argv=["pytest"])]))
    with pytest.raises(SandboxError, match=r"larger than|exceeds"):
        DockerSandbox._materialize(job({"big.bin": b"x" * (2 * 1024 * 1024)}, limits=ResourceLimits(workspace_mb=1)))
    with pytest.raises(SandboxError, match="base64"):
        DockerSandbox._materialize(SandboxJob(workspace_tar_b64="!!!not base64!!!", commands=[SandboxCommand(name="c", argv=["pytest"])]))


def test_invalid_jobs_are_rejected_before_docker_is_touched(tmp_path: Path):
    sandbox = DockerSandbox(docker_bin=fake_docker(tmp_path, "exit 0"))
    for bad in (
        job(argv=["sh", "-c", "id"]),
        job(argv=["python", "-c", "print(1)"]),
        job(output_files=["/etc/shadow"]),
        job(output_files=["/tmp/../etc/shadow"]),
        job(output_files=["../x"]),
        job(env={"PATH": "/evil"}),
        job(packages=["--index-url=http://evil"]),
        job(allowed_commands=[["bash"]]),
    ):
        with pytest.raises(SandboxError):
            sandbox.run(bad)
    assert not (tmp_path / "calls.log").exists(), "docker must not be invoked for an invalid job"


def test_job_model_validation():
    with pytest.raises(ValueError):
        job(env={"BAD NAME": "x"})
    with pytest.raises(ValueError):
        SandboxJob.from_tar(b"", [])
    with pytest.raises(ValueError):
        job(job_id="../../x")
    with pytest.raises(ValueError):
        ResourceLimits(memory_mb=8)
    with pytest.raises(ValueError):
        ResourceLimits(timeout_s=0)


def test_capture_bounds_memory_and_marks_truncation():
    stream = io.BytesIO(b"H" * 5_000 + b"M" * 1_000_000 + b"T" * 5_000)
    capture = _Capture(stream, 10_000)
    capture.run()
    text, truncated = capture.text(20_000)
    assert truncated and capture.total == 1_010_000
    assert text.startswith("H" * 5_000) and text.endswith("T" * 5_000)
    assert "bytes truncated" in text and len(text) < 11_000
    small = _Capture(io.BytesIO(b"hello"), 10_000)
    small.run()
    assert small.text(10_000) == ("hello", False)


def test_capture_redacts_secret_shaped_output():
    capture = _Capture(io.BytesIO(b"key: sk-abcdefghijklmnopqrstuvwxyz012345\n"), 10_000)
    capture.run()
    text, _ = capture.text(10_000)
    assert "sk-abcdefghij" not in text and "[REDACTED]" in text


def test_status_reports_unavailable_without_docker(tmp_path: Path):
    status = DockerSandbox(docker_bin=str(tmp_path / "missing-docker")).status()
    assert status.available is False and "not found" in (status.reason or "")
    assert "gVisor" in status.warning
    down = DockerSandbox(docker_bin=fake_docker(tmp_path, "echo 'Cannot connect to the Docker daemon' >&2; exit 1")).status()
    assert down.available is False and "not reachable" in (down.reason or "")


def test_missing_dockerfile_and_missing_configured_image_are_unavailable(tmp_path: Path):
    docker = fake_docker(tmp_path, 'case "$1" in version) echo 29.0.0;; *) exit 1;; esac')
    with pytest.raises(SandboxUnavailable, match="Dockerfile not found"):
        DockerSandbox(docker_bin=docker, dockerfile=tmp_path / "nope").run(job())
    with pytest.raises(SandboxUnavailable, match="not present locally"):
        DockerSandbox(docker_bin=docker, image="custom:tag").run(job())
    assert DockerSandbox(docker_bin=docker, image="custom:tag").status().available is False


def test_container_is_removed_even_when_materialization_fails(tmp_path: Path):
    script = 'case "$1" in version) echo 29.0.0;; image) exit 0;; run) echo cid;; exec) echo "tar: write error" >&2; exit 2;; rm) exit 0;; *) exit 0;; esac'
    sandbox = DockerSandbox(docker_bin=fake_docker(tmp_path, script), image="custom:tag")
    with pytest.raises(SandboxError, match="materialize"):
        sandbox.run(job())
    calls = (tmp_path / "calls.log").read_text().splitlines()
    assert calls[-1].startswith("rm --force --volumes evalbench-sbx-")
    run_line = next(c for c in calls if c.startswith("run "))
    assert "--network none" in run_line and "--privileged" not in run_line and " -v " not in run_line


def test_failed_container_start_is_unavailable_and_still_cleans_up(tmp_path: Path):
    script = 'case "$1" in version) echo 29.0.0;; image) exit 0;; run) echo "no such runtime" >&2; exit 125;; *) exit 0;; esac'
    sandbox = DockerSandbox(docker_bin=fake_docker(tmp_path, script), image="custom:tag")
    with pytest.raises(SandboxUnavailable, match="could not start"):
        sandbox.run(job())
    assert (tmp_path / "calls.log").read_text().splitlines()[-1].startswith("rm --force")


def test_build_ca_bundle_falls_back_to_standard_variables(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n")
    for name in ("EVALBENCH_SANDBOX_BUILD_CA_BUNDLE", "PIP_CERT", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    assert DockerSandbox()._build_ca is None
    monkeypatch.setenv("PIP_CERT", str(bundle))
    assert DockerSandbox()._build_ca == bundle
    monkeypatch.setenv("EVALBENCH_SANDBOX_BUILD_CA_BUNDLE", str(tmp_path / "missing.pem"))
    assert DockerSandbox()._build_ca is None  # an explicit but missing file is not silently replaced
    assert os.environ["PIP_CERT"] == str(bundle)
