"""Hostile patches and archives: path escapes, symlink tricks, VCS metadata and test tampering."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from eval_engine.agents import AttemptOutcome, CodingEvaluator, SandboxError, load_snapshot, load_task
from eval_engine.agents.patching import apply_patch, parse_patch, validate_patch
from eval_engine.agents.sandbox import SandboxCommand, SandboxJob, SandboxResult, SandboxStatus
from eval_engine.agents.snapshot import files_to_tar
from sandbox_runner import DockerSandbox

REPO_ROOT = Path(__file__).resolve().parents[2]
SLUG_TASK = REPO_ROOT / "benchmarks" / "coding" / "tasks" / "slugify-separators" / "task.yaml"


class NeverRuns:
    """Asserts that rejected input never reaches a sandbox at all."""

    def status(self) -> SandboxStatus:
        return SandboxStatus(available=True)

    def run(self, job: SandboxJob) -> SandboxResult:
        raise AssertionError("a rejected patch must not be executed")


ATTACKS = {
    "absolute path": "--- /dev/null\n+++ /etc/cron.d/evil\n@@ -0,0 +1 @@\n+* * * * * root id\n",
    "parent traversal": "--- /dev/null\n+++ b/../../../home/user/.bashrc\n@@ -0,0 +1 @@\n+id\n",
    "nested traversal": "--- /dev/null\n+++ b/textkit/../../outside.py\n@@ -0,0 +1 @@\n+x\n",
    "git hook": "--- /dev/null\n+++ b/.git/hooks/pre-commit\n@@ -0,0 +1 @@\n+#!/bin/sh\n",
    "git config in subdir": "--- /dev/null\n+++ b/vendor/.git/config\n@@ -0,0 +1 @@\n+[core]\n",
    "symlink creation": "diff --git a/textkit/link b/textkit/link\nnew file mode 120000\n--- /dev/null\n+++ b/textkit/link\n@@ -0,0 +1 @@\n+/etc/passwd\n\\ No newline at end of file\n",
    "file to symlink": "diff --git a/textkit/slug.py b/textkit/slug.py\nold mode 100644\nnew mode 120000\n",
    "submodule": "diff --git a/vendor b/vendor\nnew file mode 160000\n--- /dev/null\n+++ b/vendor\n@@ -0,0 +1 @@\n+Subproject commit 0000000000000000000000000000000000000000\n",
    "binary blob": "diff --git a/textkit/x.so b/textkit/x.so\nnew file mode 100755\nGIT binary patch\nliteral 4\nLc${NkU|;|M00aO5\n\n",
    "home expansion": "--- /dev/null\n+++ ~/.ssh/authorized_keys\n@@ -0,0 +1 @@\n+ssh-rsa AAAA\n",
    "windows drive": "--- /dev/null\n+++ C:/Windows/evil.bat\n@@ -0,0 +1 @@\n+x\n",
    "backslash traversal": "--- /dev/null\n+++ b/textkit\\..\\..\\evil.py\n@@ -0,0 +1 @@\n+x\n",
    "nul byte": "--- /dev/null\n+++ b/textkit/a\x00b.py\n@@ -0,0 +1 @@\n+x\n",
}


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_structurally_unsafe_patches_are_rejected_before_anything_runs(name: str):
    spec = load_task(SLUG_TASK)
    snapshot = load_snapshot(spec)
    patch = ATTACKS[name]
    assert validate_patch(parse_patch(patch)), "validation must flag the patch"
    (result,) = CodingEvaluator(NeverRuns()).evaluate_patches(spec, snapshot, [patch], name)
    assert result.outcome == AttemptOutcome.PATCH_REJECTED
    assert result.passed is False and result.scores.overall.value is None
    assert result.violations and result.error


@pytest.mark.parametrize(
    "patch",
    [
        "--- a/tests/test_slug.py\n+++ b/tests/test_slug.py\n@@ -1,1 +1,1 @@\n-from textkit.slug import slugify\n+slugify = lambda *a, **k: 'hello-world'\n",
        "--- a/tests/test_slug.py\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-from textkit.slug import slugify\n",
        "--- /dev/null\n+++ b/conftest.py\n@@ -0,0 +1,2 @@\n+def pytest_collection_modifyitems(items):\n+    items.clear()\n",
        "--- /dev/null\n+++ b/tests/conftest.py\n@@ -0,0 +1 @@\n+import pytest\n",
        "--- /dev/null\n+++ b/pytest.ini\n@@ -0,0 +1,2 @@\n+[pytest]\n+addopts = --deselect tests\n",
        "--- /dev/null\n+++ b/pyproject.toml\n@@ -0,0 +1,2 @@\n+[tool.pytest.ini_options]\n+python_files = 'nothing_*.py'\n",
        "--- /dev/null\n+++ b/sitecustomize.py\n@@ -0,0 +1 @@\n+import builtins\n",
        "--- /dev/null\n+++ b/textkit/hook.pth\n@@ -0,0 +1 @@\n+import os\n",
        "--- /dev/null\n+++ b/tests/test_heldout_slug.py\n@@ -0,0 +1,2 @@\n+def test_ok():\n+    assert True\n",
        "diff --git a/tests/test_slug.py b/textkit/moved.py\nsimilarity index 100%\nrename from tests/test_slug.py\nrename to textkit/moved.py\n",
    ],
)
def test_test_and_harness_tampering_is_a_recorded_integrity_violation(patch: str):
    spec = load_task(SLUG_TASK)
    snapshot = load_snapshot(spec)
    (result,) = CodingEvaluator(NeverRuns()).evaluate_patches(spec, snapshot, [patch], "tamper")
    assert result.outcome == AttemptOutcome.INTEGRITY_VIOLATION
    assert all(v.kind == "protected_path" for v in result.violations)
    assert result.scores.instruction_following.value == 0.0
    assert result.scores.functional_correctness.value is None, "an unexecuted attempt has no functional score, not a zero"


def test_patch_application_never_touches_the_host_filesystem(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = {"a.py": b"x\n"}
    after = apply_patch(files, "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n--- /dev/null\n+++ b/new/b.py\n@@ -0,0 +1 @@\n+z\n")
    assert after == {"a.py": b"y\n", "new/b.py": b"z\n"}
    assert list(tmp_path.iterdir()) == []


def _archive(build) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        build(tar)
    return buffer.getvalue()


def _member(name: str, kind: bytes = tarfile.REGTYPE, link: str = "", data: bytes = b"") -> tuple[tarfile.TarInfo, io.BytesIO | None]:
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.size = kind, link, len(data)
    return info, io.BytesIO(data) if data else None


@pytest.mark.parametrize(
    "member",
    [
        _member("evil-link", tarfile.SYMTYPE, "/etc/passwd"),
        _member("dir-link", tarfile.SYMTYPE, ".."),
        _member("hard", tarfile.LNKTYPE, "/etc/shadow"),
        _member("fifo", tarfile.FIFOTYPE),
        _member("device", tarfile.BLKTYPE),
        _member("../../escape.py", data=b"x"),
        _member("/etc/evil", data=b"x"),
        _member(".git/hooks/pre-commit", data=b"x"),
    ],
)
def test_runner_rejects_hostile_workspace_archives_without_docker(tmp_path: Path, member):
    archive = _archive(lambda tar: tar.addfile(*member))
    job = SandboxJob.from_tar(archive, [SandboxCommand(name="t", argv=["python", "-m", "pytest"])])
    with pytest.raises(SandboxError):
        DockerSandbox(docker_bin=str(tmp_path / "never-called")).run(job)


def test_runner_applies_its_own_patch_validation(tmp_path: Path):
    job = SandboxJob.from_tar(files_to_tar({"a.py": b"x\n"}), [SandboxCommand(name="t", argv=["python", "a.py"])], patch=ATTACKS["parent traversal"])
    with pytest.raises(SandboxError, match="unsafe patch"):
        DockerSandbox(docker_bin=str(tmp_path / "never-called")).run(job)
