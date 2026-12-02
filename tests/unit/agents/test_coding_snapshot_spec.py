from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
from _coding_fakes import BUNDLED, MULTITURN_TASK, SLUG_TASK

from eval_engine.agents.snapshot import (
    SnapshotError,
    clone_at_commit,
    files_to_tar,
    snapshot_directory,
    snapshot_from_text_files,
    tar_to_files,
    tree_fingerprint,
)
from eval_engine.agents.spec import (
    DEFAULT_PROTECTED_PATHS,
    CodingTaskSpec,
    TaskConfigError,
    load_bundled_tasks,
    load_snapshot,
    load_task,
)


def test_tree_fingerprint_matches_hand_computed_reference():
    files = {"b.txt": b"world", "a.txt": b"hello"}
    expected = hashlib.sha256(b"a.txt\x005\x00hello" + b"b.txt\x005\x00world").hexdigest()
    assert tree_fingerprint(files) == expected
    assert tree_fingerprint(dict(reversed(list(files.items())))) == expected  # insertion order is irrelevant


def test_tree_fingerprint_is_unambiguous():
    assert tree_fingerprint({"a": b"bc"}) != tree_fingerprint({"ab": b"c"})
    assert tree_fingerprint({"a": b""}) != tree_fingerprint({})
    assert tree_fingerprint({"a": b"x"}) != tree_fingerprint({"a": b"y"})


def test_snapshot_directory_ignores_caches_and_never_follows_symlinks(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "m.cpython-312.pyc").write_bytes(b"\x00")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n")
    secret = tmp_path.parent / "outside-secret.txt"
    secret.write_text("do not read")
    os.symlink(secret, tmp_path / "link.txt")
    os.symlink(tmp_path.parent, tmp_path / "linkdir")
    snap = snapshot_directory(tmp_path)
    assert set(snap.files) == {"pkg/m.py"}
    assert sorted(snap.skipped) == ["link.txt", "linkdir"]
    info = snap.info()
    assert (info.file_count, info.size_bytes) == (1, 6)
    assert info.tree_sha256 == tree_fingerprint({"pkg/m.py": b"x = 1\n"})


def test_snapshot_limits_and_missing_directory(tmp_path: Path):
    for i in range(4):
        (tmp_path / f"f{i}.txt").write_text("data")
    with pytest.raises(SnapshotError, match="more than 3 files"):
        snapshot_directory(tmp_path, max_files=3)
    with pytest.raises(SnapshotError, match="larger than 10 bytes"):
        snapshot_directory(tmp_path, max_bytes=10)
    with pytest.raises(SnapshotError, match="does not exist"):
        snapshot_directory(tmp_path / "nope")


def test_tar_round_trip_is_deterministic_and_owned_by_requested_uid():
    files = {"a/b/c.py": b"print(1)\n", "top.txt": b"x"}
    data = files_to_tar(files, uid=1000, gid=1000)
    assert data == files_to_tar(dict(reversed(list(files.items()))), uid=1000, gid=1000)
    assert tar_to_files(data) == files
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = tar.getmembers()
    assert {m.uid for m in members} == {1000} and {m.mtime for m in members} == {0}
    assert [m.name for m in members if m.isdir()] == ["a", "a/b"]


def _tar_with(member: tarfile.TarInfo, payload: bytes = b"") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        tar.addfile(member, io.BytesIO(payload) if payload else None)
    return buffer.getvalue()


def test_hostile_archives_are_rejected():
    link = tarfile.TarInfo("evil")
    link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
    hard = tarfile.TarInfo("hard")
    hard.type, hard.linkname = tarfile.LNKTYPE, "../../etc/passwd"
    device = tarfile.TarInfo("dev")
    device.type = tarfile.CHRTYPE
    for member in (link, hard, device):
        with pytest.raises(SnapshotError, match="not a regular file"):
            tar_to_files(_tar_with(member))
    for name in ("../escape.txt", "/abs.txt", ".git/config", "a/../../b"):
        member = tarfile.TarInfo(name)
        member.size = 1
        with pytest.raises(SnapshotError, match="unsafe path"):
            tar_to_files(_tar_with(member, b"x"))
    with pytest.raises(SnapshotError, match="invalid tar"):
        tar_to_files(b"this is not a tar archive at all")
    big = tarfile.TarInfo("big.bin")
    big.size = 2048
    with pytest.raises(SnapshotError, match="larger than"):
        tar_to_files(_tar_with(big, b"x" * 2048), max_bytes=1024)


def test_inline_snapshot_rejects_unsafe_paths():
    assert snapshot_from_text_files({"./a.py": "x"}).files == {"a.py": b"x"}
    with pytest.raises(SnapshotError):
        snapshot_from_text_files({"../a.py": "x"})


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_clone_at_pinned_commit_from_a_local_repository(tmp_path: Path):
    """Exercises the git path offline against a file:// remote (real remotes need network)."""
    origin = tmp_path / "origin"
    origin.mkdir()

    def git(*args: str) -> str:
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
        done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=origin, env=env, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    git("init", "--quiet")
    (origin / "m.py").write_text("v = 1\n")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")
    first = git("rev-parse", "HEAD")
    (origin / "m.py").write_text("v = 2\n")
    git("commit", "--quiet", "-am", "second")
    snap = clone_at_commit(f"file://{origin}", first)
    assert snap.files == {"m.py": b"v = 1\n"}
    assert snap.commit_sha == first
    with pytest.raises(SnapshotError, match=r"not found|fetch failed"):
        clone_at_commit(f"file://{origin}", "0" * 40)


@pytest.mark.parametrize(("url", "commit"), [("https://example.invalid/r.git", ""), ("https://example.invalid/r.git", "main"), ("--upload-pack=evil", "a" * 40), ("ftp://x/y", "a" * 40)])
def test_clone_validates_url_and_requires_a_pinned_commit(url, commit):
    with pytest.raises(SnapshotError):
        clone_at_commit(url, commit)


# ------------------------------------------------------------------------------------------- spec


def test_bundled_tasks_load_and_are_labelled_synthetic():
    specs = load_bundled_tasks()
    assert {s.name for s in specs} == {"slugify-separators", "duration-compound", "top-words-multiturn"}
    for spec in specs:
        assert spec.is_synthetic
        assert spec.public_tests and spec.heldout_tests
        assert len(spec.candidates) == 2
        assert {"mock-strong", "mock-weak"} <= set(spec.mock_agent_scripts)
        snapshot = load_snapshot(spec)
        assert all(path in snapshot.files for path in spec.public_tests)
        assert not any(path in snapshot.files for path in spec.all_heldout_paths()), "held-out tests must not live in the repo"
    assert sum(s.turns > 1 for s in specs) == 1
    assert (BUNDLED / "README.md").read_text().lower().count("synthetic") >= 2


def test_example_file_extends_the_bundled_task():
    spec = load_task(BUNDLED.parents[1] / "examples" / "coding.yaml")
    assert spec.name == "slugify-separators"
    assert spec.evaluation.weights.functional_correctness == 0.40
    assert "def test_no_trailing_separator" in spec.heldout_tests["tests/test_heldout_slug.py"]


def test_protected_paths_and_public_view_hide_private_material():
    spec = load_task(MULTITURN_TASK)
    protected = spec.effective_protected_paths()
    assert set(DEFAULT_PROTECTED_PATHS) <= set(protected)
    assert "tests/test_heldout_top_words_stopwords.py" in protected and "tests/test_stats.py" in protected
    assert spec.turns == 2
    assert list(spec.heldout_for_turn(1)) == ["tests/test_heldout_top_words.py"]
    assert len(spec.heldout_for_turn(2)) == 2  # cumulative
    view = spec.public_view()
    text = str(view)
    assert "def test_" not in text and "diff --git" not in text
    assert view["heldout_test_paths"] == ["tests/test_heldout_top_words.py"]
    assert view["candidates"][0] == {"label": "correct-both-turns", "description": spec.candidates[0].description, "turns": 2}
    assert spec.checksum() == load_task(MULTITURN_TASK).checksum()


def _minimal(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {"name": "t", "repo": {"files": {"m.py": "x = 1\n"}}, "problem_statement": "fix it"}
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "overrides",
    [
        {"repo": {}},
        {"repo": {"path": "x", "files": {"a": "b"}}},
        {"repo": {"url": "https://example.invalid/x.git"}},
        {"heldout_tests": {"../escape.py": "x"}},
        {"public_tests": ["/abs/test.py"]},
        {"test_commands": {"bogus": ["python"]}},
        {"constraints": [{"description": "c", "check": {"type": "max_changed_files", "value": "many"}}]},
        {"constraints": [{"description": "c", "check": {"type": "forbidden_pattern", "value": "("}}]},
        {"evaluation": {"weights": dict.fromkeys(("functional_correctness", "regression_free", "task_completion", "maintainability", "scope", "instruction_following", "resource_efficiency"), 0)}},
        {"candidates": [{"label": "a", "patches": ["p"]}, {"label": "a", "patches": ["p"]}]},
        {"candidates": [{"label": "a", "patches": ["p1", "p2"]}]},
        {"unknown_key": 1},
        {"limits": {"memory_mb": 1}},
    ],
)
def test_invalid_specs_are_rejected(overrides):
    with pytest.raises(ValueError):
        CodingTaskSpec.model_validate(_minimal(**overrides))


def test_string_constraints_become_free_text():
    spec = CodingTaskSpec.model_validate(_minimal(constraints=["be nice", {"description": "small", "check": {"type": "max_changed_lines", "value": 5}}]))
    assert [c.check is None for c in spec.constraints] == [True, False]


def test_loader_errors(tmp_path: Path):
    with pytest.raises(TaskConfigError, match="cannot read"):
        load_task(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed")
    with pytest.raises(TaskConfigError, match="invalid YAML"):
        load_task(bad)
    bad.write_text("- just\n- a list\n")
    with pytest.raises(TaskConfigError, match="mapping"):
        load_task(bad)
    bad.write_text("name: t\nproblem_statement: p\nrepo: {files: {a.py: x}}\nheldout_tests:\n  tests/t.py: {file: ../../../../etc/hostname}\n")
    with pytest.raises(TaskConfigError, match="escapes the task directory"):
        load_task(bad)
    bad.write_text("name: t\nrepo: {files: {a.py: x}}\n")
    with pytest.raises(TaskConfigError) as excinfo:
        load_task(bad)
    assert any("problem_statement" in e for e in excinfo.value.errors)
    bad.write_text("name: t\nproblem_statement: p\nrepo: {path: ./does-not-exist}\n")
    with pytest.raises(TaskConfigError, match="cannot load repository"):
        load_snapshot(load_task(bad))


def test_loader_resolves_file_references_and_relative_repo(tmp_path: Path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "m.py").write_text("x = 1\n")
    (tmp_path / "hidden.py").write_text("def test_hidden():\n    assert True\n")
    task = tmp_path / "task.yaml"
    task.write_text("name: local\nproblem_statement: p\nrepo: {path: repo}\nheldout_tests:\n  tests/test_hidden.py: {file: hidden.py}\n")
    spec = load_task(task)
    assert spec.heldout_tests == {"tests/test_hidden.py": "def test_hidden():\n    assert True\n"}
    assert load_snapshot(spec).files == {"m.py": b"x = 1\n"}
    assert SLUG_TASK.exists()
