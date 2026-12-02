"""Repository snapshots: an immutable in-memory copy of a repository with a deterministic fingerprint.

A snapshot is ``{relative posix path: bytes}``. Working on a mapping instead of a checkout gives every
candidate an independent copy for free (``dict(files)``), makes path confinement trivial for the agent's
file tools and means the host never has a directory containing candidate-controlled files — the files
only become a real filesystem inside the sandbox container.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from eval_engine.agents.patching import Files, UnsafePathError, matches_any, normalize_relpath

IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".venv", "venv", "node_modules", ".tox"}
IGNORED_SUFFIXES = (".pyc", ".pyo")
MAX_FILES = 5_000
MAX_BYTES = 50 * 1024 * 1024
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_URL_RE = re.compile(r"^(https://|ssh://|git@|file://)[^\s]+$")


class SnapshotError(ValueError):
    """The repository cannot be snapshotted (too large, unsafe archive, clone failure)."""


class SnapshotInfo(BaseModel):
    tree_sha256: str
    file_count: int
    size_bytes: int
    commit_sha: str | None = None
    source: str = ""
    skipped: list[str] = []


@dataclass(frozen=True)
class RepositorySnapshot:
    files: Files
    commit_sha: str | None = None
    source: str = ""
    skipped: tuple[str, ...] = field(default_factory=tuple)

    @property
    def tree_sha256(self) -> str:
        return tree_fingerprint(self.files)

    @property
    def size_bytes(self) -> int:
        return sum(len(v) for v in self.files.values())

    def info(self) -> SnapshotInfo:
        return SnapshotInfo(
            tree_sha256=self.tree_sha256,
            file_count=len(self.files),
            size_bytes=self.size_bytes,
            commit_sha=self.commit_sha,
            source=self.source,
            skipped=list(self.skipped),
        )

    def copy_files(self) -> Files:
        """An independent workspace (bytes are immutable, so a shallow copy is a full copy)."""
        return dict(self.files)

    def protected_hashes(self, patterns: list[str]) -> dict[str, str]:
        return protected_hashes(self.files, patterns)


def tree_fingerprint(files: Files) -> str:
    """SHA-256 over the sorted relative paths and their contents.

    For every path in byte-wise sorted order the digest absorbs ``<path> NUL <decimal length> NUL
    <content>``. The length prefix makes the encoding unambiguous (two different trees can never produce
    the same byte stream). File modes and timestamps are deliberately not part of the fingerprint.
    """
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.encode("utf-8")):
        content = files[path]
        digest.update(path.encode("utf-8") + b"\x00" + str(len(content)).encode("ascii") + b"\x00")
        digest.update(content)
    return digest.hexdigest()


def protected_hashes(files: Files, patterns: list[str]) -> dict[str, str]:
    """``{path: sha256}`` for every file matching a protected pattern."""
    return {p: hashlib.sha256(files[p]).hexdigest() for p in sorted(files) if matches_any(p, patterns)}


def _check_budget(count: int, size: int, max_files: int, max_bytes: int) -> None:
    if count > max_files:
        raise SnapshotError(f"repository has more than {max_files} files")
    if size > max_bytes:
        raise SnapshotError(f"repository is larger than {max_bytes} bytes")


def snapshot_directory(
    root: str | Path, *, commit_sha: str | None = None, max_files: int = MAX_FILES, max_bytes: int = MAX_BYTES
) -> RepositorySnapshot:
    """Read a directory tree into a snapshot. Symlinks are never followed; they are listed in ``skipped``."""
    base = Path(root)
    if not base.is_dir():
        raise SnapshotError(f"repository path does not exist or is not a directory: {root}")
    files: Files = {}
    skipped: list[str] = []
    total = 0
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        kept = []
        for d in sorted(dirnames):
            full = Path(dirpath) / d
            if d in IGNORED_DIRS or d.endswith(".egg-info"):
                continue
            if full.is_symlink():
                skipped.append(full.relative_to(base).as_posix())
                continue
            kept.append(d)
        dirnames[:] = kept
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(base).as_posix()
            if name.endswith(IGNORED_SUFFIXES):
                continue
            if full.is_symlink() or not full.is_file():
                skipped.append(rel)
                continue
            try:
                rel = normalize_relpath(rel)
            except UnsafePathError:
                skipped.append(rel)
                continue
            data = full.read_bytes()
            total += len(data)
            files[rel] = data
            _check_budget(len(files), total, max_files, max_bytes)
    return RepositorySnapshot(files=files, commit_sha=commit_sha, source=str(root), skipped=tuple(skipped))


def snapshot_from_text_files(files: dict[str, str], source: str = "inline") -> RepositorySnapshot:
    out: Files = {}
    for path, content in files.items():
        try:
            out[normalize_relpath(path)] = content.encode("utf-8")
        except UnsafePathError as exc:
            raise SnapshotError(str(exc)) from exc
    _check_budget(len(out), sum(len(v) for v in out.values()), MAX_FILES, MAX_BYTES)
    return RepositorySnapshot(files=out, source=source)


# ---------------------------------------------------------------------------------------- tarballs


def files_to_tar(files: Files, *, uid: int = 0, gid: int = 0, executable: frozenset[str] = frozenset()) -> bytes:
    """Deterministic tar archive (sorted members, zero mtime, fixed owner) of a workspace."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        made_dirs: set[str] = set()
        for path in sorted(files):
            parts = path.split("/")
            for depth in range(1, len(parts)):
                directory = "/".join(parts[:depth])
                if directory not in made_dirs:
                    made_dirs.add(directory)
                    info = tarfile.TarInfo(directory)
                    info.type, info.mode, info.uid, info.gid, info.mtime = tarfile.DIRTYPE, 0o755, uid, gid, 0
                    tar.addfile(info)
            info = tarfile.TarInfo(path)
            info.size, info.uid, info.gid, info.mtime = len(files[path]), uid, gid, 0
            info.mode = 0o755 if path in executable else 0o644
            tar.addfile(info, io.BytesIO(files[path]))
    return buffer.getvalue()


def tar_to_files(data: bytes, *, max_files: int = MAX_FILES, max_bytes: int = MAX_BYTES) -> Files:
    """Parse an untrusted tar archive *in memory* into a workspace mapping.

    Nothing is ever extracted to the host filesystem. Only regular files and directories are accepted:
    symlinks, hard links, devices and FIFOs are rejected outright (they are the classic way to make an
    extraction write outside its target), as are absolute paths, ``..`` and ``.git`` components.
    """
    files: Files = {}
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            for member in tar:
                name = member.name
                if member.isdir():
                    if name.strip("./"):
                        normalize_relpath(name.rstrip("/"))
                    continue
                if not member.isreg():
                    raise SnapshotError(f"archive member {name!r} is not a regular file (links and devices are rejected)")
                rel = normalize_relpath(name)
                total += member.size
                _check_budget(len(files) + 1, total, max_files, max_bytes)
                handle = tar.extractfile(member)
                if handle is None:
                    raise SnapshotError(f"cannot read archive member {name!r}")
                files[rel] = handle.read()
    except UnsafePathError as exc:
        raise SnapshotError(f"unsafe path in archive: {exc}") from exc
    except tarfile.TarError as exc:
        raise SnapshotError(f"invalid tar archive: {exc}") from exc
    return files


# ------------------------------------------------------------------------------------------- git


def _git_env() -> dict[str, str]:
    """Minimal environment for ``git``: transport settings only, no credentials helpers, no prompts."""
    keep = ("PATH", "HOME", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy", "GIT_SSL_CAINFO", "SSL_CERT_FILE")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1", "LC_ALL": "C"})
    return env


def clone_at_commit(url: str, commit: str, *, timeout_s: float = 300.0, git_bin: str = "git") -> RepositorySnapshot:
    """Fetch ``url`` at the pinned ``commit`` and snapshot it.

    Requires network access to the remote (and ``git`` on the host), so it is not exercised by the
    offline demo; the unit tests cover it against a local ``file://`` repository only. ``git`` is trusted
    host tooling and the fetched content is never executed here: hooks are disabled by using an empty
    template directory, symlinks are not materialized (``core.symlinks=false``) and the checkout lives in
    a temporary directory that is removed before returning.
    """
    if not _COMMIT_RE.match(commit or ""):
        raise SnapshotError("a pinned commit (7-64 hex characters) is required for git repositories")
    if not _URL_RE.match(url or "") or url.startswith("-"):
        raise SnapshotError("repository URL must start with https://, ssh://, git@ or file://")
    if shutil.which(git_bin) is None:
        raise SnapshotError("git is not installed on this host; cannot clone repositories")
    workdir = Path(tempfile.mkdtemp(prefix="evalbench-clone-"))
    env = _git_env()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [git_bin, "-c", "core.symlinks=false", "-c", "core.hooksPath=/dev/null", *args],
            cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout_s, check=False,
        )  # fmt: skip

    try:
        steps = [("init", "--quiet", "--template="), ("remote", "add", "origin", url)]
        for step in steps:
            done = git(*step)
            if done.returncode != 0:
                raise SnapshotError(f"git {step[0]} failed: {done.stderr.strip()[:500]}")
        fetched = git("fetch", "--quiet", "--depth", "1", "origin", commit)
        if fetched.returncode != 0:
            # servers that refuse fetching arbitrary SHAs: fall back to a full fetch
            fetched = git("fetch", "--quiet", "origin")
            if fetched.returncode != 0:
                raise SnapshotError(f"git fetch failed (network access to the remote is required): {fetched.stderr.strip()[:500]}")
        checkout = git("checkout", "--quiet", "--detach", commit)
        if checkout.returncode != 0:
            raise SnapshotError(f"commit {commit} not found in {url}: {checkout.stderr.strip()[:300]}")
        head = git("rev-parse", "HEAD").stdout.strip()
        if not head.lower().startswith(commit.lower()):
            raise SnapshotError(f"checked out {head}, which does not match the pinned commit {commit}")
        snap = snapshot_directory(workdir, commit_sha=head)
        return RepositorySnapshot(files=snap.files, commit_sha=head, source=url, skipped=snap.skipped)
    except subprocess.TimeoutExpired as exc:
        raise SnapshotError(f"git timed out after {timeout_s}s") from exc
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
