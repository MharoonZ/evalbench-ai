"""Unified-diff parsing, validation, application and generation — in pure Python.

Patches come from models and are therefore untrusted input. Nothing here shells out to ``git`` or
``patch``: a patch is parsed into a structure, *validated* (path safety, protected paths, no symlinks or
binary blobs) and only then applied to an in-memory ``{relative path: bytes}`` workspace. Because the
workspace is a dict and not a directory there is no filesystem to escape from; the path checks exist so
that a hostile patch is recorded as a violation instead of silently creating odd file names that would
later be materialized inside the sandbox.
"""

from __future__ import annotations

import difflib
import fnmatch
import posixpath
import re
from typing import Literal

from pydantic import BaseModel, Field

Files = dict[str, bytes]

MAX_PATCH_BYTES = 2_000_000
MAX_PATH_LENGTH = 300
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SYMLINK_MODES = {"120000", "160000"}  # symlink, gitlink (submodule)
NO_NEWLINE = "\\ No newline at end of file"


class PatchError(ValueError):
    """The patch is malformed or does not apply to the workspace."""


class UnsafePathError(ValueError):
    """A path is absolute, escapes the workspace or targets VCS metadata."""


class Hunk(BaseModel):
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    # (tag, text) where tag is " ", "+" or "-" and text keeps its own line terminator ("" terminator = no
    # newline at end of file).
    lines: list[tuple[str, str]] = Field(default_factory=list)


class FilePatch(BaseModel):
    old_path: str | None = None  # None = file is created
    new_path: str | None = None  # None = file is deleted
    hunks: list[Hunk] = Field(default_factory=list)
    is_binary: bool = False
    modes: list[str] = Field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.old_path is None

    @property
    def is_delete(self) -> bool:
        return self.new_path is None

    @property
    def is_rename(self) -> bool:
        return self.old_path is not None and self.new_path is not None and self.old_path != self.new_path

    @property
    def paths(self) -> list[str]:
        return [p for p in dict.fromkeys([self.old_path, self.new_path]) if p is not None]


class PatchViolation(BaseModel):
    kind: Literal["unsafe_path", "symlink", "binary", "protected_path"]
    path: str
    message: str


class DiffStats(BaseModel):
    files_changed: int = 0
    insertions: int = 0
    deletions: int = 0
    per_file: dict[str, dict[str, int]] = Field(default_factory=dict)

    @property
    def changed_lines(self) -> int:
        return self.insertions + self.deletions


# ------------------------------------------------------------------------------------------- paths


def path_problem(path: str) -> str | None:
    """Return why ``path`` is unsafe as a workspace-relative path, or ``None`` if it is fine."""
    if not path or not path.strip():
        return "empty path"
    if len(path) > MAX_PATH_LENGTH:
        return "path is too long"
    if "\x00" in path or any(ord(c) < 32 for c in path):
        return "path contains control characters"
    if "\\" in path:
        return "backslashes are not allowed in paths"
    if path.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", path):
        return "absolute paths are not allowed"
    parts = path.split("/")
    if ".." in parts:
        return "path traversal ('..') is not allowed"
    if any(p.lower() == ".git" for p in parts):
        return "paths inside .git are not allowed"
    if any(p == "" for p in parts[:-1]) or parts[-1] == "":
        return "path has empty components"
    return None


def normalize_relpath(path: str) -> str:
    """Normalize a workspace-relative path or raise :class:`UnsafePathError`."""
    cleaned = path.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    problem = path_problem(cleaned)
    if problem:
        raise UnsafePathError(f"{path!r}: {problem}")
    return posixpath.normpath(cleaned)


def matches_pattern(path: str, pattern: str) -> bool:
    """Protected-path / scope matching.

    ``dir/`` matches everything below the directory; a pattern without a slash is matched against the
    base name as well (``conftest.py`` protects every ``conftest.py``); anything else is a glob on the
    full path, and a plain directory name also matches its contents.
    """
    pattern = pattern.strip()
    if not pattern:
        return False
    if pattern.endswith("/"):
        return path.startswith(pattern) or path + "/" == pattern
    if "/" not in pattern and fnmatch.fnmatchcase(posixpath.basename(path), pattern):
        return True
    return fnmatch.fnmatchcase(path, pattern) or path.startswith(pattern + "/")


def matches_any(path: str, patterns: list[str]) -> bool:
    return any(matches_pattern(path, p) for p in patterns)


# ----------------------------------------------------------------------------------------- parsing


def _clean_header_path(raw: str) -> str:
    raw = raw.rstrip("\n").rstrip("\r")
    if "\t" in raw:  # "path<TAB>timestamp"
        raw = raw.split("\t", 1)[0]
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]
    return raw


def _strip_prefix(path: str, prefix: str, strip: bool) -> str:
    return path[len(prefix) :] if strip and path.startswith(prefix) else path


def parse_patch(text: str) -> list[FilePatch]:
    """Parse a unified diff (``git diff`` or plain ``diff -u``). Raises :class:`PatchError` if malformed."""
    if len(text.encode("utf-8", errors="replace")) > MAX_PATCH_BYTES:
        raise PatchError(f"patch is larger than {MAX_PATCH_BYTES} bytes")
    if not text.strip():
        raise PatchError("patch is empty")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    patches: list[FilePatch] = []
    current: FilePatch | None = None
    git_style = False
    git_paths: tuple[str, str] | None = None
    saw_minus = created = deleted = False
    i = 0

    def finish() -> None:
        nonlocal current
        if current is None:
            return
        if not saw_minus:
            # pure rename / mode change / empty new or deleted file: there were no ---/+++ lines
            if git_paths is None or not all(git_paths):
                raise PatchError("file header without usable paths")
            current.old_path = None if created else git_paths[0]
            current.new_path = None if deleted else git_paths[1]
        patches.append(current)
        current = None

    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            finish()
            current = FilePatch()
            git_style, saw_minus, created, deleted = True, False, False, False
            m = re.match(r'^"?a/(.+?)"? "?b/(.+?)"?$', line[len("diff --git ") :])
            git_paths = (m.group(1), m.group(2)) if m else None
            if m and m.group(1) != m.group(2) and " b/" in m.group(1):
                git_paths = None  # ambiguous split; rely on ---/+++ or rename headers
            i += 1
            continue
        if current is not None and git_style and not saw_minus and not line.startswith(("--- ", "@@")):
            if line.startswith(("old mode ", "new mode ", "new file mode ", "deleted file mode ")):
                current.modes.append(line.rsplit(" ", 1)[-1].strip())
                created = created or line.startswith("new file mode ")
                deleted = deleted or line.startswith("deleted file mode ")
            elif line.startswith("rename from "):
                git_paths = (_clean_header_path(line[len("rename from ") :]), git_paths[1] if git_paths else "")
            elif line.startswith("rename to "):
                git_paths = (git_paths[0] if git_paths else "", _clean_header_path(line[len("rename to ") :]))
            elif line.startswith(("Binary files ", "GIT binary patch")):
                current.is_binary = True
            elif line.startswith(("copy from ", "copy to ")):
                raise PatchError("copy headers are not supported")
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if current is None or saw_minus:
                finish()
                current = FilePatch()
                git_style, git_paths, created, deleted = False, None, False, False
            saw_minus = True
            old_raw, new_raw = _clean_header_path(line[4:]), _clean_header_path(lines[i + 1][4:])
            strip = git_style or (
                (old_raw.startswith("a/") or old_raw == "/dev/null") and (new_raw.startswith("b/") or new_raw == "/dev/null")
            )
            current.old_path = None if (created or old_raw == "/dev/null") else _strip_prefix(old_raw, "a/", strip)
            current.new_path = None if (deleted or new_raw == "/dev/null") else _strip_prefix(new_raw, "b/", strip)
            if current.old_path is None and current.new_path is None:
                raise PatchError("a file cannot be both created and deleted")
            i += 2
            continue
        m = _HUNK_RE.match(line)
        if m:
            if current is None or not saw_minus:
                raise PatchError(f"hunk without a file header at line {i + 1}")
            hunk = Hunk(
                old_start=int(m.group(1)),
                old_count=int(m.group(2)) if m.group(2) is not None else 1,
                new_start=int(m.group(3)),
                new_count=int(m.group(4)) if m.group(4) is not None else 1,
            )
            i += 1
            old_seen = new_seen = 0
            while i < len(lines) and (old_seen < hunk.old_count or new_seen < hunk.new_count):
                body = lines[i]
                if body.startswith(NO_NEWLINE[:2]):
                    _drop_last_newline(hunk, i)
                    i += 1
                    continue
                tag, content = (body[0], body[1:]) if body else (" ", "")
                if tag not in " +-":
                    raise PatchError(f"unexpected line inside hunk at line {i + 1}: {body[:60]!r}")
                hunk.lines.append((tag, content + "\n"))
                old_seen += tag in " -"
                new_seen += tag in " +"
                i += 1
            if i < len(lines) and lines[i].startswith(NO_NEWLINE[:2]):
                _drop_last_newline(hunk, i)
                i += 1
            if old_seen != hunk.old_count or new_seen != hunk.new_count:
                raise PatchError("hunk is truncated (line counts do not match its header)")
            current.hunks.append(hunk)
            continue
        if line.startswith(("Binary files ", "GIT binary patch")) and current is not None:
            current.is_binary = True
        i += 1  # prose between files ("index ...", commit messages, blank lines)

    finish()
    if not patches:
        raise PatchError("no file changes found in patch")
    return patches


def _drop_last_newline(hunk: Hunk, lineno: int) -> None:
    if not hunk.lines:
        raise PatchError(f"'No newline' marker without a preceding line at line {lineno + 1}")
    tag, content = hunk.lines[-1]
    hunk.lines[-1] = (tag, content.removesuffix("\n"))


# -------------------------------------------------------------------------------------- validation


def validate_patch(patches: list[FilePatch], protected_paths: list[str] | None = None) -> list[PatchViolation]:
    """Check a parsed patch *before* it is applied. An empty list means it is safe to apply.

    ``protected_path`` violations are test-integrity violations (the candidate tried to edit tests or
    harness files); the other kinds are structurally unsafe patches. Both are outcomes to record.
    """
    protected = protected_paths or []
    out: list[PatchViolation] = []
    for fp in patches:
        label = fp.new_path or fp.old_path or "?"
        if any(mode in _SYMLINK_MODES for mode in fp.modes):
            out.append(PatchViolation(kind="symlink", path=label, message="symbolic links and submodules are not allowed"))
        if fp.is_binary:
            out.append(PatchViolation(kind="binary", path=label, message="binary patches are not allowed"))
        for path in fp.paths:
            problem = path_problem(path)
            if problem:
                out.append(PatchViolation(kind="unsafe_path", path=path, message=problem))
                continue
            normalized = posixpath.normpath(path)
            if matches_any(normalized, protected):
                out.append(
                    PatchViolation(kind="protected_path", path=normalized, message="protected path (tests / harness) may not be modified")
                )
    return out


def touched_paths(patches: list[FilePatch]) -> list[str]:
    return sorted({p for fp in patches for p in fp.paths})


# ------------------------------------------------------------------------------------- application


def _split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only (keeping terminators) so ``\\r``, form feeds etc. stay inside their line."""
    if not text:
        return []
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _apply_hunks(path: str, original: list[str], hunks: list[Hunk]) -> list[str]:
    result = list(original)
    offset = 0
    for number, hunk in enumerate(hunks, start=1):
        old_block = [text for tag, text in hunk.lines if tag in " -"]
        new_block = [text for tag, text in hunk.lines if tag in " +"]
        expected = (hunk.old_start - 1 if hunk.old_count else hunk.old_start) + offset
        position = _locate(result, old_block, expected)
        if position is None:
            raise PatchError(f"hunk #{number} does not apply to {path} (context mismatch)")
        result[position : position + len(old_block)] = new_block
        offset = position - (hunk.old_start - 1 if hunk.old_count else hunk.old_start) + len(new_block) - len(old_block)
    return result


def _locate(lines: list[str], block: list[str], expected: int) -> int | None:
    """Find ``block`` at ``expected`` or at the nearest offset (like ``patch``, but with zero fuzz)."""
    n = len(block)

    def at(pos: int) -> bool:
        return 0 <= pos <= len(lines) - n and lines[pos : pos + n] == block

    expected = max(0, min(expected, len(lines)))
    if at(expected):
        return expected
    if n == 0:
        return None
    for delta in range(1, len(lines) + 1):
        for pos in (expected - delta, expected + delta):
            if at(pos):
                return pos
    return None


def apply_patch(files: Files, patch: str | list[FilePatch]) -> Files:
    """Apply ``patch`` to a *copy* of ``files`` and return it. The input mapping is never mutated.

    Raises :class:`PatchError` when the patch is malformed or does not apply, and
    :class:`UnsafePathError` for unsafe paths (callers normally run :func:`validate_patch` first so that
    these are reported as violations rather than exceptions).
    """
    parsed = parse_patch(patch) if isinstance(patch, str) else patch
    out = dict(files)
    for fp in parsed:
        if fp.is_binary:
            raise PatchError(f"binary patch for {fp.new_path or fp.old_path} is not supported")
        if any(mode in _SYMLINK_MODES for mode in fp.modes):
            raise PatchError("symbolic links are not supported")
        old = normalize_relpath(fp.old_path) if fp.old_path is not None else None
        new = normalize_relpath(fp.new_path) if fp.new_path is not None else None
        if old is None:
            assert new is not None
            if new in out:
                raise PatchError(f"cannot create {new}: file already exists")
            original: list[str] = []
        else:
            if old not in out:
                raise PatchError(f"cannot patch {old}: file does not exist")
            try:
                original = _split_lines(out[old].decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise PatchError(f"cannot patch {old}: not a UTF-8 text file") from exc
        updated = _apply_hunks(new or old or "?", original, fp.hunks)
        if new is None:
            assert old is not None
            if updated:
                raise PatchError(f"deletion of {old} leaves content behind (hunks do not cover the file)")
            del out[old]
            continue
        if old is not None and old != new:
            if new in out:
                raise PatchError(f"cannot rename to {new}: file already exists")
            del out[old]
        out[new] = "".join(updated).encode("utf-8")
    return out


# -------------------------------------------------------------------------------------- generation


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def changed_paths(before: Files, after: Files) -> list[str]:
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


def make_diff(before: Files, after: Files, context: int = 3) -> str:
    """Git-style unified diff between two workspaces (deterministic; paths sorted)."""
    chunks: list[str] = []
    for path in changed_paths(before, after):
        a, b = before.get(path), after.get(path)
        chunks.append(f"diff --git a/{path} b/{path}\n")
        if a is None:
            chunks.append("new file mode 100644\n")
        elif b is None:
            chunks.append("deleted file mode 100644\n")
        if not _is_text(a or b"") or not _is_text(b or b""):
            chunks.append(f"Binary files {'a/' + path if a is not None else '/dev/null'} and {'b/' + path if b is not None else '/dev/null'} differ\n")
            continue
        a_lines = _split_lines((a or b"").decode("utf-8"))
        b_lines = _split_lines((b or b"").decode("utf-8"))
        body = list(
            difflib.unified_diff(
                a_lines,
                b_lines,
                fromfile=f"a/{path}" if a is not None else "/dev/null",
                tofile=f"b/{path}" if b is not None else "/dev/null",
                n=context,
                lineterm="\n",
            )
        )
        for line in body:
            if line.endswith("\n"):
                chunks.append(line)
            else:
                chunks.append(f"{line}\n{NO_NEWLINE}\n")
    return "".join(chunks)


def diff_stats(before: Files, after: Files) -> DiffStats:
    """Insertions/deletions per file, counted on a zero-context line diff (binary files count as 0/0)."""
    stats = DiffStats()
    for path in changed_paths(before, after):
        a, b = before.get(path) or b"", after.get(path) or b""
        ins = dele = 0
        if _is_text(a) and _is_text(b):
            matcher = difflib.SequenceMatcher(a=_split_lines(a.decode("utf-8")), b=_split_lines(b.decode("utf-8")), autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag in ("replace", "delete"):
                    dele += i2 - i1
                if tag in ("replace", "insert"):
                    ins += j2 - j1
        stats.per_file[path] = {"insertions": ins, "deletions": dele}
        stats.insertions += ins
        stats.deletions += dele
    stats.files_changed = len(stats.per_file)
    return stats


def added_lines(before: Files, after: Files) -> dict[str, list[str]]:
    """Lines present after but not before, per changed text file (used by pattern constraints)."""
    out: dict[str, list[str]] = {}
    for path in changed_paths(before, after):
        a, b = before.get(path) or b"", after.get(path)
        if b is None or not _is_text(a) or not _is_text(b):
            continue
        matcher = difflib.SequenceMatcher(a=_split_lines(a.decode("utf-8")), b=_split_lines(b.decode("utf-8")), autojunk=False)
        new_lines = _split_lines(b.decode("utf-8"))
        added: list[str] = []
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "insert"):
                added.extend(line.rstrip("\n") for line in new_lines[j1:j2])
        out[path] = added
    return out
