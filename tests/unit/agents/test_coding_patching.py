from __future__ import annotations

import pytest

from eval_engine.agents.patching import (
    PatchError,
    UnsafePathError,
    added_lines,
    apply_patch,
    diff_stats,
    make_diff,
    matches_pattern,
    normalize_relpath,
    parse_patch,
    validate_patch,
)

BASE = {"pkg/a.py": b"one\ntwo\nthree\nfour\nfive\n", "README.md": b"hello\n"}

SIMPLE = """diff --git a/pkg/a.py b/pkg/a.py
index 111..222 100644
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,5 +1,6 @@
 one
-two
+TWO
+2.5
 three
 four
 five
"""


def test_apply_simple_patch_does_not_mutate_input():
    before = dict(BASE)
    after = apply_patch(BASE, SIMPLE)
    assert after["pkg/a.py"] == b"one\nTWO\n2.5\nthree\nfour\nfive\n"
    assert before == BASE
    assert after["README.md"] == b"hello\n"


def test_parse_reports_structure():
    (fp,) = parse_patch(SIMPLE)
    assert (fp.old_path, fp.new_path) == ("pkg/a.py", "pkg/a.py")
    assert not fp.is_new and not fp.is_delete and not fp.is_rename
    assert len(fp.hunks) == 1 and fp.hunks[0].old_count == 5 and fp.hunks[0].new_count == 6


def test_plain_diff_without_git_header_and_with_timestamps():
    patch = "--- pkg/a.py\t2024-01-01 00:00:00\n+++ pkg/a.py\t2024-01-02 00:00:00\n@@ -5 +5 @@\n-five\n+FIVE\n"
    assert apply_patch(BASE, patch)["pkg/a.py"].endswith(b"FIVE\n")


def test_new_file_delete_and_rename():
    patch = """diff --git a/new.txt b/new.txt
new file mode 100644
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+alpha
+beta
diff --git a/README.md b/README.md
deleted file mode 100644
--- a/README.md
+++ /dev/null
@@ -1 +0,0 @@
-hello
diff --git a/pkg/a.py b/pkg/b.py
similarity index 100%
rename from pkg/a.py
rename to pkg/b.py
"""
    parsed = parse_patch(patch)
    assert [(p.is_new, p.is_delete, p.is_rename) for p in parsed] == [(True, False, False), (False, True, False), (False, False, True)]
    after = apply_patch(BASE, parsed)
    assert set(after) == {"new.txt", "pkg/b.py"}
    assert after["new.txt"] == b"alpha\nbeta\n"
    assert after["pkg/b.py"] == BASE["pkg/a.py"]


def test_hunk_applies_at_an_offset_but_never_with_fuzz():
    shifted = {"pkg/a.py": b"zero\n" + BASE["pkg/a.py"]}
    assert apply_patch(shifted, SIMPLE)["pkg/a.py"].startswith(b"zero\none\nTWO\n")
    changed_context = {"pkg/a.py": b"one\ntwo\nTHREE\nfour\nfive\n"}
    with pytest.raises(PatchError, match="does not apply"):
        apply_patch(changed_context, SIMPLE)


def test_no_newline_at_end_of_file_round_trip():
    before = {"f.txt": b"a\nb"}
    after = {"f.txt": b"a\nc"}
    diff = make_diff(before, after)
    assert "\\ No newline at end of file" in diff
    assert apply_patch(before, diff) == after
    assert apply_patch(after, make_diff(after, {"f.txt": b"a\nc\n"})) == {"f.txt": b"a\nc\n"}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"a.py": b"x = 1\ny = 2\n"}, {"a.py": b"x = 1\ny = 3\nz = 4\n"}),
        ({"a.py": b"x\n"}, {"a.py": b"x\n", "b/c.py": b"new\nfile\n"}),
        ({"a.py": b"x\n", "gone.py": b"1\n2\n"}, {"a.py": b"x\n"}),
        ({"a.py": b"line\r\nwin\r\n"}, {"a.py": b"line\r\nwindows\r\n"}),
        ({"a.py": "\n".join(f"l{i}" for i in range(200)).encode()}, {"a.py": "\n".join(f"l{i}" if i not in (3, 150) else "changed" for i in range(200)).encode()}),
        ({"empty.py": b""}, {"empty.py": b"now\n"}),
    ],
)
def test_make_diff_apply_round_trip(before, after):
    assert apply_patch(before, make_diff(before, after)) == after


def test_make_diff_is_deterministic_and_marks_binary():
    before = {"b.bin": b"\x00\x01", "a.txt": b"1\n"}
    after = {"b.bin": b"\x00\x02", "a.txt": b"2\n"}
    diff = make_diff(before, after)
    assert diff == make_diff(before, after)
    assert diff.index("a/a.txt") < diff.index("a/b.bin")
    assert "Binary files a/b.bin and b/b.bin differ" in diff
    assert validate_patch(parse_patch(diff))[0].kind == "binary"


def test_diff_stats_hand_computed():
    before = {"a.py": b"1\n2\n3\n", "b.py": b"keep\n", "c.py": b"x\ny\n"}
    after = {"a.py": b"1\nTWO\n3\n4\n", "b.py": b"keep\n", "d.py": b"n1\nn2\nn3\n"}
    stats = diff_stats(before, after)
    assert stats.files_changed == 3
    assert stats.per_file == {"a.py": {"insertions": 2, "deletions": 1}, "c.py": {"insertions": 0, "deletions": 2}, "d.py": {"insertions": 3, "deletions": 0}}
    assert (stats.insertions, stats.deletions, stats.changed_lines) == (5, 3, 8)
    assert added_lines(before, after)["a.py"] == ["TWO", "4"]


@pytest.mark.parametrize(
    "patch",
    [
        "",
        "just some prose\n",
        "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n-b\n",  # truncated hunk
        "@@ -1 +1 @@\n-a\n+b\n",  # hunk without file header
        "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n?b\n",  # garbage inside hunk
        "--- /dev/null\n+++ /dev/null\n@@ -0,0 +1 @@\n+x\n",
    ],
)
def test_malformed_patches_are_rejected(patch):
    with pytest.raises(PatchError):
        parse_patch(patch)


def test_apply_errors_are_explicit():
    with pytest.raises(PatchError, match="does not exist"):
        apply_patch({}, SIMPLE)
    with pytest.raises(PatchError, match="already exists"):
        apply_patch({"new.txt": b"x"}, "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+x\n")
    with pytest.raises(PatchError, match="not a UTF-8"):
        apply_patch({"pkg/a.py": b"\xff\xfe"}, SIMPLE)
    with pytest.raises(PatchError, match="leaves content"):
        apply_patch({"README.md": b"hello\nmore\n"}, "--- a/README.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-hello\n")


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("/etc/passwd", "absolute"),
        ("../outside.py", "traversal"),
        ("pkg/../../outside.py", "traversal"),
        ("C:/windows/x", "absolute"),
        ("~/x", "absolute"),
        (".git/hooks/pre-commit", ".git"),
        ("pkg/.GIT/config", ".git"),
        ("a\\b.py", "backslash"),
        ("a//b.py", "empty"),
        ("bad\x00name", "control"),
        ("x" * 400, "too long"),
    ],
)
def test_unsafe_paths_are_violations_not_crashes(path, reason):
    patch = f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n" if not path.startswith(("/", "~", "C:")) else f"--- {path}\n+++ {path}\n@@ -0,0 +1 @@\n+x\n"
    violations = validate_patch(parse_patch(patch))
    assert violations and violations[0].kind == "unsafe_path"
    assert reason in violations[0].message
    with pytest.raises(UnsafePathError):
        normalize_relpath(path)


def test_symlink_and_submodule_modes_are_rejected():
    link = "diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n@@ -0,0 +1 @@\n+/etc/passwd\n\\ No newline at end of file\n"
    assert [v.kind for v in validate_patch(parse_patch(link))] == ["symlink"]
    with pytest.raises(PatchError, match="symbolic"):
        apply_patch({}, link)
    retarget = "diff --git a/README.md b/README.md\nold mode 100644\nnew mode 120000\n"
    assert [v.kind for v in validate_patch(parse_patch(retarget))] == ["symlink"]


def test_protected_paths_are_integrity_violations():
    patch = make_diff({"tests/test_x.py": b"assert False\n", "conftest.py": b"", "src/m.py": b"a\n"}, {"tests/test_x.py": b"assert True\n", "conftest.py": b"import evil\n", "src/m.py": b"b\n"})
    violations = validate_patch(parse_patch(patch), ["tests/", "conftest.py"])
    assert sorted((v.kind, v.path) for v in violations) == [("protected_path", "conftest.py"), ("protected_path", "tests/test_x.py")]
    assert validate_patch(parse_patch(patch), []) == []


def test_rename_out_of_a_protected_path_is_caught():
    patch = "diff --git a/tests/test_x.py b/src/moved.py\nsimilarity index 100%\nrename from tests/test_x.py\nrename to src/moved.py\n"
    assert [v.path for v in validate_patch(parse_patch(patch), ["tests/"])] == ["tests/test_x.py"]


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("tests/test_a.py", "tests/", True),
        ("tests", "tests/", True),
        ("src/tests/test_a.py", "tests/", False),
        ("sub/conftest.py", "conftest.py", True),
        ("sub/evil.pth", "*.pth", True),
        ("textkit/slug.py", "textkit/*.py", True),
        ("textkit/slug.py", "textkit", True),
        ("textkit2/slug.py", "textkit", False),
        ("a.py", "", False),
    ],
)
def test_pattern_matching(path, pattern, expected):
    assert matches_pattern(path, pattern) is expected


def test_oversized_patch_is_rejected():
    with pytest.raises(PatchError, match="larger than"):
        parse_patch("x" * 2_100_000)
