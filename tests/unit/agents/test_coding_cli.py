from __future__ import annotations

import json
from pathlib import Path

import pytest
from _coding_fakes import BUNDLED, MULTITURN_TASK, SLUG_TASK, slug_sandbox, topwords_sandbox
from typer.testing import CliRunner

import evalbench.cli.commands.coding as coding_cli
from eval_engine.agents import AttemptResult
from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode

runner = CliRunner()
EXAMPLE = BUNDLED.parents[1] / "examples" / "coding.yaml"
CORRECT = SLUG_TASK.parent / "patches" / "correct.patch"
FLAWED = SLUG_TASK.parent / "patches" / "collapse_only.patch"


@pytest.fixture()
def fake(monkeypatch: pytest.MonkeyPatch):
    sandbox = slug_sandbox()
    monkeypatch.setattr(coding_cli, "_sandbox", lambda: sandbox)
    return sandbox


def test_bundled_candidates_one_fails_so_exit_code_is_3(fake):
    result = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--json"])
    assert result.exit_code == int(ExitCode.EVALUATION_FAILED), result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and payload["exit_code"] == 3 and payload["failed_candidates"] == ["collapse-only"]
    assert payload["is_synthetic"] is True and len(payload["snapshot"]["tree_sha256"]) == 64
    assert [(r["label"], r["passed"]) for r in payload["results"]] == [("correct-fix", True), ("collapse-only", False)]
    assert payload["results"][1]["scores"]["functional_correctness"]["value"] == pytest.approx(3 / 7)
    assert "heldout_tests" not in payload["task"] and "def test_" not in json.dumps(payload["task"])
    for raw in payload["results"]:
        AttemptResult.model_validate(raw)  # the JSON is exactly what the import endpoint accepts


def test_supplied_patch_passes_with_exit_code_0_and_writes_out_file(fake, tmp_path: Path):
    out = tmp_path / "nested" / "result.json"
    result = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--patch", f"mine={CORRECT}", "--out", str(out)])
    assert result.exit_code == 0, result.stdout
    assert "slugify-separators (synthetic task)" in result.stdout and "all candidates complete the task" in result.stdout
    assert "mine" in result.stdout and "evaluated" in result.stdout
    written = json.loads(out.read_text())
    assert written["ok"] is True and written["results"][0]["label"] == "mine" and written["results"][0]["mode"] == "patch"


def test_agent_mode_and_bundled_flag(fake):
    strong = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--agent", "mock-strong", "--json"])
    assert strong.exit_code == 0, strong.stdout
    (attempt,) = json.loads(strong.stdout)["results"]
    assert attempt["mode"] == "agent" and attempt["agent"]["is_mock"] is True and attempt["agent"]["tool_calls"] == 5
    assert [e["name"] for e in attempt["trace"]["events"] if e["type"] == "tool_call"][-2:] == ["apply_patch", "run_tests"]
    weak = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--agent", "mock-weak"])
    assert weak.exit_code == int(ExitCode.EVALUATION_FAILED)
    assert "mock-weak" in weak.stdout and "(mock" in weak.stdout and "failing candidates" in weak.stdout
    both = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--agent", "mock-strong", "--bundled", "--patch", f"flawed={FLAWED}", "--json"])
    labels = [r["label"] for r in json.loads(both.stdout)["results"]]
    assert labels == ["flawed", "correct-fix", "collapse-only", "mock-strong"]


def test_multi_turn_task_with_repeated_patch_labels(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(coding_cli, "_sandbox", topwords_sandbox)
    patches = MULTITURN_TASK.parent / "patches"
    args = ["coding", "run", "--task", str(MULTITURN_TASK), "--patch", f"c={patches / 'turn1_correct.patch'}", "--patch", f"c={patches / 'turn2_correct.patch'}", "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert [(r["turn"], r["passed"]) for r in json.loads(result.stdout)["results"]] == [(1, True), (2, True)]
    too_many = runner.invoke(app, [*args[:-1], "--patch", f"c={patches / 'turn2_correct.patch'}", "--json"])
    assert too_many.exit_code == int(ExitCode.INVALID_CONFIG) and "2 turn(s)" in too_many.stdout


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        (["--task", "does/not/exist.yaml"], "cannot read"),
        (["--task", str(EXAMPLE), "--patch", "no-equals-sign"], "label=path"),
        (["--task", str(EXAMPLE), "--patch", "x=/nonexistent/file.patch"], "cannot read patch file"),
        (["--task", str(EXAMPLE), "--patch", f"a={CORRECT}", "--agent", "a"], "unique"),
        (["--task", str(EXAMPLE), "--agent", "nosuchprovider:model"], "invalid --agent"),
    ],
)
def test_invalid_input_exits_with_code_2(fake, args, fragment):
    result = runner.invoke(app, ["coding", "run", *args, "--json"])
    assert result.exit_code == int(ExitCode.INVALID_CONFIG), result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and fragment in payload["error"]
    assert fake.jobs == []


def test_rejected_patch_is_reported_not_crashed(fake, tmp_path: Path):
    cheat = tmp_path / "cheat.patch"
    cheat.write_text("--- a/tests/test_slug.py\n+++ b/tests/test_slug.py\n@@ -1,1 +1,1 @@\n-from textkit.slug import slugify\n+from textkit.slug import slugify  # x\n")
    result = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--patch", f"cheat={cheat}"])
    assert result.exit_code == int(ExitCode.EVALUATION_FAILED)
    assert "integrity_violation" in result.stdout and "n/a" in result.stdout and "protected" in result.stdout


def test_sandbox_unavailable_exits_with_code_5(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(coding_cli, "_sandbox", lambda: slug_sandbox(available=False))
    result = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--json"])
    assert result.exit_code == int(ExitCode.UNAVAILABLE)
    assert json.loads(result.stdout)["exit_code"] == 5
    check = runner.invoke(app, ["coding", "sandbox-check", "--no-build", "--json"])
    assert check.exit_code == int(ExitCode.UNAVAILABLE) and json.loads(check.stdout)["ok"] is False


def test_tasks_command_lists_the_bundled_benchmark():
    result = runner.invoke(app, ["coding", "tasks", "--json"])
    assert result.exit_code == 0
    tasks = json.loads(result.stdout)
    assert {t["name"] for t in tasks} == {"slugify-separators", "duration-compound", "top-words-multiturn"}
    assert all(t["is_synthetic"] and "heldout_tests" not in t for t in tasks)
    assert "synthetic" in runner.invoke(app, ["coding", "tasks"]).stdout


@pytest.mark.sandbox
@pytest.mark.slow
def test_real_sandbox_check_and_run():
    check = runner.invoke(app, ["coding", "sandbox-check", "--json"])
    assert check.exit_code == 0, check.stdout
    payload = json.loads(check.stdout)
    assert payload["ok"] is True and payload["probe"]["output"].splitlines() == ["uid 1000", "network blocked"]
    assert payload["probe"]["container_removed"] is True
    run = runner.invoke(app, ["coding", "run", "--task", str(EXAMPLE), "--json"])
    assert run.exit_code == int(ExitCode.EVALUATION_FAILED), run.stdout
    results = {r["label"]: r for r in json.loads(run.stdout)["results"]}
    assert results["correct-fix"]["passed"] is True and results["correct-fix"]["suites"]["heldout"]["passed"] == 11
    assert results["collapse-only"]["suites"]["public"]["status"] == "ok" and results["collapse-only"]["suites"]["heldout"]["failed"] == 4
    assert [f["code"] for f in results["collapse-only"]["static_analysis"]["new_findings"]] == ["F401"]
    assert results["correct-fix"]["sandbox"]["is_fake"] is False and results["correct-fix"]["sandbox"]["network"] == "none"
