# Coding agents: methodology

This document explains what the coding evaluation measures, how, under which assumptions, and how to
reproduce it. For the isolation model see [agent-execution-safety.md](agent-execution-safety.md).

## What is evaluated

A **coding task** (`eval_engine.agents.CodingTaskSpec`) consists of

* a repository at a fixed state — a local directory, inline files, or a git URL pinned to a commit. It is
  read once into an immutable **snapshot** identified by a tree fingerprint;
* a problem statement, the expected behaviour and constraints;
* **public tests**: repository tests the candidate may read and run. They double as the regression suite;
* **held-out tests**: test files that are *not* in the repository, are never shown to a candidate and are
  injected only when scoring;
* **protected paths**: tests and harness files a candidate may not create, edit or delete;
* resource limits, optional extra packages, scoring weights and, for multi-turn tasks, follow-up
  requirements with their own held-out tests.

A **candidate** is either

* a **patch** (unified diff; one per turn for multi-turn tasks), or
* an **agent**: a model driven through a tool-calling loop that edits a copy of the workspace.

Both end in the same place: a final workspace that is evaluated identically.

### Snapshot fingerprint

`tree_sha256` is SHA-256 over, for every file in byte-wise sorted path order,
`<path> NUL <decimal length> NUL <content>`. File modes and timestamps are not included. `.git`, caches
and bytecode are ignored; symlinks are never followed and are listed as skipped. A unit test checks the
value against a hand-computed digest.

## Pipeline

For each candidate and turn:

1. **Validate the patch** (patch mode). The diff is parsed by a pure-Python parser. Structural problems
   (absolute paths, `..`, `.git`, symlink or submodule modes, binary blobs) give outcome
   `patch_rejected`; touching a protected path gives `integrity_violation`; a malformed or non-applying
   diff gives `patch_apply_failed`. None of these is executed and none gets scores.
2. **Apply** it to an independent in-memory copy of the previous turn's workspace (hunks must match
   exactly; they may apply at an offset, never with fuzz).
3. **Verify integrity**: the SHA-256 of every protected file must equal the pristine snapshot's — also
   for workspaces produced by an agent.
4. **Execute in the sandbox**, two fresh containers:
   * `public` job: `ruff check --isolated --output-format json` over the workspace, then the public tests
     with `pytest --junitxml`;
   * `heldout` job: the same workspace with the held-out tests overlaid; only they run.
5. **Parse**: JUnit XML (bounded, DTDs refused) is cross-checked against pytest's exit code — exit 0 needs
   a report without failures, exit 1/2 needs at least one failure or collection error. A mismatch makes
   the suite `inconsistent` and it is not scored.
6. **Baseline**: the unpatched snapshot goes through the same two jobs once (cached per snapshot, task and
   turn). It defines which public tests "passed before" and which lint findings already existed, and it
   shows whether the held-out tests actually fail without a fix (`baseline_heldout`).
7. **Score** (below) and record diff, changed files, diff statistics, logs, sandbox information,
   timings and resource usage.

### Agent mode

`eval_engine.agents.CodingAgent` is a **plain loop** — no LangGraph or other agent framework is used (it
is not installed): send the conversation and tool specs to the `ModelProvider`, execute the returned tool
calls, append the results, repeat until the model answers without a tool call or a budget
(`agent.max_steps` model calls, `agent.max_seconds` wall clock) is exhausted.

| Tool | Effect |
|------|--------|
| `list_files`, `read_file`, `search_files` | read the workspace (`search_files` is a literal substring search; no regex is compiled from model input) |
| `write_file`, `modify_file`, `apply_patch` | edit the workspace copy; protected paths are refused; `apply_patch` is all-or-nothing |
| `run_command` | run one allowlisted argv in a fresh sandbox container on the current workspace |
| `run_tests` | run the public tests (or a subset of them) in the sandbox |

File tools never execute anything; everything that executes goes through the sandbox, and each execution
gets its own container whose filesystem is discarded — only the file tools change the workspace. Paths
are workspace-relative and validated; since the workspace is an in-memory mapping there is no filesystem
to escape to. Every tool invocation becomes a `tool_call` trace event with the tool name, the arguments
(redacted, long strings truncated), the output (redacted, bounded), `ok`/error, start timestamp and
duration; every model call becomes a `model_call` event with token usage and latency.

**Multi-turn.** A follow-up requirement starts from the workspace *and* conversation the previous turn
left behind. Held-out tests are cumulative: turn *k* is scored against the held-out tests of turns 1…*k*,
so breaking earlier behaviour in a follow-up is visible. Diff, scope and constraint checks of a turn refer
to that turn's own change.

**Mock agents.** The offline `mock` provider does not reason about code. For the bundled tasks, a task
file lists `mock_agent_scripts`: tool calls that `mock-strong` / `mock-weak` replay
(`eval_engine/agents/mock_agents.py`, registered with `register_mock_behavior`). They exist to exercise
the pipeline without API keys; their results say nothing about any model and are flagged `is_mock`.

## Scores (`formula_version: coding-v1`)

All scores are in [0, 1], higher is better. A score that could not be measured is `null` with a `reason`
— never 0. Each score carries `details` with the formula's inputs.

| Score | Formula | `null` when |
|-------|---------|-------------|
| `functional_correctness` | `passed_heldout / expected_heldout`. `expected_heldout` = test ids collected for the candidate ∪ ids collected on the baseline, minus tests skipped for the candidate. A suite killed by the time/memory limit counts all expected tests as failed (value 0, with reason) | suite not run, no tests collected, runner error, or report inconsistent with exit code |
| `regression_free` | `1 − regressed / baseline_passed` over public tests; `regressed` = passed on the baseline and do not pass now (failed, errored or no longer collected) | no public test passed on the baseline; no trustworthy public result |
| `task_completion` | 1 if `functional_correctness == 1` and `regression_free` is 1 (or unmeasurable because the baseline has no passing public tests), else 0 | `functional_correctness` is `null` |
| `maintainability` | `0.6 · 1/(1 + new_findings) + 0.4 · min(1, diff_line_budget / changed_lines)`; `new_findings` = multiset difference of lint findings `(path, code, message)` against the baseline; `changed_lines` = insertions + deletions | static analysis unavailable or disabled |
| `scope` | `in_scope_changed_files / changed_files` against `evaluation.expected_files` patterns | task defines no expected scope; nothing changed |
| `instruction_following` | `satisfied / checked` over machine-checkable constraints. "Protected paths not modified" is always one; a task can add `max_changed_files`, `max_changed_lines`, `no_new_files`, `forbidden_paths`, `forbidden_pattern`, `required_pattern` (regexes are matched against added lines). Free-text constraints are listed as not checked | nothing is checkable |
| `resource_efficiency` | `1 − max(wall_time / limits.timeout_s, peak_memory / limits.memory_mb)`, clipped to [0, 1], over the terms that were measured | neither time nor memory was measured |
| `overall` | weighted mean of the non-null components, with the task's weights renormalized over them (`details.weights_used`, `details.missing_components`). Default weights: 0.40 / 0.20 / 0.10 / 0.10 / 0.05 / 0.10 / 0.05 in the order above | `functional_correctness` is `null` |

`passed` is `true` iff `task_completion == 1`, `false` if it is 0, and `null` if unknown.

Outcomes: `evaluated`, `no_changes` (evaluated, but the candidate changed nothing),
`integrity_violation`, `patch_rejected`, `patch_apply_failed`, `agent_error` (provider failure; the
attempt is `FAILED`, never scored), `not_attempted` (an earlier turn produced no workspace).

The formulas are verified in `tests/unit/agents/test_coding_results_scoring.py` against hand-computed
values.

## Assumptions and limitations

* **Tests are the specification.** Functional correctness is only as good as the held-out tests. The
  bundled tasks are small synthetic examples; they demonstrate the mechanics, not model quality.
* **One task is one observation.** A comparison of candidates on a single task has no sampling
  distribution, so no confidence intervals or significance tests are reported, and overall scores within
  0.005 of each other are reported as a tie (resource usage varies slightly between runs). To compare
  models, run many tasks and aggregate `task_completion` with the platform's statistics (`eval_engine.stats`).
* **Maintainability and scope are proxies.** Lint findings and diff size do not measure design quality.
* **Instruction following** only covers constraints that were made machine-checkable.
* **Resource efficiency** includes the test runner's own time and memory and the workspace tmpfs.
* **Adversarial candidates** can attempt to forge results from inside the test process; see the residual
  risks in the safety document. Results from hostile code are advisory.
* **Python/pytest only** for the default commands. `test_commands` can override the argv per suite, but
  result parsing expects pytest's JUnit XML and ruff's JSON.
* **Not exercised offline**: cloning from real git remotes (covered against a local `file://` repository
  only), real model providers in agent mode (covered with the mock provider and a scripted provider),
  alternative OCI runtimes (gVisor / Kata).

## Reproducing

```bash
evalbench coding sandbox-check                           # Docker + image + probe container
evalbench coding run --task examples/coding.yaml         # bundled candidates; exits 3 (one is flawed by design)
evalbench coding run --task examples/coding.yaml --agent mock-strong --agent mock-weak
evalbench coding run --task benchmarks/coding/tasks/top-words-multiturn/task.yaml --json --out result.json
uv run python benchmarks/coding/generate_reference_results.py   # regenerate bundled reference results

uv run pytest tests/unit/agents tests/unit/sandbox tests/security tests/integration/test_coding_api.py
```

Every stored attempt records the task checksum, the snapshot fingerprint, the sandbox image tag and
`docker run` flags, package versions and (agent mode) the model configuration checksum in its `manifest`.
Given the same snapshot, task and patch, test outcomes are deterministic; timings and memory are not.

## API (prefix `/api/v1/coding`)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/sandbox/status` | whether execution is possible; `how_to_enable` if not |
| GET / POST | `/tasks` | list (paged, `project_id`) / create from `{project_id, definition}` |
| POST | `/tasks/load-demo` | load the bundled synthetic tasks; `include_reference_results` also imports the checked-in results |
| GET / PUT / DELETE | `/tasks/{id}` | detail (public view) / replace definition / delete |
| GET | `/tasks/{id}/definition` | full definition incl. held-out tests (editor) |
| POST | `/tasks/{id}/evaluations` | evaluate N candidates (`mode: patch \| agent`); 503 without a sandbox; supports `Idempotency-Key` |
| POST | `/tasks/{id}/attempts/import` | import externally produced results (`result_source="imported"`) |
| GET | `/attempts`, `/attempts/{id}`, `/attempts/{id}/trace` | list / full detail / paged trace |
| POST | `/attempts/{id}/cancel` | cancel a queued or running attempt |
| GET | `/comparisons/{comparison_id}` | side-by-side comparison |

One attempt row exists per candidate and turn; all attempts started together share a `comparison_id`.
`COMPLETED` means "an outcome was recorded" (including rejected patches); `FAILED` means infrastructure or
provider failure (for example the sandbox became unavailable) and never carries scores.
