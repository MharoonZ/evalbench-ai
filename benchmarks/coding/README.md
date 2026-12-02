# Coding benchmark (synthetic demo)

Everything in this directory is **synthetic and original**: it was written for EvalBench AI so that the
coding-agent workflow can be demonstrated offline. It is not a measure of real-world coding ability and
contains no third-party code or data.

| Path | What it is |
|------|------------|
| `demo_repo/` | `textkit`, a tiny text-utility library with a deliberate bug and deliberately missing features, plus its public tests |
| `tasks/<name>/task.yaml` | Task definition: problem statement, expected behaviour, constraints, public tests, protected paths, limits, bundled candidates and scripted mock-agent behaviour |
| `tasks/<name>/heldout/` | Held-out tests. They are **not** part of the repository, are never shown to a candidate and are injected only for scoring |
| `tasks/<name>/patches/` | Bundled candidate patches (one correct, one plausible but flawed) |
| `reference_results/` | Results of the bundled candidates produced by a real sandbox run (regenerate with `generate_reference_results.py`) |

## Tasks

| Task | Kind | Correct candidate | Flawed candidate |
|------|------|-------------------|------------------|
| `slugify-separators` | bug fix | `correct-fix` | `collapse-only` — passes every public test, fails 4 of 11 held-out tests and introduces an unused import |
| `duration-compound` | missing feature | `correct-feature` | `regex-findall` — implements the feature but breaks a public test that passed before (a regression) and accepts malformed input |
| `top-words-multiturn` | multi-turn (2 turns) | `correct-both-turns` | `breaks-ties-in-follow-up` — correct in turn 1; its follow-up patch breaks behaviour delivered in turn 1 |

Each task also lists `mock_agent_scripts` for the `mock-strong` and `mock-weak` profiles of the offline
mock provider. Those are scripted tool calls, **not model behaviour**: they exist so the agent loop, the
sandbox, tracing and multi-turn state can be exercised without an API key.

## Running

```bash
evalbench coding sandbox-check                                   # Docker isolation available?
evalbench coding tasks                                           # list the bundled tasks
evalbench coding run --task benchmarks/coding/tasks/duration-compound/task.yaml
evalbench coding run --task examples/coding.yaml --agent mock-strong --agent mock-weak
```

Candidate code only ever runs inside the Docker sandbox (`docs/agent-execution-safety.md`). Without Docker
the commands exit with code 5 and nothing is executed.

## Writing your own task

Copy a `task.yaml`. `repo` may be a local directory (`path`), inline files (`files`) or a git URL with a
pinned `commit`. Keep held-out tests outside the repository and reference them with `{file: ...}`. Make
sure the held-out tests fail on the unpatched repository and pass with your reference solution — the
attempt detail shows the baseline results (`baseline_public`, `baseline_heldout`) so this is easy to check.
