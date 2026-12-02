# Developer guide and conventions

## Layout rules

- `eval_engine/<area>/` — pure Python. **Must not import** `evalbench_api`, FastAPI, SQLAlchemy or Celery.
  Public data structures are pydantic models so they serialize into JSON columns and reports unchanged.
- `apps/api/evalbench_api/` — persistence + orchestration. A feature area owns:
  `routers/<area>.py` (exposes `router = APIRouter(prefix="/<area>", tags=[...])`, auto-included under
  `/api/v1`), `services/<area>.py`, `tasks/<area>.py` (background jobs).
- `evalbench/cli/commands/<area>.py` — exposes `app = typer.Typer(...)` and `NAME = "<group>"`; discovered
  automatically. Use `evalbench.cli.common.fail/emit_json/console` and `evalbench.exit_codes.ExitCode`.
- Tests: `tests/unit/<area>/` (no DB), `tests/integration/test_<area>_api.py` (fixtures `client`, `db`,
  `project`, `mock_models` from `tests/conftest.py`; `API = "/api/v1"`).

## API conventions

- Dependencies from `evalbench_api.deps`: `DB`, `Cfg`, `CurrentUser` (read), `Editor` (write), `Reviewer`,
  `Paging` + `paginate()` + `make_page()` → `{"items","total","limit","offset"}`, `get_or_404`, `audit()`.
- Errors: raise `evalbench_api.errors.NotFound / Conflict / Unprocessable / Unavailable` — never return ad
  hoc error JSON. `Unavailable` (503) is for capabilities missing in this deployment (optional dependency,
  no sandbox, no GPU) and must carry a meaningful explanation.
- Long work never runs in the request. Create a row with status `QUEUED`, commit, then
  `jobs.dispatch("<area>.<job>", row.id)`. Jobs are plain functions registered with
  `@evalbench_api.jobs.job("<area>.<job>")` in `tasks/<area>.py`; they take ids, open their own sessions with
  `evalbench_api.db.session_scope()`, set `RUNNING` → terminal status, store `error` (redacted) on failure and
  must be safe to deliver twice. In tests `EVALBENCH_EXECUTION_MODE=eager` runs them synchronously inside
  `dispatch`.
- Job tables share `JobMixin` (`status`, `error`, `job_id`, `cancel_requested`, `started_at`, `finished_at`,
  `manifest`). Store `eval_engine.reporting.build_manifest()` in `manifest`.
- Files go through `evalbench_api.storage.save_artifact()` and are served by `/artifacts/{id}/download`.
- Never store or return credentials. Pass text that may contain secrets through
  `eval_engine.providers.redaction.redact()` and bound sizes with `bounded()`.

## Honesty rules

- Nothing synthetic may look real: mock/synthetic resources carry `is_mock` / `is_synthetic` flags.
- A failure is never a zero. Use explicit statuses and `None` for values that could not be measured, with a
  reason (e.g. GPU metrics on a CPU-only host).
- Do not claim something ran if it did not. Optional paths that cannot be exercised here raise a clear
  "unavailable" error and are documented as untested.

## Commands

```bash
uv sync --extra torch --extra training      # everything used by the test-suite
uv run pytest                               # offline suite (SQLite)
EVALBENCH_TEST_DATABASE_URL=postgresql+psycopg://evalbench:evalbench@localhost:55432/evalbench uv run pytest tests/integration
uv run ruff check . && uv run ruff format --check .
uv run mypy
```
