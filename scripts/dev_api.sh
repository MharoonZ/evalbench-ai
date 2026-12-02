#!/usr/bin/env bash
# Single-process development API: SQLite file, inline background jobs, auth disabled.
# No PostgreSQL, Redis or Docker needed. NEVER expose this configuration to a network.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p var
export EVALBENCH_DATABASE_URL="${EVALBENCH_DATABASE_URL:-sqlite:///var/dev.sqlite3}"
export EVALBENCH_EXECUTION_MODE="${EVALBENCH_EXECUTION_MODE:-inline}"
export EVALBENCH_AUTH_MODE="${EVALBENCH_AUTH_MODE:-disabled}"
export EVALBENCH_ARTIFACT_DIR="${EVALBENCH_ARTIFACT_DIR:-var/artifacts}"
# Coding evaluations: use the local Docker daemon through the sandbox library when no runner service is set.
if [ -z "${EVALBENCH_SANDBOX_URL:-}" ]; then export EVALBENCH_SANDBOX_LOCAL="${EVALBENCH_SANDBOX_LOCAL:-true}"; fi
uv run python -c "from evalbench_api.db import create_all; create_all()"
exec uv run uvicorn evalbench_api.main:app --host 127.0.0.1 --port "${PORT:-8000}" "$@"
