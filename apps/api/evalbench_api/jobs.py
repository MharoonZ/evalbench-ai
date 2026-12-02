"""Background job dispatch seam: Celery, inline thread pool, or eager execution.

Jobs are plain functions registered with :func:`job`. They receive JSON-serializable arguments (ids) and
open their own database sessions, so the same code runs in a Celery worker, in an API thread, or
synchronously inside a test.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from evalbench_api.config import get_settings

log = logging.getLogger("evalbench.jobs")

JOBS: dict[str, Callable[..., Any]] = {}
_executor: ThreadPoolExecutor | None = None
_celery_app: Any = None


def job(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        JOBS[name] = fn
        return fn

    return deco


def load_jobs() -> None:
    import evalbench_api.tasks as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{mod.name}")


def celery_app() -> Any:
    global _celery_app
    if _celery_app is None:
        from celery import Celery

        settings = get_settings()
        app = Celery("evalbench", broker=settings.redis_url, backend=settings.redis_url)
        app.conf.update(
            task_acks_late=True,  # a crashed worker re-delivers; jobs are idempotent and resume
            task_reject_on_worker_lost=True,
            worker_prefetch_multiplier=1,
            task_serializer="json",
            accept_content=["json"],
            result_expires=3600,
            broker_connection_retry_on_startup=True,
            task_default_queue="evalbench",
        )
        load_jobs()
        for name, fn in JOBS.items():
            app.task(name=name, bind=False)(fn)
        _celery_app = app
    return _celery_app


def _run(name: str, args: tuple[Any, ...]) -> None:
    try:
        JOBS[name](*args)
    except Exception:
        log.exception("job %s%s crashed", name, args)


def dispatch(name: str, *args: Any) -> str:
    """Schedule a job and return its id. Arguments must be JSON-serializable."""
    load_jobs()
    if name not in JOBS:
        raise KeyError(f"unknown job '{name}'")
    args = tuple(str(a) if isinstance(a, uuid.UUID) else a for a in args)
    mode = get_settings().execution_mode
    if mode == "celery":
        return str(celery_app().send_task(name, args=list(args)).id)
    job_id = f"{mode}-{uuid.uuid4().hex[:12]}"
    if mode == "eager":
        _run(name, args)
        return job_id
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=get_settings().inline_workers, thread_name_prefix="evalbench-job")
    _executor.submit(_run, name, args)
    return job_id
