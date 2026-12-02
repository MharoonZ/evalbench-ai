"""Celery entry point: ``celery -A evalbench_api.worker worker --loglevel=info``."""

from evalbench_api.jobs import celery_app

app = celery_app()
