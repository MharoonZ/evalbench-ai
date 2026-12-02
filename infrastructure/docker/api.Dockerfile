# syntax=docker/dockerfile:1.7
# API + Celery worker image (CPU only). Includes CPU torch + the training extra so the tiny fine-tuning
# demo runs. Build with --build-arg EXTRAS="" for a slim image without the ML/fine-tuning labs.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
WORKDIR /app

# dependency layer (cached unless the lockfile changes)
COPY pyproject.toml uv.lock README.md ./
# Optional: behind a TLS-inspecting corporate proxy, pass its CA bundle as a build secret
#   docker build --secret id=extra_ca,src=/path/to/ca-bundle.crt ...
ARG EXTRAS="--extra torch --extra training"
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    uv sync --frozen --no-dev --no-install-project ${EXTRAS}

COPY eval_engine ./eval_engine
COPY sandbox_runner ./sandbox_runner
COPY evalbench ./evalbench
COPY apps/api ./apps/api
COPY benchmarks ./benchmarks
COPY examples ./examples
COPY scripts ./scripts
COPY infrastructure/sandbox ./infrastructure/sandbox
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    uv sync --frozen --no-dev ${EXTRAS}

RUN useradd --create-home --uid 10001 evalbench && mkdir -p /data/artifacts && chown -R evalbench:evalbench /data /app
USER evalbench
ENV PATH="/opt/venv/bin:${PATH}" PYTHONPATH="/app:/app/apps/api" EVALBENCH_ARTIFACT_DIR=/data/artifacts
EXPOSE 8000
CMD ["uvicorn", "evalbench_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
