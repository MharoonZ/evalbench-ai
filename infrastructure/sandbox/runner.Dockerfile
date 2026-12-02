# Image of the sandbox-runner *service* (python -m sandbox_runner.service): the only component that talks
# to the Docker daemon. Build context: the repository root.
#
#   docker build -f infrastructure/sandbox/runner.Dockerfile -t evalbench-sandbox-runner:local .
#
# At run time it needs the Docker socket (or DOCKER_HOST pointing at a remote/rootless daemon) and
# EVALBENCH_SANDBOX_TOKEN. Evaluation containers are started as *siblings* on that daemon; the workspace is
# streamed to them over the Docker API, so no host path has to be shared with this container.
# This is NOT the image untrusted code runs in — that one is built from infrastructure/sandbox/Dockerfile.
FROM docker:27-cli AS docker-cli

FROM python:3.12-slim

# Static docker CLI + buildx plugin (BuildKit is required for the image preparation stage).
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker-cli /usr/local/libexec/docker/cli-plugins/docker-buildx /usr/local/libexec/docker/cli-plugins/docker-buildx

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

# Only what the runner imports; the evaluation engine's heavy dependencies are not needed here.
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install "pydantic>=2.9,<3" "httpx>=0.27,<1" "fastapi>=0.115,<1" "uvicorn>=0.30,<1" "pyyaml>=6.0"

WORKDIR /app
COPY eval_engine ./eval_engine
COPY sandbox_runner ./sandbox_runner
COPY infrastructure/sandbox/Dockerfile ./infrastructure/sandbox/Dockerfile

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EVALBENCH_SANDBOX_HOST=0.0.0.0 \
    EVALBENCH_SANDBOX_PORT=8090

EXPOSE 8090
HEALTHCHECK --interval=10s --timeout=5s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=3)"

# Runs as root inside this container because it must use the Docker socket, which already makes it
# root-equivalent on the host. Keep it on a private network (see docs/agent-execution-safety.md).
CMD ["python", "-m", "sandbox_runner.service"]
