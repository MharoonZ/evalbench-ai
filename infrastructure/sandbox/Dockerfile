# Base image for EvalBench sandbox containers (untrusted test execution).
#
# Built lazily by sandbox_runner on first use and tagged evalbench-sandbox:py312-<hash of this file>,
# so editing this file automatically produces a new image. Build it by hand with:
#   docker build -t evalbench-sandbox:py312-manual - < infrastructure/sandbox/Dockerfile
#   EVALBENCH_SANDBOX_IMAGE=evalbench-sandbox:py312-manual python -m sandbox_runner.service
#
# Nothing is installed at run time: evaluation containers have no network. Task-specific packages are
# layered on top of this image in a separate, cached preparation stage.
FROM python:3.12-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

# The optional BuildKit secret lets hosts behind a TLS-inspecting proxy supply their CA bundle for this
# build step only; it is never written into an image layer.
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install "pytest==8.3.4" "ruff==0.8.4"

# Fixed non-root identity. No home directory, no login shell; HOME points at the /tmp tmpfs at run time.
RUN groupadd --gid 1000 sandbox \
 && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin sandbox \
 && mkdir /workspace \
 && chown 1000:1000 /workspace

USER 1000:1000
WORKDIR /workspace
