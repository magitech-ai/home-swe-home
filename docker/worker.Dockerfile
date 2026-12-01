# Implementer worker image for the home-swe-home dark software factory.
#
# The container is the confinement boundary: the factory runs it with
# --read-only, --cap-drop ALL, no-new-privileges, a bound worktree only, and
# zero GitHub credentials (see src/home_swe_home/sandbox.py). The harness's own
# bubblewrap sandbox cannot nest inside it, so the worker runs the harness in
# danger-full-access mode *inside* this already-confined container.
#
# Dependencies come from home-swe-home's uv.lock, which pins animas,
# magitech-harness and mth-components from git with the override that their
# repo-relative sibling paths need.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH

WORKDIR /opt/home-swe-home
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev \
    && rm -rf /tmp/uv-cache

COPY docker/worker-patch.yaml /opt/home-swe-home/worker-patch.yaml

ENV HOME=/tmp \
    MTH_HOME=/tmp/.mth \
    MAGITECH_SESSIONS_DIR=/tmp/.mth/sessions \
    MAGITECH_PERMISSION_MODE=danger-full-access

WORKDIR /workspace
