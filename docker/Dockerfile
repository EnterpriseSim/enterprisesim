# syntax=docker/dockerfile:1.7
# EnterpriseSim v1.0.0: Public-Safe Virtual Enterprise RL Gym & Benchmark Container
# Bundles `benchmarks/dev_public` (26 dev tasks) + JSON schemas (`docker/Dockerfile.dockerignore`
# and explicit COPY allowlisting exclude protected evaluation splits).

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libpq5 \
    postgresql-client \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.6 /uv /uvx /bin/

WORKDIR /workspace/enterprisesim

COPY pyproject.toml README.md ./
COPY src ./src
COPY benchmarks/schemas ./benchmarks/schemas
COPY benchmarks/dev_public ./benchmarks/dev_public
COPY examples ./examples
COPY CITATION.cff ./

RUN uv venv /workspace/enterprisesim/.venv --python 3.12 && \
    uv pip install --python /workspace/enterprisesim/.venv/bin/python -e ".[rl]"

ENV PATH="/workspace/enterprisesim/.venv/bin:$PATH" \
    ENTERPRISESIM_BENCH_ROOT="/workspace/enterprisesim/benchmarks" \
    ENTERPRISESIM_BENCHMARK_POLICY_VERSION="v1.0" \
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS="1"

EXPOSE 8010

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8010/health || exit 1

CMD ["enterprisesim", "rl", "serve", "--host", "0.0.0.0", "--port", "8010", "--max-sessions", "8"]
