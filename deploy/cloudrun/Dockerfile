# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:0.6-python3.13-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml README.md ./
COPY packages ./packages
RUN uv venv /app/.venv && uv pip install --python /app/.venv/bin/python \
    ./packages/finitum-core \
    ./packages/finitum-gate \
    ./packages/finitum-numerics \
    ./packages/finitum-discover \
    "./packages/finitum-platform[rls]" \
    "httpx>=0.28"

FROM python:3.13-slim-bookworm AS runtime
RUN groupadd --gid 65532 nonroot && useradd --uid 65532 --gid 65532 -m nonroot

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080

USER 65532:65532
EXPOSE 8080
CMD ["uvicorn", "finitum_platform.api:create_platform_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
