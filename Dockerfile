# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY investiq ./investiq
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime

RUN useradd --uid 10001 --user-group --create-home --shell /usr/sbin/nologin investiq \
    && mkdir -p /app/data /app/models \
    && chown investiq:investiq /app /app/data /app/models

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TZ=UTC

WORKDIR /app

COPY --from=builder --chown=investiq:investiq /app/.venv /app/.venv
COPY --from=builder --chown=investiq:investiq /app/investiq /app/investiq

USER investiq

HEALTHCHECK --interval=15m --timeout=60s --start-period=2m --retries=2 \
    CMD ["investiq", "live", "check-heartbeat", "--max-age-minutes", "90"]

ENTRYPOINT ["investiq"]
CMD ["live", "status"]
