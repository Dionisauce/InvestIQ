# syntax=docker/dockerfile:1
# InvestIQ engine image for the AWS Lambda functions. Build from the repo root:
#   docker build --platform linux/amd64 -f infra/lambda/Dockerfile -t investiq-engine:<tag> .
# Terraform overrides CMD per function (investiq.cloud.handlers.<name>).

FROM public.ecr.aws/lambda/python:3.12 AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /bin/uv

ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1

WORKDIR /build

# 1. Locked runtime dependencies (no dev group). torch comes from the CPU-only index (the project's
#    [tool.uv.index] pytorch-cpu), so no nvidia_* / CUDA packages are installed.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt \
    && uv pip install --python /var/lang/bin/python --target /out --no-deps \
        --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# 2. The investiq package itself, installed (not just copied) so importlib.metadata finds its version.
COPY README.md ./
COPY investiq ./investiq
RUN uv pip install --python /var/lang/bin/python --target /out --no-deps .

FROM public.ecr.aws/lambda/python:3.12

COPY --from=builder /out ${LAMBDA_TASK_ROOT}

CMD ["investiq.cloud.handlers.health"]
