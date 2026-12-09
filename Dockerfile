# syntax=docker/dockerfile:1.7

FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels by default; pass a CUDA wheel index (e.g. .../cu126) for GPU.
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
RUN for attempt in 1 2 3; do \
        pip install --index-url "${TORCH_INDEX_URL}" torch torchvision \
            && break; \
        [ "$attempt" = 3 ] && exit 1; \
        echo "pip install torch failed (attempt $attempt/3); retrying..."; \
        sleep 20; \
    done

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install '.[embed]'

# Non-root user with group-0 permissions for arbitrary-UID runtimes.
RUN useradd --create-home --uid 10001 atrium \
    && mkdir -p /cache/huggingface /data /models /runs \
    && chown -R atrium:0 /app /cache /data /models /runs /home/atrium \
    && chmod -R g=u /app /cache /data /models /runs /home/atrium

ENV HOME=/home/atrium
USER atrium

ENTRYPOINT ["atrium-photo-classification"]


FROM base AS api

USER root
RUN pip install '.[service]'
USER atrium

ENV PORT=8000 \
    GRACEFUL_SHUTDOWN_S=20

EXPOSE 8000
STOPSIGNAL SIGTERM

ENTRYPOINT ["python", "-m", "atrium_photo_classification.service"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-m", "atrium_photo_classification.service.healthcheck"]
