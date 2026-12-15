# syntax=docker/dockerfile:1.7

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    HF_HOME=/cache/huggingface \
    PORT=8000 \
    GRACEFUL_SHUTDOWN_S=20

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
RUN pip install '.[embed,service]'

# Non-root user with group-0 permissions for arbitrary-UID runtimes.
RUN useradd --create-home --uid 10001 atrium \
    && mkdir -p /cache/huggingface /data /models /runs \
    && chown -R atrium:0 /app /cache /data /models /runs /home/atrium \
    && chmod -R g=u /app /cache /data /models /runs /home/atrium

ENV HOME=/home/atrium
USER atrium

# The command line by default; the argument `serve` starts the HTTP
# service. No HEALTHCHECK: it would mark long batch runs unhealthy, so
# deployments of the service define it (see docker-compose.yml).
EXPOSE 8000
STOPSIGNAL SIGTERM
ENTRYPOINT ["atrium-photo-classification"]
