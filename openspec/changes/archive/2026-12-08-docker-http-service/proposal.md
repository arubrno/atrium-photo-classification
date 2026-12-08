## Why

Running photo classification currently requires installing Python, PyTorch,
open_clip and a trained classifier locally on every machine that wants to
classify photographs. Packaging the tool as Docker images (batch CLI and HTTP
service) lets clients submit photos or precomputed embeddings over HTTP and
receive categories, probabilities and Process Run Crate paradata without
installing the ML stack.

## What Changes

- Add an optional `service` extra (`fastapi`, `uvicorn`, `python-multipart`,
  `huggingface-hub`) and a FastAPI service module
  `atrium_photo_classification.service` as a thin layer over the existing
  prediction, embedding and paradata code.
- Expose `GET /health`, `GET /ready`, `GET /info` and `POST /predict`
  (accepting either multipart image `files` or a single precomputed Parquet
  `embeddings` file), returning per-item predictions and a self-contained
  Process Run Crate `CreateAction` as `paradata` with no files written on the
  server.
- Load the trained classifier either from a local directory (`MODEL_DIR`) or
  from the Hugging Face Hub (`MODEL_REPO`, optional `MODEL_REVISION`) into the
  Hugging Face cache (`/cache/huggingface`), failing fast at startup if
  neither is configured (a default `MODEL_REPO` will be added in a later PR
  once the model is published).
- Configure runtime behaviour and request limits via environment variables
  (`PORT`, `MODEL_DIR`, `MODEL_REPO`, `MODEL_REVISION`, `DEVICE`, `PRECISION`,
  `BATCH_SIZE`, `MAX_UPLOAD_MB`, `MAX_IMAGES`), enforcing 413, 422 and 503
  responses.
- Add a multi-stage `Dockerfile` (`python:3.11-slim`, non-root user, exec-form
  `ENTRYPOINT`, `HEALTHCHECK`, `STOPSIGNAL SIGTERM`) building two images:
  `base` (batch CLI) and `api` (HTTP service), selectable between CPU and CUDA
  PyTorch wheels via `TORCH_INDEX_URL`.
- Add `docker-compose.yml` (`classify` service and opt-in `api` profile),
  `docker-compose.gpu.yml` overlay, `.dockerignore` and `.env.example` so
  CPU/GPU selection happens through `.env` (`TORCH_INDEX_URL`, `COMPOSE_FILE`).
- Add a GitHub Actions workflow that runs tests, builds both `base` and `api`
  images for both CPU and CUDA variants, and publishes both variants to GHCR
  on version tags (`:<version>` and `:<version>-cuda`).

## Capabilities

### New Capabilities
- `http-service`: FastAPI HTTP prediction service with health/readiness/info
  endpoints, image and Parquet embedding classification, environment-driven
  model loading and limits, and in-response Process Run Crate `CreateAction`
  paradata.
- `container-images`: Multi-stage Docker images (`base` CLI and `api`
  service) in CPU and CUDA variants, Compose/GPU overlay configuration via
  `.env`, and GitHub Actions build/test/GHCR release pipeline.

### Modified Capabilities
<!-- No existing CLI requirements change. -->

## Impact

- New package module `src/atrium_photo_classification/service/` (API app,
  configuration, model loader, healthcheck helper, `__main__.py`), plus small
  reusable helpers in `rocrate.py`, `images.py`, `embeddings.py` and
  `predict.py` so CLI and service share logic without duplication.
- `pyproject.toml`: new `[project.optional-dependencies]` extra `service`
  (and test dependency `httpx` in `test`).
- New root files: `Dockerfile`, `.dockerignore`, `docker-compose.yml`,
  `docker-compose.gpu.yml`, `.env.example`, `.github/workflows/docker.yml`.
- New tests for the HTTP service, paradata payload, limits, model loading and
  container configuration; `README.md` updated with Docker and API usage.
- Existing CLI commands, arguments, output files and RO-Crate format remain
  unchanged.
