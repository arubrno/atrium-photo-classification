## 1. Core In-Memory Helpers & Packaging

- [x] 1.1 Add `[service]` optional extra (`fastapi`, `uvicorn[standard]`,
  `python-multipart`, `huggingface-hub`) and `httpx` to `[test]` in
  `pyproject.toml`, and verify `pip install -e '.[test,service]'` succeeds.
- [x] 1.2 Add `images.decode(data: bytes)` (delegated from `images.load`),
  `embeddings.read_bytes(data: bytes, source: str)` (sharing table validation
  with `embeddings.read`), and `embeddings.embed_loaded(items, embedder,
  batch_size)` in `images.py` and `embeddings.py`, and verify existing CLI
  tests plus new unit tests for in-memory decoding/reading pass.
- [x] 1.3 Add `predict.format_rows(ids, proba, categories)` in `predict.py`
  (reused by `predict.write`) and a disk-free `CreateAction` builder in
  `rocrate.py` producing an inlined Process Run Crate `CreateAction` (with
  `urn:uuid:` `@id`, `instrument`, `object`, `startTime`, `endTime`,
  `actionStatus`), and verify with unit tests that existing CLI crate/CSV
  output is unchanged and the in-memory `CreateAction` contains expected
  checksums and parameters without writing files.

## 2. HTTP Service Implementation

- [x] 2.1 Create `src/atrium_photo_classification/service/config.py` parsing
  and validating `PORT`, `MODEL_DIR`, `MODEL_REPO`, `MODEL_REVISION`,
  `DEVICE`, `PRECISION`, `BATCH_SIZE`, `MAX_UPLOAD_MB` and `MAX_IMAGES`,
  failing fast when neither `MODEL_DIR` nor `MODEL_REPO` is set or when
  values are invalid, and verify with unit tests covering defaults, valid
  overrides, missing model source and invalid values.
- [x] 2.2 Create `src/atrium_photo_classification/service/loader.py` to load
  a classifier from `MODEL_DIR` or download `model.json` and `weights.npz`
  from Hugging Face Hub (`MODEL_REPO` / `MODEL_REVISION`) via
  `huggingface_hub.snapshot_download`, compute cached model SHA-256 digests,
  initialise the embedder, and expose thread-safe loading state (`loading`,
  `ready`, `failed`) plus an inference lock; verify with unit tests using a
  local model dir and a mocked Hub download.
- [x] 2.3 Create `src/atrium_photo_classification/service/app.py` (FastAPI
  app with background-loading lifespan) implementing `GET /health`,
  `GET /ready`, `GET /info` and `POST /predict` (multipart `files` or
  `embeddings`, streaming `MAX_UPLOAD_MB` and `MAX_IMAGES` 413 checks, 422
  for invalid/duplicate/mismatched inputs, 503 when not ready, in-response
  `paradata` `CreateAction`, no files written to disk), and verify all
  endpoints and status codes pass in `tests/test_service.py` using
  `FakeEmbedder` and FastAPI `TestClient`.
- [x] 2.4 Create `src/atrium_photo_classification/service/__main__.py`
  (uvicorn runner honouring `PORT`, `HOST=0.0.0.0`, and `SIGTERM` graceful
  shutdown) and `src/atrium_photo_classification/service/healthcheck.py`
  (stdlib HTTP probe against `http://127.0.0.1:${PORT}/health`), and verify
  both modules work via `python -m` unit/subprocess tests.

## 3. Docker Images & Compose Configuration

- [x] 3.1 Add `.dockerignore` and multi-stage `Dockerfile` (`python:3.11-slim`,
  `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`, non-root user
  `atrium`, `HF_HOME=/cache/huggingface`, `base` CLI stage with exec-form
  `ENTRYPOINT`, and `api` stage with `[service]` extra, `EXPOSE 8000`,
  `STOPSIGNAL SIGTERM`, `HEALTHCHECK` and exec-form `ENTRYPOINT`), and verify
  both `base` and `api` stages build with Docker (CPU variant, and CUDA
  variant when verifying GPU support).
- [x] 3.2 Add `docker-compose.yml` (`classify` service and opt-in `api`
  profile with `hf-cache` volume and `.env` forwarding),
  `docker-compose.gpu.yml` (NVIDIA GPU reservations for both services) and
  `.env.example` (documenting both CPU and GPU presets via `TORCH_INDEX_URL`,
  `IMAGE_TAG_SUFFIX`, `COMPOSE_FILE`, `DEVICE`, model selection, `PORT` and
  limits), and verify `docker compose config` and
  `COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml docker compose
  --profile api config` render cleanly.

## 4. CI Workflow & Documentation

- [x] 4.1 Add `.github/workflows/docker.yml` running `pytest` on
  `.[test,service]`, building and smoke-testing both `base` and `api` targets
  for both `cpu` and `cuda` (`cu126`) variants on pushes/PRs, and publishing
  `ghcr.io/arubrno/atrium-photo-classification:<version>`, `:<version>-cuda`,
  `ghcr.io/arubrno/atrium-photo-classification-api:<version>` and
  `:<version>-cuda` to GHCR on `v*` tags; verify workflow syntax and job
  matrix structure.
- [x] 4.2 Update `README.md` with Docker CLI and HTTP API usage, `.env`
  CPU/GPU configuration, environment variables, endpoints and paradata
  response format, and verify links and examples match the implemented
  interfaces.
- [x] 4.3 Run the full test suite (`pytest`) and local container smoke tests
  (CLI `--version` on `base`, `/health`, `/ready`, `/info` and `/predict` on
  `api`) to verify end-to-end behaviour across CLI and HTTP service.
