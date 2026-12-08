## Context

The repository provides a Python CLI (`atrium-photo-classification`) with
modules for image decoding (`images.py`), CLIP embedding (`embeddings.py`),
logistic-regression training and loading (`model.py`), CSV prediction output
(`predict.py`) and on-disk RO-Crate paradata (`rocrate.py`). PyTorch and
`open_clip` are isolated behind the optional `[embed]` extra so tests run
fast with `FakeEmbedder` (`tests/conftest.py`).

See `proposal.md` for motivation and `specs/http-service/spec.md` and
`specs/container-images/spec.md` for the normative requirements.

## Goals / Non-Goals

**Goals:**
- Keep the HTTP service a thin, stateless layer reusing the existing
  prediction, embedding, validation and paradata rules without duplicating
  logic.
- Keep unit and API tests runnable without PyTorch or network access using
  `FakeEmbedder` and a temporary local model directory.
- Build CPU and CUDA images for both CLI (`base`) and HTTP (`api`) targets
  from a single `Dockerfile` and allow CPU/GPU switching via `.env` alone.
- Build and smoke-test both CPU and CUDA variants in CI and publish both to
  GHCR on version tags.

**Non-Goals:**
- Authentication, rate limiting, persistent job queues, or writing to
  external collections (Immich, CVAT).
- Baking CLIP or classifier weights into Docker images.
- Adopting ATRIUM's shared reusable Docker workflow (tracked separately in
  issue #5).
- Hardcoding a default `MODEL_REPO` (to be added in a follow-up PR once the
  trained classifier is published on Hugging Face Hub).

## Decisions

### 1. Shared in-memory helpers in core modules
Add small pure/in-memory entry points rather than duplicating logic or
spawning CLI subprocesses:
- `images.decode(data: bytes) -> tuple[Image.Image, str]` decodes raw bytes
  to RGB and returns the SHA-256 digest; `images.load(path)` delegates to it.
- `embeddings.read_bytes(data: bytes, source: str) -> Embedded` reads a
  Parquet buffer via `pyarrow.BufferReader` and shares table/metadata
  validation with `embeddings.read(path)`.
- `embeddings.embed_loaded(items, embedder, batch_size)` embeds already
  decoded `(id, image, digest)` tuples in batches of `batch_size`, returning
  normalised vectors and `set_digest`.
- `predict.format_rows(ids, proba, categories) -> list[dict]` builds sorted
  prediction records (`id`, `category`, `confidence`, `probabilities`) shared
  by `predict.write` (CSV) and the HTTP response (JSON).
- `rocrate.RunCrate.create_action(error=None) -> dict` (or shared entity
  builders) produces a self-contained Process Run Crate `CreateAction` with
  inlined `instrument` (`SoftwareApplication`) and `object` entities
  (`CreativeWork`, `Collection`, `PropertyValue`) and a per-call `urn:uuid:`
  identifier, without touching the filesystem.

*Alternative considered:* calling the CLI via subprocess in a temporary
directory. Rejected because it reloads CLIP on every request, writes files
to disk and cannot enforce upload size limits while streaming.

### 2. Service startup lifecycle and concurrency
- Configuration (`PORT`, `MODEL_DIR`, `MODEL_REPO`, `MODEL_REVISION`,
  `DEVICE`, `PRECISION`, `BATCH_SIZE`, `MAX_UPLOAD_MB`, `MAX_IMAGES`) is
  parsed and validated synchronously before serving traffic. Missing both
  `MODEL_DIR` and `MODEL_REPO`, invalid numeric/enum values, `DEVICE=cuda`
  without CUDA, or `PRECISION=fp16` on CPU fail fast at startup.
- `MODEL_DIR` takes precedence over `MODEL_REPO` so a future default
  `MODEL_REPO` can still be overridden by mounting a local model directory.
- Classifier download (via `huggingface_hub.snapshot_download` restricted to
  `["model.json", "weights.npz"]` into `HF_HOME`), `model.load`, model file
  SHA-256 caching and `get_embedder` run in a background worker thread
  started during FastAPI's `lifespan`. While loading, `/health` returns 200
  and `/ready`, `/info` and `/predict` return 503. If loading fails, the
  error is logged and state transitions to failed (keeping `/ready` at 503).
- Embedding and classification run off the asyncio event loop
  (`anyio.to_thread.run_sync`) guarded by a single inference lock so
  concurrent requests cannot trigger GPU OOM and probes stay responsive.

*Alternative considered:* blocking FastAPI `lifespan` until CLIP downloads.
Rejected because uvicorn does not bind or serve `/health` (200) and
`/ready` (503) during a multi-minute initial weight download.

### 3. Request validation and streaming size enforcement
- `POST /predict` takes optional multipart fields `files: list[UploadFile]`
  and `embeddings: UploadFile`. Providing both or neither returns 422.
- Before reading uploads, `len(files) > MAX_IMAGES` returns 413.
- Upload bodies are read in chunks (e.g. 64 KiB) with a cumulative byte
  counter across all parts in the request; exceeding
  `MAX_UPLOAD_MB * 1024 * 1024` aborts reading immediately and returns 413.
- All-or-nothing batch validation: any unreadable image or duplicate
  filename in `files`, or invalid/mismatched Parquet in `embeddings`, returns
  422 with a clear error message. Unlike the CLI (which continues and exits
  1), an HTTP API should not silently drop failed images.

### 4. Multi-stage Dockerfile and non-root runtime
- Single `Dockerfile` on `python:3.11-slim`:
  - `base` stage: applies distro security patches (`apt-get update &&
    apt-get upgrade`) and installs `ca-certificates`; installs `torch` and
    `torchvision` from `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`
    with a 3-attempt retry loop and `PIP_DEFAULT_TIMEOUT=60`; installs the
    package with `[embed]`; creates non-root user `atrium` (uid `10001`,
    group `0`, `g=u` permissions on `/app`, `/cache/huggingface` and
    `/home/atrium`); sets `HF_HOME=/cache/huggingface`; exec-form
    `ENTRYPOINT ["atrium-photo-classification"]`.
  - `api` stage (`FROM base AS api`): installs the `[service]` extra (keeps
    FastAPI/uvicorn out of the batch `base` image), sets `ENV PORT=8000`,
    `EXPOSE 8000`, `STOPSIGNAL SIGTERM`, exec-form
    `ENTRYPOINT ["python", "-m", "atrium_photo_classification.service"]`, and
    `HEALTHCHECK` invoking `python -m
    atrium_photo_classification.service.healthcheck` (stdlib `urllib.request`
    probing `http://127.0.0.1:${PORT}/health`, avoiding `curl`).
- Keeping `[service]` in `pyproject.toml` optional extras avoids separate
  `requirements.txt` files drifting from package metadata.

### 5. Docker Compose and `.env`-only CPU/GPU switching
- `docker-compose.yml` defines `classify` (`target: base`) and `api`
  (`profiles: ["api"]`, `target: api`), both mounting `hf-cache` at
  `/cache/huggingface`, passing `TORCH_INDEX_URL` as a build arg, and
  constructing image tags from `${IMAGE_VERSION:-dev}${IMAGE_TAG_SUFFIX:-}`.
  `api` loads `.env` via `env_file` (`required: false`), maps
  `"${PORT:-8000}:${PORT:-8000}"`, and sets `stop_grace_period: 30s`.
- `docker-compose.gpu.yml` declares NVIDIA device reservations and
  `NVIDIA_VISIBLE_DEVICES: all` for both `classify` and `api`.
- `.env.example` documents the CPU preset (defaults) and the GPU preset
  (`TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`,
  `IMAGE_TAG_SUFFIX=-cuda`,
  `COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml`, `DEVICE=cuda`).

### 6. GitHub Actions CI and GHCR release tags
- `.github/workflows/docker.yml` runs on `push` to `main`, `pull_request`,
  and tags `v*`:
  - `test` job: installs `.[test,service]` and runs `pytest`.
  - `build` matrix job: 4 combinations of `variant` (`cpu` with `.../cpu`,
    `cuda` with `.../cu126`) × `target` (`base`, `api`). Each job builds its
    image with Buildx, runs a container smoke test (`--version` for `base`;
    `/health` + `/ready` + `/info` + `/predict` against a mounted synthetic
    model or config check for `api`), and on `v*` tags pushes to GHCR:
    - `ghcr.io/arubrno/atrium-photo-classification:<version>` (CPU `base`)
    - `ghcr.io/arubrno/atrium-photo-classification:<version>-cuda` (CUDA
      `base`)
    - `ghcr.io/arubrno/atrium-photo-classification-api:<version>` (CPU `api`)
    - `ghcr.io/arubrno/atrium-photo-classification-api:<version>-cuda` (CUDA
      `api`)
- Running each matrix cell in its own job isolates runner disk space for the
  large CUDA image and enables parallel builds.

## Risks / Trade-offs

- **CUDA image size and CI runner disk space** (~4–5 GB image) → Build CPU
  and CUDA in separate matrix jobs and prune unnecessary preinstalled runner
  assets if disk headroom is tight; keep `.dockerignore` strict so local
  venvs/caches never enter the build context.
- **Transient PyTorch wheel CDN stalls** → 3-attempt retry loop with backoff
  and `PIP_DEFAULT_TIMEOUT=60` in the `Dockerfile`.
- **No GPU on standard GitHub-hosted runners** → CI verifies that CUDA images
  build cleanly and start/respond on CPU (`DEVICE=cpu`), while real CUDA
  inference on the target GPU server is verified via `docker-compose.gpu.yml`
  with `DEVICE=cuda`.
- **No default `MODEL_REPO` yet** → Documented clearly in `.env.example` and
  `README.md`; startup error explains how to set `MODEL_DIR` or `MODEL_REPO`.
  A future PR adding a default `MODEL_REPO` requires no breaking change.
