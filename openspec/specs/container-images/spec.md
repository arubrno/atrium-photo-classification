# container-images Specification

## Purpose

Packages the batch CLI and the HTTP prediction service as reproducible
multi-stage Docker images in CPU and CUDA variants, configurable via `.env`
with Docker Compose and built and published automatically in CI.

## Requirements

### Requirement: Multi-stage Dockerfile for CLI and API images
A single multi-stage `Dockerfile` based on `python:3.11-slim` SHALL build two
runnable image targets: `base` for the batch command line with exec-form
`ENTRYPOINT ["atrium-photo-classification"]`, and `api` (extending `base`)
for the HTTP service with exec-form
`ENTRYPOINT ["python", "-m", "atrium_photo_classification.service"]`,
`EXPOSE 8000`, `STOPSIGNAL SIGTERM`, and a `HEALTHCHECK` probing the service
on `PORT`. Both stages SHALL run as a non-root user and SHALL NOT bake CLIP
or classifier weights into the image; `HF_HOME` SHALL be set to
`/cache/huggingface`.

#### Scenario: Batch CLI runs in base image
- **WHEN** the `base` stage image is run with CLI arguments such as
  `--version` or `predict ...`
- **THEN** `atrium-photo-classification` executes as PID 1 under a non-root
  user

#### Scenario: HTTP service runs in api image
- **WHEN** the `api` stage image is started with `PORT` and a configured
  model
- **THEN** the FastAPI service listens on `PORT` as PID 1 under a non-root
  user, responds to `HEALTHCHECK` on `PORT`, and handles `SIGTERM` gracefully

### Requirement: CPU and CUDA build variants via build argument
The `Dockerfile` SHALL accept `ARG TORCH_INDEX_URL` defaulting to the PyTorch
CPU wheel index (`https://download.pytorch.org/whl/cpu`) and installing
PyTorch from that index before installing the package so that passing a CUDA
wheel index (such as `https://download.pytorch.org/whl/cu126`) builds a
CUDA-capable image from the same `Dockerfile`.

#### Scenario: Default CPU build
- **WHEN** the image is built without overriding `TORCH_INDEX_URL`
- **THEN** PyTorch is installed from the CPU wheel index

#### Scenario: CUDA build
- **WHEN** the image is built with `TORCH_INDEX_URL` set to a PyTorch CUDA
  wheel index
- **THEN** PyTorch is installed from that CUDA wheel index

### Requirement: Environment-driven Docker Compose and GPU overlay
`docker-compose.yml` SHALL define a `classify` service (`base` target) and an
opt-in `api` service under the `api` profile (`api` target), both mounting a
persistent `hf-cache` volume at `/cache/huggingface` and forwarding
`TORCH_INDEX_URL` and runtime settings from `.env`. `docker-compose.gpu.yml`
SHALL add NVIDIA GPU device reservations for both `classify` and `api`.
`.env.example` SHALL document both CPU and GPU setups using `TORCH_INDEX_URL`,
`COMPOSE_FILE`, image version and tag suffix, model configuration, `DEVICE`,
`PORT` and request limits so switching between CPU and GPU requires editing
only `.env`.

The image version SHALL default to `latest` both in `docker-compose.yml`
(when `IMAGE_VERSION` is unset) and in `.env.example`, so that the images
referenced by a fresh `.env` exist in GHCR in both the CPU and the GPU
preset. `.env.example` SHALL recommend pinning `IMAGE_VERSION` to a
released version for reproducible runs.

In the Compose deployment, `MODEL_DIR` in `.env` SHALL be the host path of
the trained model directory (absolute, or relative to the Compose project
directory). When it is set, the `api` service SHALL mount that directory
read-only at a fixed container path and SHALL start the service with
`MODEL_DIR` set to that container path, so the operator never writes a
container path. When it is unset or empty, the `api` service SHALL start
without `MODEL_DIR` and the service SHALL use `MODEL_REPO`. `.env.example`
and the README SHALL state that `MODEL_DIR` is a host path under Compose.

The repository SHALL contain the empty host directories `data`, `models`
and `runs` mounted by the `classify` service. Compose SHALL NOT create a
missing bind-mount source on the host for either service; a missing source
SHALL make the service fail to start with an error naming the host path.

#### Scenario: Classify writes to a fresh clone
- **WHEN** an operator clones the repository, sets `ATRIUM_UID` to their uid
  and runs a `classify` command writing to `/models` or `/runs`
- **THEN** the output is written to `./models` or `./runs`, owned by the
  operator

#### Scenario: Missing host directory
- **WHEN** a bind-mount source directory such as `./runs` does not exist and
  the operator runs `docker compose run classify ...`
- **THEN** the run fails with an error naming the missing host path and no
  directory is created

#### Scenario: CPU deployment via Compose
- **WHEN** an operator configures `.env` for CPU and runs
  `docker compose --profile api up`
- **THEN** the `api` service runs without GPU reservations and uses the
  `hf-cache` volume

#### Scenario: GPU deployment via Compose
- **WHEN** an operator sets `COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml`
  and the CUDA `TORCH_INDEX_URL` (or `-cuda` image tag suffix) in `.env`
- **THEN** Docker Compose applies the NVIDIA GPU reservation overlay to
  `classify` and `api` without editing Compose files or passing extra `-f`
  flags

#### Scenario: Default image version resolves to the latest release
- **WHEN** an operator copies `.env.example` to `.env`, selects the GPU
  preset without changing `IMAGE_VERSION`, and runs `docker compose pull`
- **THEN** Compose pulls
  `ghcr.io/arubrno/atrium-photo-classification:latest-cuda` and
  `ghcr.io/arubrno/atrium-photo-classification-api:latest-cuda`

#### Scenario: Pinned image version
- **WHEN** `.env` sets `IMAGE_VERSION=1.1.0` with the CPU preset
- **THEN** Compose uses `atrium-photo-classification:1.1.0` and
  `atrium-photo-classification-api:1.1.0`

#### Scenario: Model directory given as a host path
- **WHEN** `.env` sets `MODEL_DIR` to a host directory containing
  `model.json` and `weights.npz`, outside the project directory, and the
  operator runs `docker compose --profile api up`
- **THEN** the `api` service loads the classifier from that directory
  without the model being copied into the project, and cannot write to it

#### Scenario: Hub model without MODEL_DIR
- **WHEN** `.env` leaves `MODEL_DIR` unset and sets `MODEL_REPO`
- **THEN** the `api` service starts without `MODEL_DIR` in its environment
  and loads the classifier from the Hugging Face Hub

### Requirement: CI testing, building and GHCR publishing
A GitHub Actions workflow SHALL run the automated test suite and build both
`base` and `api` targets in both CPU and CUDA variants on pushes to `main`
and pull requests. On version tags matching `v*`, the workflow SHALL publish
both CPU and CUDA variants of both images to GHCR:
`ghcr.io/arubrno/atrium-photo-classification:<version>`,
`ghcr.io/arubrno/atrium-photo-classification:<version>-cuda`,
`ghcr.io/arubrno/atrium-photo-classification-api:<version>` and
`ghcr.io/arubrno/atrium-photo-classification-api:<version>-cuda`.

When the version contains no `-` (not a SemVer pre-release), the workflow
SHALL additionally publish the same images under the moving tags `latest`
(CPU) and `latest-cuda` (CUDA) for both images, pointing to the same
digests as the corresponding `<version>` and `<version>-cuda` tags. A
pre-release version SHALL NOT move `latest` or `latest-cuda`.

#### Scenario: Pull request verification
- **WHEN** a pull request is opened or updated
- **THEN** CI runs pytest and verifies that both `base` and `api` images
  build for both CPU and CUDA variants without publishing to GHCR

#### Scenario: Version tag release
- **WHEN** a tag `v0.2.0` is pushed
- **THEN** CI runs tests, builds both targets for CPU and CUDA, and pushes
  `atrium-photo-classification:0.2.0`,
  `atrium-photo-classification:0.2.0-cuda`,
  `atrium-photo-classification-api:0.2.0` and
  `atrium-photo-classification-api:0.2.0-cuda` to GHCR, and also
  `atrium-photo-classification:latest`,
  `atrium-photo-classification:latest-cuda`,
  `atrium-photo-classification-api:latest` and
  `atrium-photo-classification-api:latest-cuda` pointing to the same
  digests

#### Scenario: Pre-release tag
- **WHEN** a tag `v0.3.0-rc1` is pushed
- **THEN** CI pushes the `0.3.0-rc1` and `0.3.0-rc1-cuda` tags of both
  images and leaves `latest` and `latest-cuda` unchanged
