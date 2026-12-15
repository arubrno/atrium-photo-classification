## Why

The `api` image is the `base` image plus a few small web packages
(FastAPI, uvicorn, python-multipart, huggingface-hub) on top of a
multi-gigabyte PyTorch layer. Keeping two images doubles the CI matrix
and the GHCR tags and makes operators pick an image name for what is
one tool. One image that runs both the command line and the service is
simpler to build, publish and document.

## What Changes

- The `Dockerfile` builds one image with the `embed` and `service`
  extras. Its entry point stays the command line.
- The command line gets a `serve` subcommand that starts the HTTP
  service, configured by the same environment variables as before.
- **BREAKING**: CI stops publishing
  `ghcr.io/arubrno/atrium-photo-classification-api`. The service runs
  from `ghcr.io/arubrno/atrium-photo-classification` with the argument
  `serve`. The versions of the `-api` image published so far stay in
  GHCR, but its `latest` and `latest-cuda` tags stop moving at 1.1.0.
- The `HEALTHCHECK` moves from the image to the Compose `api` service,
  so that long batch runs are not reported as unhealthy.
- The Compose `api` service uses the same image as `classify` with
  `command: ["serve"]`. The `api` profile stays.
- The CI matrix shrinks from four builds to two (CPU, CUDA). Both smoke
  tests run against the one image.
- The release that ships this is 2.0.0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `container-images`: one image target instead of `base` and `api`,
  publishing of one image name, the healthcheck in Compose.
- `http-service`: the service is started with
  `atrium-photo-classification serve`.

## Impact

- `Dockerfile`, `docker-compose.yml`, `.github/workflows/docker.yml`.
- `src/atrium_photo_classification/cli.py` (new `serve` subcommand).
- `README.md`, `.env.example`; version 2.0.0 in `pyproject.toml` and
  `CITATION.cff` at release.
- Operators who pull `atrium-photo-classification-api` or run it with
  `docker run` must switch to the unified image and add `serve`.
- The Compose file needs an image of 2.0.0 or later; an older pinned
  `IMAGE_VERSION` has no `serve`.
