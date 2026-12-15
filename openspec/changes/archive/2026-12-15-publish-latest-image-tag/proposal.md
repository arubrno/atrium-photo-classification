## Why

`docker compose pull` on a fresh `.env` fails with "manifest unknown":
Compose and `.env.example` default `IMAGE_VERSION` to `dev`, a tag that CI
never publishes to GHCR. Operators need a default that resolves to the
newest release without looking up the version number.

## What Changes

- On a release tag `v*`, CI also publishes the moving tags `latest` (CPU)
  and `latest-cuda` (CUDA) for both images, next to `<version>` and
  `<version>-cuda`. Pre-release tags (containing `-`, e.g. `v1.2.0-rc1`)
  do not move `latest`.
- `docker-compose.yml` and `.env.example` default `IMAGE_VERSION` to
  `latest` instead of `dev`; `.env.example` recommends pinning a version
  for reproducible runs.
- The README documents the `latest` and `latest-cuda` tags.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `container-images`: GHCR publishing adds the `latest` and `latest-cuda`
  tags; the Compose deployment defaults to the `latest` image.

## Impact

- `.github/workflows/docker.yml` (publish step).
- `docker-compose.yml`, `.env.example`, `README.md`.
- `latest` appears in GHCR only after the next release tag; until then
  operators pin a published version (e.g. `IMAGE_VERSION=1.1.0`).
