## Context

The publish step of `.github/workflows/docker.yml` runs once per matrix
entry (CPU/CUDA × `base`/`api`) on `v*` tags and pushes a single tag
`<version><suffix>`. Compose builds the image reference as
`${IMAGE_VERSION:-dev}${IMAGE_TAG_SUFFIX:-}`, so the CUDA preset
(`IMAGE_TAG_SUFFIX=-cuda`) must keep working with the new default.

## Goals / Non-Goals

**Goals:**
- A fresh `.env` from `.env.example` pulls an existing image in both
  presets.

**Non-Goals:**
- Publishing images from `main` (no `dev` or `edge` tag).
- Retagging already released versions; `latest` appears with the next
  release.

## Decisions

- **`latest` + suffix, not a separate variable.** Tags are `latest` and
  `latest-cuda`, so the existing `${IMAGE_VERSION}${IMAGE_TAG_SUFFIX}`
  composition works unchanged. Alternative `cuda-latest` would need a
  second variable.
- **Same push, two tags.** The publish step passes both
  `<version><suffix>` and `latest<suffix>` to one `build-push-action`
  call, so both tags point at the same digest.
- **Pre-releases excluded.** `latest` is added only when the version has
  no `-` (SemVer pre-release marker). No pre-release has been tagged yet,
  but a release candidate must not replace the stable default.
- **Default `latest` in Compose.** `${IMAGE_VERSION:-latest}` and
  `IMAGE_VERSION=latest` in `.env.example`; a comment recommends pinning
  a version for reproducible runs. A local `docker compose build` still
  works; it just tags the build as `latest`.

## Risks / Trade-offs

- [A moving tag makes runs non-reproducible] → `.env.example` and README
  recommend pinning `IMAGE_VERSION` to a version; RO-Crate paradata record
  the tool version independently of the image tag.
- [Tagging an older patch release after a newer one moves `latest`
  backwards] → accepted; releases are tagged in order. Noted here, not
  guarded in CI.
