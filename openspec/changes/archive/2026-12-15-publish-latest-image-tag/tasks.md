## 1. CI publishing

- [x] 1.1 In `.github/workflows/docker.yml`, compute the publish tag list
  in the metadata step: `<version><suffix>`, plus `latest<suffix>` when
  the version contains no `-`; pass it to the GHCR publish step. Verify
  by parsing the workflow (`python -c 'import yaml; yaml.safe_load(...)'`)
  and by running the tag-computation shell snippet locally for `1.2.0`
  and `1.2.0-rc1`, with and without the `-cuda` suffix.

## 2. Compose defaults

- [x] 2.1 Change the default in both image references of
  `docker-compose.yml` from `${IMAGE_VERSION:-dev}` to
  `${IMAGE_VERSION:-latest}`; verify with `docker compose config` (no
  `.env`) that both images resolve to `:latest`, and with
  `IMAGE_TAG_SUFFIX=-cuda` to `:latest-cuda`.
- [x] 2.2 In `.env.example`, set `IMAGE_VERSION=latest` and replace the
  comment with one recommending a pinned version (e.g. `1.1.0`) for
  reproducible runs; verify `docker compose --env-file .env.example
  config` resolves to `:latest`.

## 3. Documentation

- [x] 3.1 In `README.md` (HTTP service and Docker), document the
  `latest` / `latest-cuda` tags, that they follow the newest stable
  release, and that `IMAGE_VERSION` pins a version; verify no remaining
  mention of a `dev` image tag (`grep -n 'dev' README.md .env.example
  docker-compose.yml`).
