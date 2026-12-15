## 1. `serve` subcommand

- [ ] 1.1 Add tests (with the `service` extra installed): `serve`
  without `MODEL_DIR`/`MODEL_REPO` exits non-zero with the
  `MODEL_DIR or MODEL_REPO` error; `serve` calls the service entry point
  (patched, so no server starts); a simulated missing `service` extra
  (`ImportError` on the lazy import) exits non-zero with an error naming
  the extra.
- [ ] 1.2 Add the `serve` subcommand to `cli.py`: lazy import of the
  service entry point, `ImportError` turned into a `ToolError` naming
  the `service` extra; verify with `pytest`.

## 2. Image

- [ ] 2.1 In the `Dockerfile`, drop the `api` stage, install
  `'.[embed,service]'`, keep the command-line entry point, add
  `PORT=8000`, `GRACEFUL_SHUTDOWN_S=20`, `EXPOSE 8000` and
  `STOPSIGNAL SIGTERM`, and no `HEALTHCHECK`. Verify with a local CPU
  build: `--version`, non-root uid, `serve` without a model fails with
  the expected error, `serve` with a dummy model directory answers
  `/health`, and `docker inspect` shows no healthcheck.

## 3. Compose

- [ ] 3.1 In `docker-compose.yml`, point both services to
  `ghcr.io/arubrno/atrium-photo-classification` with the same build
  (no `target`), give `api` `command: ["serve"]` and a healthcheck
  running the probe module (30 s / 5 s / 120 s / 3). Verify with
  `docker compose --profile api config` (CPU and with
  `IMAGE_TAG_SUFFIX=-cuda`) and with `docker compose --profile api up`
  on the local build reaching `healthy`.
- [ ] 3.2 Update `.env.example` comments that mention the `api` image;
  verify `grep -n 'api' .env.example`.

## 4. CI

- [ ] 4.1 In `.github/workflows/docker.yml`, reduce the matrix to the
  CPU and CUDA variants, drop `target` and `image_name`, run both smoke
  tests against the one image (service via `serve`), scope the GHA
  cache by variant, and publish only
  `ghcr.io/<owner>/atrium-photo-classification`. Verify by parsing the
  YAML and checking `grep -n 'api' .github/workflows/docker.yml` finds
  only the service smoke test.

## 5. Documentation and version

- [ ] 5.1 In `README.md`, describe one image for both uses, `docker run
  IMAGE serve` with the `--health-cmd` flags, the replacement of the
  former `-api` image, and update the version examples; verify
  `grep -n 'classification-api' README.md` finds only the migration
  note.
- [ ] 5.2 Set version 2.0.0 in `pyproject.toml` and `CITATION.cff`;
  verify `atrium-photo-classification --version`.
