## 1. Compose

- [x] 1.1 In `docker-compose.yml`, replace the `api` mount `./models:/models:ro`
  with a long-syntax read-only bind of `${MODEL_DIR:-/dev/null}` to `/model`
  with `bind.create_host_path: false` and a comment on the fallback; add
  `MODEL_DIR: ${MODEL_DIR:+/model}` to `api.environment`. Verify with
  `docker compose --profile api config` that `MODEL_DIR=./x` gives source
  `<project>/x` and `MODEL_DIR: /model`, and that unset gives source
  `/dev/null` and `MODEL_DIR: ""`.

- [x] 1.2 Add `data/.gitkeep`, `models/.gitkeep`, `runs/.gitkeep`; change
  `.gitignore` to ignore the directories' contents but not `.gitkeep`.
  Verify with `git status` that only the three `.gitkeep` files appear and
  a file created in `runs/` stays ignored.
- [x] 1.3 Convert the `classify` mounts of `./data`, `./models`, `./runs` to
  long-syntax binds with `bind.create_host_path: false`. Verify with
  `docker compose config classify` and that a run with `./runs` renamed
  away fails with `bind source path does not exist`.

## 2. Documentation

- [x] 2.1 In `.env.example`, rewrite the model section: `MODEL_DIR` is the
  host path of the model directory (absolute or relative to the project
  directory), mounted read-only into the `api` service; example
  `# MODEL_DIR=./models/my-model`. Mark which variables Compose reads on the
  host. Verify by reading the diff.
- [x] 2.2 In `README.md`, fix the Docker paragraph and the `MODEL_DIR` row of
  the environment table (host path under Compose, local path without
  Docker). Verify by reading the diff.

## 3. Verification

- [x] 3.1 In the CPU `api` image, check that a model directory outside the
  project appears as read-only `/model` with `MODEL_DIR=/model` and the
  service looks for `/model/model.json`, and that with only `MODEL_REPO` the
  service gets an empty `MODEL_DIR` and resolves the Hub repository.
- [ ] 3.4 On the deployment server, with `MODEL_DIR` set to the host path of
  the trained model, check that `/ready` returns 200 and `/info` lists the
  model's categories.
- [x] 3.2 Set `MODEL_DIR` to a non-existent path and check that `up` fails
  with `bind source path does not exist: <host path>` and creates no
  directory.
- [x] 3.3 Run `pytest` and `openspec validate model-dir-host-path --strict`;
  both pass.
