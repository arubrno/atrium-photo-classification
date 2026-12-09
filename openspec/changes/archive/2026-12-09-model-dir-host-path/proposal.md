## Why

With Docker Compose, `.env` is read both by Compose on the host and, through
`env_file`, by the `api` container. `MODEL_DIR` is consumed only inside the
container, so it must be a container path, while the documentation ("local
directory mounted under `/models`") reads naturally as a host path. Operators
who set the host path get `MODEL_DIR does not exist` and must copy the model
into `./models`.

## What Changes

- In the Compose deployment, `MODEL_DIR` in `.env` becomes the **host** path
  of the trained model directory (absolute, or relative to the Compose
  project directory).
- The `api` service bind-mounts that directory read-only at a fixed
  container path and passes the container path to the service as
  `MODEL_DIR`; the operator never writes a container path.
- When `MODEL_DIR` is unset, the `api` service receives no `MODEL_DIR` and
  loads the model from `MODEL_REPO` as before.
- `./models` is no longer the way to provide a model to the `api` service.
  It stays mounted in the `classify` service for training output and CLI
  arguments.
- `./data`, `./models` and `./runs` ship as empty directories in the
  repository, so after a clone they exist and belong to the cloning user;
  the `classify` service no longer lets Docker create them as root (which
  made them unwritable for `ATRIUM_UID`) and fails clearly when one is
  missing.
- **BREAKING** (deployment only): a `.env` with a container path such as
  `MODEL_DIR=/models/my-model` must be changed to the host path, e.g.
  `MODEL_DIR=./models/my-model`.
- `.env.example` and `README.md` state explicitly which variables are read by
  Compose on the host and that `MODEL_DIR` is a host path under Compose and a
  local path when the service runs without Docker.

## Capabilities

### New Capabilities

### Modified Capabilities
- `container-images`: the Compose requirement gains the host-path
  `MODEL_DIR` mount for the `api` service and host directories that Docker
  never creates.

## Impact

- `docker-compose.yml` (`api` and `classify` volumes, `api` environment),
  `.env.example`, `README.md`, `.gitignore`, new `data/.gitkeep`,
  `models/.gitkeep`, `runs/.gitkeep`.
- No change to the Python service: it still reads `MODEL_DIR` as a local
  path (`http-service` spec unchanged).
- Existing deployments using a container path in `MODEL_DIR` must update
  `.env`.
