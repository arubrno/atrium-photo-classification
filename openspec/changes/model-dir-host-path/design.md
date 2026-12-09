## Context

The `api` service gets `.env` twice: Compose interpolates it on the host
(`PORT`, `COMPOSE_FILE`, `IMAGE_TAG_SUFFIX`) and `env_file` passes it into the
container, where the service reads `MODEL_DIR` as a local path. The only
model mount is `./models:/models:ro`. See proposal.md - Why.

## Goals / Non-Goals

**Goals:**
- `MODEL_DIR` in `.env` is a host path; Compose translates it.
- Misconfiguration fails at `docker compose up` with the host path in the
  message.
- `MODEL_REPO`-only deployments keep working unchanged.

**Non-Goals:**
- Changing the Python service or its `MODEL_DIR` semantics.
- Serving several models (one instance or several).
- Mounting `MODEL_DIR` into the `classify` service (CLI takes the model as
  an argument under `/models`).

## Decisions

**Fixed container path `/model`, set via `environment`.** The `api` service
gets `MODEL_DIR: ${MODEL_DIR:+/model}`. `environment` takes precedence over
`env_file`, so the host path never reaches the service. When `MODEL_DIR` is
unset the value is empty, which the service treats as unset and falls back
to `MODEL_REPO`. `/model` (singular, not under `/models`) avoids confusion
with `./models` used by `classify`. Alternative: a separate variable such as
`MODEL_HOST_DIR` – rejected, it adds a second name for the same thing.

**Long-syntax bind with `create_host_path: false`.** Verified with Compose
v5.8: both the short syntax and the long syntax with the default create a
missing host directory as root, so a typo yields an empty `/model` and an
error naming the container path. With `create_host_path: false`,
`docker compose up` fails with `bind source path does not exist: <host
path>`.

**Fallback source `/dev/null` when `MODEL_DIR` is unset.** A bind mount
cannot be omitted conditionally in one Compose file. `/dev/null` always
exists, mounts read-only and is ignored because `MODEL_DIR` is empty
(verified). Alternatives: fallback `./models` – fails when the directory
does not exist, which is the normal state for a Hub-only deployment; an
extra overlay file enabled via `COMPOSE_FILE` – one more thing to configure,
the original problem in another form.

**Ship `data/`, `models/`, `runs/` in the repository and never let Docker
create them.** Missing bind sources are created by the Docker daemon as
root; `user:`/`ATRIUM_UID` applies only to the container process, so there
is no way to have Compose create them as the operator. Empty directories
with `.gitkeep` (`.gitignore` keeps ignoring their contents) exist after a
clone and belong to the cloning user. `classify` mounts them with
`create_host_path: false` as a guard if one is deleted. Alternative: README
`mkdir -p` step only – easy to miss, and the failure mode (root-owned
directory, permission denied inside the container) is what happened on the
first deployment.

**Drop `./models` from `api`.** Nothing reads it once the model comes
through `/model`.

## Risks / Trade-offs

- [`/dev/null` fallback looks odd in `docker-compose.yml`] → a comment
  explaining it next to the mount.
- [Existing `.env` with `MODEL_DIR=/models/x` now fails at `up` because
  `/models/x` does not exist on the host] → the error names the path;
  README and `.env.example` show the host form; called out as BREAKING.
- [`/dev/null` bind on Docker Desktop for macOS/Windows untested] →
  deployment target is Linux; note it if a report comes in.

## Migration Plan

Replace a container path in `.env` (`MODEL_DIR=/models/my-model`) with the
host path (`MODEL_DIR=./models/my-model` or an absolute path), then
`docker compose --profile api up -d`. Rollback: revert the Compose file and
restore the container path.
