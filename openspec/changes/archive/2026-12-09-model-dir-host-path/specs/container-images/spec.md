## MODIFIED Requirements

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
