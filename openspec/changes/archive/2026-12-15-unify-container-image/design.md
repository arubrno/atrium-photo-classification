## Context

The `Dockerfile` has a `base` stage (command line, `[embed]` extra) and
an `api` stage that adds the `[service]` extra, switches the entry point
to `python -m atrium_photo_classification.service` and adds a
`HEALTHCHECK`. CI builds the four combinations of target and variant
and publishes two image names. The service itself is configured only by
environment variables.

## Goals / Non-Goals

**Goals:**

- One image name and two builds (CPU, CUDA) per release.
- The same image runs the command line and the service, chosen by its
  arguments.

**Non-Goals:**

- Changing the service's configuration, endpoints or behaviour.
- Deleting published `-api` versions from GHCR.
- Splitting the CPU and CUDA variants differently.

## Decisions

### `serve` subcommand, entry point stays the command line

The image keeps `ENTRYPOINT ["atrium-photo-classification"]`; the
service runs as `docker run IMAGE serve`, in Compose as
`command: ["serve"]`.

Alternatives considered: an entry point that starts the service, with
the command line reached through `--entrypoint` (awkward for batch
work); an entry point that starts the service without arguments and the
command line with them (implicit, and `docker run IMAGE` would start a
server instead of printing help).

`serve` takes no options; it calls the existing service entry point,
which reads the environment. It imports the service package lazily, so
that the command line works without the `service` extra; the
`ImportError` becomes a `ToolError` naming the extra.
`python -m atrium_photo_classification.service` keeps working.

### Healthcheck in Compose, not in the image

A `HEALTHCHECK` in the image would also run in batch containers and mark
runs longer than the start period plus three intervals (about 3.5
minutes) as unhealthy. The `api` Compose service defines the same probe
(`python -m atrium_photo_classification.service.healthcheck`, interval
30 s, timeout 5 s, start period 120 s, 3 retries). The README shows the
`--health-cmd` flags for a plain `docker run ... serve`.

### Single stage, both extras in one install

The `Dockerfile` installs `'.[embed,service]'` in one `pip install`
layer; the `api` stage is removed. The service packages are a few
megabytes next to PyTorch.

### CI

The matrix drops `target` and `image_name`: two jobs (CPU, CUDA), each
building the one image, running the command-line smoke test and then
the service smoke test (fail-fast without a model, `/health` with a
dummy model directory, the healthcheck probe, `SIGTERM`) with `serve`.
The GHA cache scope becomes the variant alone.

### Version 2.0.0

Dropping an image name breaks `docker run` and `image:` references to
`-api`, so the release is a major version.

## Risks / Trade-offs

- [`-api:latest` stays at 1.1.0 and users who keep pulling it miss
  updates silently] -> Release notes and README name the replacement;
  the `-api` package description in GHCR can point to it.
- [Batch image grows by the service packages] -> A few megabytes on a
  multi-gigabyte image; accepted.
- [Plain `docker run ... serve` has no healthcheck unless the operator
  adds one] -> README documents the flags; Compose, the documented
  deployment, has it.
