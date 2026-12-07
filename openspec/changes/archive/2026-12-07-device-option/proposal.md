## Why

Embedding is the only slow step of the tool. It already runs on a GPU
when PyTorch sees one, but the user cannot choose: a GPU run cannot be
required (a CPU-only PyTorch silently falls back to the CPU and is many
times slower), and a CPU run cannot be forced (for example when the GPU
is busy or too small for a large model).

## What Changes

- New option `--device {auto,cpu,cuda}` on every command that can embed
  images (`embed`, `train`, `predict`, `evaluate`); default `auto` keeps
  the current behaviour.
- `cuda` without a usable CUDA device is an error, not a fallback.
- The run crate records the device the images were embedded on.

## Capabilities

### New Capabilities

### Modified Capabilities

- `embeddings`: the user chooses the compute device for embedding.

## Impact

- `embeddings.py` (device resolution, backend constructor), `cli.py`
  (option, crate parameter), tests, README usage.
- No change to file formats; embeddings from CPU and GPU runs of the
  same model are interchangeable (equal up to floating-point rounding).
