## Context

`OpenClipEmbedder` picks `cuda` if `torch.cuda.is_available()`, else
`cpu`. The device is not visible to the user nor recorded. Images are
embedded by `embed` and, when no embeddings file is given, by `train`,
`predict` and `evaluate`.

## Goals / Non-Goals

**Goals:** let the user require or forbid the GPU; record the device.

**Non-Goals:** half precision, configurable batch size, several GPUs,
Apple `mps` (can be added as another value later).

## Decisions

- **One option on all four commands**, defined next to `--out`. It is
  ignored where nothing is embedded, so a script can pass it always.
- **The backend resolves the device** (`auto` → `cuda`/`cpu`), because
  only it knows its framework; the CLI passes the requested value. A
  small pure function `resolve_device(requested, cuda_available)` holds
  the rule so it is tested without a GPU.
- **`cuda` without CUDA fails** instead of falling back: a silent CPU
  run of a large model takes hours, and the user asked for the GPU.
- **Crate parameter `device`** holds the resolved device, next to the
  library versions the crate already records. It is set only when
  images are embedded.

## Risks / Trade-offs

- GPU and CPU embeddings differ in the last digits; a classifier works
  with either. → Documented, the device is in the crate.
