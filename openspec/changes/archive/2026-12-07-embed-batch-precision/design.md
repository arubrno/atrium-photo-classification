## Context

`embed_images` cuts images into batches of the module constant `BATCH`
(32). `OpenClipEmbedder` loads the model in float32 on the device chosen
by `--device`.

## Goals / Non-Goals

**Goals:** fit large models on small GPUs; record the settings.

**Non-Goals:** automatic batch size search, bfloat16, CPU half
precision, mixed precision via autocast.

## Decisions

- **Batch size is an argument of `embed_images`**, the constant stays
  as its default. Options are defined next to `--device`, on all four
  commands.
- **`fp16` casts the whole model** (`model.half()`) and the input
  batch; the output is cast back to float32 before normalisation. This
  halves the memory of the weights too, which autocast would not.
  Inference-only CLIP in fp16 is common practice; the difference to
  fp32 is in the third decimal of cosine similarity at worst.
- **`fp16` on the CPU is an error**: PyTorch CPU half precision is slow
  or unsupported for some layers, and the option exists for GPU memory.
  The check is part of `resolve_device`'s rule set
  (`check_precision(precision, device)`), testable without a GPU.
- **Crate parameters `batch_size` and `precision`**, set together with
  `device`. Batch size does not change results (up to rounding); it is
  recorded for reproducing run time and memory.

## Risks / Trade-offs

- fp16 and fp32 embeddings of the same model differ slightly; a
  classifier trained on one works on the other, but the crate is the
  only place that tells them apart. → Documented in the README.
