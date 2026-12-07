## Why

Large CLIP models do not fit a small GPU: SigLIP 2 So400m at 384 px ran
out of memory on a 6 GB laptop GPU with the fixed batch of 32 images in
single precision. The user can neither lower the batch nor halve the
memory of the model.

## What Changes

- New option `--batch-size N` (default 32) on every command that can
  embed images.
- New option `--precision {fp32,fp16}` (default `fp32`); `fp16` runs the
  model in half precision and needs a CUDA device.
- The run crate records the batch size and the precision used.

## Capabilities

### New Capabilities

### Modified Capabilities

- `embeddings`: the user chooses the batch size and the precision of
  embedding.

## Impact

- `embeddings.py` (batch size argument, half precision in the open_clip
  backend), `cli.py` (options, crate parameters), tests, README usage.
- Depends on `device-option` (PR #2).
- No change to file formats: vectors are stored as float32 either way.
