## ADDED Requirements

### Requirement: Choose the compute device
Every command that embeds images SHALL accept `--device` with the values
`auto`, `cpu` and `cuda`, default `auto`. `auto` SHALL use a CUDA device
when one is usable and the CPU otherwise; `cpu` SHALL use the CPU; `cuda`
SHALL use a CUDA device and fail before embedding when none is usable.
The run crate SHALL record the device actually used as the parameter
`device`. The option SHALL have no effect on runs that embed no images.

#### Scenario: Forced CPU
- **WHEN** the user runs `embed --device cpu` on a machine with a GPU
- **THEN** the images are embedded on the CPU and the crate records
  `device` = `cpu`

#### Scenario: GPU required but missing
- **WHEN** the user runs `embed --device cuda` and PyTorch has no usable
  CUDA device
- **THEN** the command fails with an error naming the missing CUDA
  device, embeds nothing and exits with a non-zero status

#### Scenario: Automatic choice
- **WHEN** the user runs `embed` without `--device` on a machine where
  PyTorch has a usable CUDA device
- **THEN** the images are embedded on the GPU and the crate records
  `device` = `cuda`

#### Scenario: Precomputed embeddings
- **WHEN** the user runs `predict --embeddings FILE --device cuda` on a
  machine without a GPU
- **THEN** the command does not fail on the device, because no image is
  embedded
