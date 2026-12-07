## ADDED Requirements

### Requirement: Choose batch size and precision
Every command that embeds images SHALL accept `--batch-size` (a positive
integer, default 32) and `--precision` with the values `fp32` and
`fp16`, default `fp32`. Images SHALL be embedded in batches of at most
the given size. `fp16` SHALL run the embedding model in half precision
and SHALL fail before embedding when the device used is not a CUDA
device. The stored vectors SHALL be float32 regardless of the
precision. The run crate SHALL record `batch_size` and `precision` when
images are embedded.

#### Scenario: Smaller batch
- **WHEN** the user runs `embed --batch-size 8` on 20 images
- **THEN** the model receives batches of at most 8 images, all 20
  images get a row and the crate records `batch_size` = 8

#### Scenario: Half precision on a GPU
- **WHEN** the user runs `embed --device cuda --precision fp16`
- **THEN** the model runs in half precision, the embeddings file holds
  float32 unit vectors and the crate records `precision` = `fp16`

#### Scenario: Half precision without a GPU
- **WHEN** the user runs `embed --device cpu --precision fp16`
- **THEN** the command fails with an error saying that `fp16` needs a
  CUDA device and embeds nothing

#### Scenario: Invalid batch size
- **WHEN** the user gives `--batch-size 0`
- **THEN** the command fails with a usage error
