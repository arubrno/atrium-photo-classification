# embeddings Specification

## Purpose
Turns images into CLIP embeddings with a named model and stores them in a
file that declares the model, so that embeddings can be computed once and
reused only with a matching classifier.

## Requirements

### Requirement: Compute embeddings of images
The `embed` command SHALL compute one embedding per readable image with
the CLIP model named by the user and write them to an embeddings file.
Input SHALL be image files, directories (searched recursively for image
files) or a list file with one image path per line. Each embedding SHALL
be L2-normalised.

#### Scenario: Directory of images
- **WHEN** the user runs `embed` on a directory with three JPEG and two
  PNG images and names a model
- **THEN** the embeddings file holds five rows, one per image, each with
  a vector of the model's dimension and unit length

#### Scenario: Unreadable image
- **WHEN** one of the input files is not a decodable image
- **THEN** that file gets no row, it is reported with its path and the
  reason, the other images are embedded and the command exits with a
  non-zero status

### Requirement: Embeddings file format
An embeddings file SHALL be a Parquet file with the columns `id` (string)
and `embedding` (list of float32). The `id` of an image SHALL be its path
relative to the input root. The file metadata SHALL record the embedding
model identifier, the vector dimension and that the vectors are
L2-normalised. Ids SHALL be unique within a file.

#### Scenario: Model is declared
- **WHEN** an embeddings file is written by `embed` with model `M`
- **THEN** reading its metadata yields the model identifier `M` and the
  dimension of the vectors

#### Scenario: Precomputed file from elsewhere
- **WHEN** a user writes a Parquet file with the required columns and
  metadata by other means
- **THEN** the tool accepts it like a file written by `embed`

### Requirement: Embeddings match the model that uses them
Every command that takes an embeddings file together with a model SHALL
refuse it, with an error naming both model identifiers, when the
embeddings file declares a different embedding model than the classifier
was trained on, or declares none. Vectors that are not unit length SHALL
be normalised before use.

#### Scenario: Mismatched model
- **WHEN** a classifier trained on model `A` gets an embeddings file
  declaring model `B`
- **THEN** the command fails before producing any output and the error
  names `A` and `B`

#### Scenario: Missing declaration
- **WHEN** an embeddings file has no embedding model in its metadata
- **THEN** the command fails and says that the model is not declared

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
