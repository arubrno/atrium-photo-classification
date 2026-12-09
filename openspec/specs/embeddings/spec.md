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
files) or a list file with one image path per line. A directory search
SHALL skip every file and directory whose name starts with `.`, at any
depth below the given directory; an image file or list entry given
explicitly SHALL be used even if its name starts with `.`. Each
embedding SHALL be L2-normalised.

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

#### Scenario: Hidden entries in a directory
- **WHEN** the user runs `embed` on a directory with two images, an image
  `.hidden.jpg` and an image inside a subdirectory `.cache/`
- **THEN** the embeddings file holds two rows, for the two visible
  images only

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

### Requirement: Decode images to 8-bit RGB without clipping
Every command that reads images, and the HTTP service, SHALL decode each
image to 8-bit RGB before embedding as follows:

- 8-bit images (including bilevel, palette, greyscale and RGB) SHALL be
  converted as before.
- Integer images with 16 bits per sample SHALL be scaled linearly so that
  0 maps to 0 and 65535 maps to 255; values SHALL NOT be clipped at 255.
- 32-bit integer images SHALL be treated as 16-bit data: values SHALL be
  limited to 0–65535 and then scaled as 16-bit images.
- Floating-point images SHALL be rescaled linearly from their minimum to
  their maximum value onto 0–255; an image with a single value SHALL
  become black.
- Of a file with more than one frame or page, only the first SHALL be
  used.
- CMYK images SHALL be converted to RGB without colour management.
- An alpha channel or palette transparency SHALL be discarded.

The SHA-256 digest of an image SHALL remain the digest of the original
bytes.

#### Scenario: 16-bit greyscale TIFF
- **WHEN** a 16-bit greyscale image with values spread over 0–65535 is
  decoded
- **THEN** the resulting image uses the full 0–255 range in proportion
  to the original values, and a pixel of value 32768 becomes 128 rather
  than 255

#### Scenario: 8-bit image unchanged
- **WHEN** an 8-bit greyscale or RGB image is decoded
- **THEN** the result is identical to the result before this change, and
  its embedding does not change

#### Scenario: Floating-point image
- **WHEN** a floating-point image with values from 0.2 to 0.8 is decoded
- **THEN** 0.2 becomes 0 and 0.8 becomes 255

### Requirement: Report conversions that alter the image
Decoding SHALL report, per image, every conversion that changes or may
change what the model sees, as a warning with a stable code and a
human-readable message. The codes SHALL be:

- `bit-depth-reduced`: an integer image with more than 8 bits per sample
  was scaled to 8 bits; the message SHALL say when 32-bit values outside
  0–65535 were limited.
- `float-rescaled`: a floating-point image was rescaled; the message
  SHALL give the original minimum and maximum.
- `first-frame-only`: the file has more than one frame or page; the
  message SHALL give their number.
- `cmyk-uncalibrated`: a CMYK image was converted without colour
  management.
- `alpha-dropped`: an alpha channel or transparency was discarded.

An image MAY get more than one warning. Warnings SHALL NOT make an image
unreadable: the image SHALL be embedded and classified. The `embed` and
`predict` commands SHALL print each warning to stderr with the image path
and code, and SHALL NOT change their exit status because of warnings.

#### Scenario: Warning on the command line
- **WHEN** the user runs `predict` on a directory containing one 16-bit
  TIFF and two 8-bit JPEGs
- **THEN** all three images are classified, stderr has one line naming
  the TIFF and `bit-depth-reduced`, and the command exits with status 0

#### Scenario: Multi-page TIFF
- **WHEN** a TIFF with three pages is decoded
- **THEN** only the first page is embedded and the image gets a
  `first-frame-only` warning saying that the file has 3 frames

#### Scenario: Plain 8-bit JPEG
- **WHEN** an 8-bit RGB JPEG is decoded
- **THEN** it gets no warning
