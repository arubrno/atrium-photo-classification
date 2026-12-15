# http-service Specification

## Purpose

Exposes photo classification as a stateless HTTP API over the existing
prediction, embedding and paradata modules so clients can classify images or
precomputed embeddings without installing the ML stack locally.

## Requirements

### Requirement: Liveness and readiness probes
The HTTP service SHALL expose `GET /health` and `GET /ready`. `GET /health`
SHALL return HTTP 200 whenever the service process is running. `GET /ready`
SHALL return HTTP 503 until both the trained classifier and its CLIP embedding
model are loaded, and HTTP 200 once both are loaded. If loading fails,
`GET /ready` SHALL remain HTTP 503.

#### Scenario: Startup before models finish loading
- **WHEN** a client requests `GET /health` and `GET /ready` while the models
  are still loading
- **THEN** `GET /health` returns HTTP 200 and `GET /ready` returns HTTP 503

#### Scenario: Models loaded
- **WHEN** both the classifier and its embedding model have loaded
- **THEN** `GET /ready` returns HTTP 200

### Requirement: Service metadata endpoint
The HTTP service SHALL expose `GET /info`. Once the service is ready,
`GET /info` SHALL return HTTP 200 JSON containing the tool name and version,
the embedding model identifier, the model's categories in model order, the
resolved compute device and precision, the classifier source (Hub repository
and revision or local directory), and the active request limits
(`max_upload_mb`, `max_images`). Before the service is ready, `GET /info`
SHALL return HTTP 503.

#### Scenario: Info on ready service
- **WHEN** a client requests `GET /info` on a ready service
- **THEN** the response is HTTP 200 JSON listing tool version, embedding
  model, categories, device, precision and limits

#### Scenario: Info before ready
- **WHEN** a client requests `GET /info` while the service is not ready
- **THEN** the response is HTTP 503

### Requirement: Environment configuration and model loading
The service SHALL read its configuration from environment variables: `PORT`
(default `8000`), `MODEL_DIR`, `MODEL_REPO`, `MODEL_REVISION`, `DEVICE`
(`auto`, `cpu` or `cuda`, default `auto`), `PRECISION` (`fp32` or `fp16`,
default `fp32`), `BATCH_SIZE` (positive integer, default `32`),
`MAX_UPLOAD_MB` (positive number, default `50`) and `MAX_IMAGES` (positive
integer, default `100`). When `MODEL_DIR` is set, the service SHALL load
`model.json` and `weights.npz` from that local directory. Otherwise, when
`MODEL_REPO` is set, the service SHALL download `model.json` and `weights.npz`
from the Hugging Face Hub repository (using `MODEL_REVISION` when set) into
the Hugging Face cache. When neither `MODEL_DIR` nor `MODEL_REPO` is set, or
when any configuration value is invalid (including `DEVICE=cuda` without a
usable CUDA device or `PRECISION=fp16` on CPU), startup SHALL fail with a
clear error.

#### Scenario: Local model directory configured
- **WHEN** the service starts with `MODEL_DIR` pointing to a trained model
  directory
- **THEN** it loads the classifier from `MODEL_DIR` without contacting the
  Hugging Face Hub and loads the model's declared embedding model

#### Scenario: Hugging Face Hub model configured
- **WHEN** the service starts with `MODEL_REPO` (and optional
  `MODEL_REVISION`) and without `MODEL_DIR`
- **THEN** it downloads `model.json` and `weights.npz` into the Hugging Face
  cache and loads the classifier and its embedding model

#### Scenario: Missing model configuration
- **WHEN** the service starts with neither `MODEL_DIR` nor `MODEL_REPO` set
- **THEN** startup fails immediately with an error stating that a model
  source must be configured

#### Scenario: Invalid configuration value
- **WHEN** the service starts with a non-positive `MAX_IMAGES` or
  `MAX_UPLOAD_MB`, or with `DEVICE=cuda` when no CUDA device is available
- **THEN** startup fails with an error naming the invalid setting

### Requirement: Predict categories from uploaded images
`POST /predict` SHALL accept multipart form uploads with one or more image
files in the `files` field and SHALL return HTTP 200 JSON containing
`predictions` and `paradata`. Each item in `predictions` SHALL contain `id`
(the uploaded filename), `category` (the highest-probability category),
`confidence` (equal to the probability of `category`), and `probabilities`
mapping every category of the model (in model order) to its probability,
summing to 1. Items in `predictions` SHALL be sorted by `id`. If any uploaded
image cannot be decoded or two uploaded files share the same filename, the
request SHALL be refused with HTTP 422.

#### Scenario: Classify multiple uploaded images
- **WHEN** a client sends `POST /predict` with two valid images `b.jpg` and
  `a.png` in `files`
- **THEN** the response is HTTP 200 JSON with `predictions` ordered `a.png`,
  `b.jpg`, each having `category`, `confidence` and probabilities for all
  categories summing to 1

#### Scenario: Corrupt image in batch
- **WHEN** a client sends `POST /predict` with one valid image and one
  corrupted file in `files`
- **THEN** the service refuses the request with HTTP 422

#### Scenario: Duplicate filenames in request
- **WHEN** a client sends `POST /predict` with two files named `photo.jpg`
- **THEN** the service refuses the request with HTTP 422

### Requirement: Predict categories from precomputed embeddings
`POST /predict` SHALL accept a single Parquet embeddings file in the
multipart `embeddings` field and SHALL classify its vectors without reading
or embedding images. The service SHALL apply the same validation rules as the
CLI: an embeddings file with no declared `embedding_model` or a different
`embedding_model` than the loaded classifier SHALL be refused with HTTP 422
naming both model identifiers. Sending both `files` and `embeddings`, or
sending neither, SHALL be refused with HTTP 422.

#### Scenario: Valid embeddings file
- **WHEN** a client sends `POST /predict` with a Parquet file in `embeddings`
  declaring the classifier's embedding model
- **THEN** the service returns HTTP 200 JSON with one prediction per row,
  sorted by `id`, without running the image embedder

#### Scenario: Embeddings from a different model
- **WHEN** a client sends `POST /predict` with a Parquet file in `embeddings`
  declaring a different embedding model (or none)
- **THEN** the service refuses the request with HTTP 422 naming the expected
  and received models

#### Scenario: Both files and embeddings sent
- **WHEN** a client sends `POST /predict` with both `files` and `embeddings`
  populated
- **THEN** the service refuses the request with HTTP 422

### Requirement: Request limits and availability errors
When the service is not ready, `POST /predict` SHALL return HTTP 503. When
the total uploaded payload exceeds `MAX_UPLOAD_MB` or the number of uploaded
image files exceeds `MAX_IMAGES`, `POST /predict` SHALL return HTTP 413
before decoding or embedding the inputs.

#### Scenario: Request before ready
- **WHEN** a client sends `POST /predict` while models are still loading
- **THEN** the service returns HTTP 503

#### Scenario: Upload size limit exceeded
- **WHEN** a client sends `POST /predict` with a payload larger than
  `MAX_UPLOAD_MB`
- **THEN** the service returns HTTP 413

#### Scenario: Image count limit exceeded
- **WHEN** a client sends `POST /predict` with more than `MAX_IMAGES` files
- **THEN** the service returns HTTP 413

### Requirement: In-response Process Run Crate paradata
Every successful `POST /predict` response SHALL include a `paradata` field
containing a self-contained Process Run Crate `CreateAction` object. The
`CreateAction` SHALL include `@type` (`CreateAction`), `@id`, `name`, an
inlined `instrument` (`SoftwareApplication` with tool name, version and
repository URL), inlined `object` entities (the model description and weights
with SHA-256, the uploaded inputs as one entity with count or size and
SHA-256 checksum without listing individual image names or contents, and the
run parameters including `embedding_model` and, when images were embedded,
`device`, `precision`, `batch_size` and library versions), `startTime`,
`endTime` and `actionStatus` (`http://schema.org/CompletedActionStatus`). The
service SHALL NOT write paradata files, prediction files or uploaded inputs
to persistent storage on the server.

#### Scenario: Paradata returned for image prediction
- **WHEN** a client classifies two images via `POST /predict`
- **THEN** the response's `paradata` is a `CreateAction` containing the tool
  version, model checksums, `device`, `precision`, `batch_size`, library
  versions and one input `Collection` entity with `collectionSize` 2 and a
  SHA-256 digest, with no filenames of individual images and no files written
  to disk

#### Scenario: Paradata returned for embeddings prediction
- **WHEN** a client classifies a Parquet file via `POST /predict`
- **THEN** the response's `paradata` is a `CreateAction` containing the tool
  version, model checksums, `embedding_model` and one input entity for the
  embeddings file with its size and SHA-256 digest, with no files written to
  disk

### Requirement: Decoding warnings in the prediction response
A successful `POST /predict` response for uploaded images SHALL contain a
`warnings` list with one item per decoding warning, each with `id` (the
uploaded filename), `code` and `message`, using the codes of the
embeddings capability. Items SHALL be sorted by `id` and then by `code`.
The list SHALL be empty when no image got a warning and for requests with
an embeddings file. Warnings SHALL NOT change the HTTP status of the
response. The response's `paradata` SHALL record the number of images per
warning code as described for run paradata, without naming images.

#### Scenario: 16-bit image uploaded
- **WHEN** a client sends `POST /predict` with a 16-bit greyscale TIFF
  `a.tif` and an 8-bit JPEG `b.jpg`
- **THEN** the response is HTTP 200 with predictions for both images,
  `warnings` holds exactly one item with `id` `a.tif` and `code`
  `bit-depth-reduced`, and `paradata` records one image with that code

#### Scenario: No warnings
- **WHEN** a client sends `POST /predict` with two 8-bit JPEGs
- **THEN** the response contains `warnings` as an empty list

#### Scenario: Embeddings request
- **WHEN** a client sends `POST /predict` with an embeddings file
- **THEN** the response contains `warnings` as an empty list

### Requirement: Embed uploaded images
`POST /embed` SHALL accept multipart form uploads with one or more image
files in the `files` field and SHALL return HTTP 200 JSON containing
`embedding_model` (the identifier of the loaded classifier's embedding
model), `dimension`, `embeddings`, `warnings` and `paradata`. Each item in
`embeddings` SHALL contain `id` (the uploaded filename) and `vector` (a
list of `dimension` floats of unit L2 length). Items SHALL be sorted by
`id`. `warnings` SHALL follow the rules for decoding warnings of
`POST /predict`. If any uploaded image cannot be decoded or two uploaded
files share the same filename, the request SHALL be refused with HTTP
422. Requests before the service is ready SHALL return HTTP 503, and
requests over `MAX_UPLOAD_MB` or `MAX_IMAGES` SHALL return HTTP 413
before decoding or embedding. `paradata` SHALL be a self-contained
Process Run Crate `CreateAction` as for `POST /predict`, recording the
embedding model, `device`, `precision`, `batch_size`, library versions
and the uploaded images as one entity with count and SHA-256 digest,
without the classifier entities and without image names. The service
SHALL NOT write the uploaded images, the vectors or the paradata to
persistent storage on the server.

#### Scenario: Embed two images
- **WHEN** a client sends `POST /embed` with two valid images `b.jpg` and
  `a.png` in `files`
- **THEN** the response is HTTP 200 JSON with `embeddings` ordered
  `a.png`, `b.jpg`, each `vector` having `dimension` floats and unit
  length, and `embedding_model` equal to the one reported by `GET /info`

#### Scenario: Same image gives the same vector as prediction
- **WHEN** a client embeds an image via `POST /embed` on the same device
  and precision as the classifier
- **THEN** the vector equals, within floating-point tolerance, the
  normalised vector the classifier receives for that image in
  `POST /predict`

#### Scenario: Corrupt image
- **WHEN** a client sends `POST /embed` with one valid image and one
  corrupted file
- **THEN** the service refuses the request with HTTP 422

#### Scenario: Limits and readiness
- **WHEN** a client sends `POST /embed` with more than `MAX_IMAGES`
  files, or while models are still loading
- **THEN** the service returns HTTP 413, or HTTP 503 respectively

#### Scenario: Nothing persisted
- **WHEN** a client embeds images via `POST /embed`
- **THEN** no file is written on the server and the response's
  `paradata` names no individual image

### Requirement: Service start command
The command line SHALL provide a `serve` subcommand that starts the HTTP
service in the foreground. `serve` SHALL take its configuration from the
same environment variables as the service (such as `MODEL_DIR`,
`MODEL_REPO`, `DEVICE`, `PORT` and the request limits) and SHALL exit
with a non-zero status and the service's error message when that
configuration is invalid. When the service dependencies are not
installed, `serve` SHALL exit with a non-zero status and an error naming
the `service` extra to install.

#### Scenario: Service started from the command line
- **WHEN** `atrium-photo-classification serve` runs with `MODEL_REPO`
  set
- **THEN** the HTTP service listens on `PORT` and answers `GET /health`

#### Scenario: Missing model configuration
- **WHEN** `atrium-photo-classification serve` runs with neither
  `MODEL_DIR` nor `MODEL_REPO` set
- **THEN** it exits with a non-zero status and an error stating that
  `MODEL_DIR` or `MODEL_REPO` is required

#### Scenario: Service extra not installed
- **WHEN** `atrium-photo-classification serve` runs in an installation
  without the `service` extra
- **THEN** it exits with a non-zero status and an error telling the user
  to install the `service` extra
