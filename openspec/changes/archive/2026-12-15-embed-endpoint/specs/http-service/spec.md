## ADDED Requirements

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
