## ADDED Requirements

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
