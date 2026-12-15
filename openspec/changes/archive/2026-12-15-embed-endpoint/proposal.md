## Why

A client that searches a photo collection by similarity (photo-to-photo
search) needs image embeddings from the same CLIP model the classifier
uses, for the images it indexes and for a photo a user uploads. The HTTP
service embeds images internally for `POST /predict` but returns only
categories, so such a client would have to install the ML stack itself.

## What Changes

- New endpoint `POST /embed`: multipart image upload in `files`, returns
  one unit-length vector per image from the classifier's embedding
  model, with the model identifier, dimension, decoding warnings and
  in-response paradata.
- Same limits, errors and statelessness as `POST /predict`: 413 over
  `MAX_UPLOAD_MB`/`MAX_IMAGES`, 422 for undecodable images or duplicate
  filenames, 503 before ready, nothing written to the server.
- README documents the endpoint.

## Capabilities

### New Capabilities

(none)

### Modified Capabilities

- `http-service`: adds the requirement for `POST /embed`.

## Impact

- `src/atrium_photo_classification/service/app.py` (new route, shared
  upload decoding with `/predict`), tests of the service, `README.md`.
- No new dependencies; no change to `/predict`, the CLI or model loading.
- Clients: first consumer is the photo-to-photo search of a separate
  web application, which keeps the vectors on its side.
