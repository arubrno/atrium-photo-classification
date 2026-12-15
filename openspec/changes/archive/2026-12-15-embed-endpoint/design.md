## Context

The service already decodes uploads, embeds them with the classifier's
CLIP model under an inference lock and builds paradata for
`POST /predict`. The first client, a photo-to-photo search in a separate
web application, needs the vectors themselves: for the images it
indexes (in batches) and for a single uploaded query photo.

## Goals / Non-Goals

**Goals:** return vectors of the classifier's embedding model over
HTTP, with the same limits, errors and statelessness as `/predict`.

**Non-Goals:** storing vectors or running similarity search in the
service; an embedding-only mode without a classifier; test-time
augmentation (rotations) – the client sends rotated copies if it needs
them; a binary response format.

## Decisions

- **Model = the classifier's embedding model.** No separate
  `EMBEDDING_MODEL` setting: one loaded model, one memory footprint,
  and a client that compares vectors with `/info` knows which model
  produced them. Alternative (an embedding-only service without a
  classifier) is postponed until someone needs it.
- **JSON floats.** A batch of 32 vectors of 1024 floats is ~0.7 MB of
  JSON, small next to the uploaded images. Parquet or base64 would add
  a parsing dependency on the client.
- **Unit length.** Vectors are L2-normalised, as in embeddings files,
  so the client can rank by dot product.
- **Shared upload path.** The bounded reading, filename checks and
  decoding of `/predict` move into one helper used by both routes, so
  limits cannot drift apart.
- **Paradata without classifier.** The crate records the embedding model
  and embedder parameters; the classifier's files are not used and are
  not listed.

## Risks / Trade-offs

- Clients may treat `/embed` as a bulk embedding service. → The same
  `MAX_IMAGES`/`MAX_UPLOAD_MB` limits and the inference lock apply; bulk
  runs belong to the CLI.
- A classifier retrained on another CLIP model changes the vector space.
  → `embedding_model` in every response; the client must re-embed when
  it changes.
