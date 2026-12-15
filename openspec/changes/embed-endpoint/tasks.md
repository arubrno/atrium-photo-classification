## 1. Service

- [x] 1.1 Move upload reading, filename checks and decoding of
      `POST /predict` into a shared helper without changing its
      behaviour
- [x] 1.2 Add `POST /embed` returning `embedding_model`, `dimension`,
      sorted `embeddings` with unit-length vectors, `warnings` and
      `paradata` (embedder parameters, input collection, no classifier
      entities)

## 2. Tests

- [x] 2.1 Tests with the fake embedder: ordering, dimension, unit length,
      warnings, 413 for size and count, 422 for corrupt and duplicate
      files, 503 before ready
- [x] 2.2 Test that the `/embed` vector of an image matches the vector the
      classifier receives in `/predict`
- [x] 2.3 Test that no file is written and paradata names no image

## 3. Documentation

- [x] 3.1 Add `POST /embed` to the endpoint table and describe its
      response in `README.md`
