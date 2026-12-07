## 1. Package skeleton

- [x] 1.1 Add `pyproject.toml` (package `atrium-photo-classification`,
  Python ≥ 3.11, base dependencies numpy, pillow, pyarrow, scikit-learn;
  extra `embed` with torch and open_clip; extra `test` with pytest) and
  verify `pip install -e .[test]` succeeds in a fresh venv
- [x] 1.2 Add `src/atrium_photo_classification/` with the
  `atrium-photo-classification` entry point and empty subcommands
  `embed`, `train`, `predict`, `evaluate`; verify
  `atrium-photo-classification --help` lists all four
- [x] 1.3 Add test fixtures that generate synthetic images, a manifest
  and a deterministic fake embedder; verify a smoke test runs with pytest

## 2. Run directory and paradata

- [x] 2.1 Implement the run directory (refuse non-empty without
  `--overwrite`) and verify with a test
- [x] 2.2 Implement the RO-Crate writer (descriptor, root with profile,
  software, CreateAction, files with SHA-256, input entities, image-set
  entity) and verify with tests that every file is in `hasPart`, no image
  is listed and a failed run writes status failed with the error
- [x] 2.3 Validate a generated crate against the RO-Crate 1.2 rules used
  here (descriptor, root, `hasPart` reachability) in a test

## 3. Embeddings

- [x] 3.1 Implement image discovery (files, recursive directories,
  `@list`) with relative POSIX ids and verify with a test on a nested
  synthetic tree
- [x] 3.2 Implement the embeddings file writer and reader with metadata
  and unit-length normalisation; verify round trip and duplicate-id
  rejection in tests
- [x] 3.3 Implement the model check (missing or mismatched declaration)
  and verify both errors in tests
- [x] 3.4 Implement the open_clip embedder and the `embed` command
  (unreadable images reported, non-zero exit); verify with the fake
  embedder in tests and once manually with a real model on a few
  synthetic images

## 4. Training

- [x] 4.1 Implement manifest reading and validation and verify each
  error case of the spec in tests
- [x] 4.2 Implement `train` (from images or embeddings, missing ids
  listed) and the model directory (`model.json`, `weights.npz`); verify
  that two runs give identical weights and that loading uses no pickle

## 5. Prediction and evaluation

- [x] 5.1 Implement prediction from the stored weights (softmax) and the
  `predict` command and output CSV; verify columns, order, probabilities
  summing to 1 and agreement with scikit-learn's `predict_proba` in tests
- [x] 5.2 Implement `evaluate` with unweighted and weighted metrics and
  the confusion matrix; verify against hand-computed values on a small
  synthetic test split

## 6. Documentation

- [x] 6.1 Add a usage section to README (install, the four commands,
  formats, model check) and verify the examples run on the synthetic
  fixtures
