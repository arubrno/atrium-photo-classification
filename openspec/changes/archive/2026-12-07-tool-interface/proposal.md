## Why

The repository so far holds only a README. The content model exists as
ad-hoc scripts bound to one collection and one Immich installation; to be
reusable and publishable it needs a self-contained tool with a stable
interface: photos in, categories with confidence out, and every run
documented as paradata.

## What Changes

- New command-line tool with four commands: `embed`, `train`, `predict`,
  `evaluate`.
- `embed` computes CLIP embeddings of images with a named model and writes
  them to an embeddings file that declares the model.
- `train` fits a classifier on a labelled dataset (a manifest of images,
  labels and splits) and writes a model directory.
- `predict` returns, for each image, the most probable category, its
  confidence and the probabilities of all categories.
- `evaluate` measures a model on the test split of a dataset, optionally
  weighted.
- `predict`, `train` and `evaluate` accept either images or precomputed
  embeddings; embeddings from another model than the classifier's are
  refused.
- Every command writes its outputs into a run directory with an
  RO-Crate 1.2 (Process Run Crate 0.5) describing the run.
- Python package with tests on synthetic data only.

## Capabilities

### New Capabilities

- `embeddings`: computing image embeddings, the embeddings file format and
  the check that embeddings match a model.
- `training`: the dataset manifest format, training a classifier and the
  model directory format.
- `prediction`: classifying images or embeddings with a trained model and
  the prediction output format.
- `evaluation`: measuring a model on the test split of a dataset.
- `run-paradata`: the run directory and the RO-Crate every run writes.

### Modified Capabilities

None.

## Impact

- New code: a Python package with a command-line entry point, tests and
  `pyproject.toml`.
- New dependencies: a CLIP implementation with its deep-learning runtime
  (only for `embed`), an image library, a numerical library, a classifier
  library and a columnar file library.
- No data and no collection-specific code enter `main`; the dataset is
  built and published elsewhere.
- README gains a usage section.
