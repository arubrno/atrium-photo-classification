## Context

The repository holds a README, a licence and OpenSpec; there is no code
yet. A working prototype exists outside the repository (logistic
regression on L2-normalised CLIP embeddings, tested on a held-out split),
bound to one collection and its Immich database. The README fixes the
boundary of `main`: tool and paradata only, no data, no installation- or
collection-specific code. The tool must therefore stand on its own:
compute its own embeddings, read a generic dataset manifest and describe
its runs.

## Goals / Non-Goals

**Goals:**

- One installable Python package with one command-line entry point.
- Prediction from embeddings without the deep-learning runtime.
- Models that are safe to download and load.
- Tests that run offline on synthetic data.

**Non-Goals:**

- Choosing the final CLIP model (left to experiments; the tool takes any
  supported model by name).
- Building, splitting or publishing the dataset (branch `data`).
- Mapping categories to any collection's own classification.
- A service, API server or container image.
- Fine-tuning CLIP; only a classifier on frozen embeddings.

## Decisions

### Package and command line

`src/atrium_photo_classification/` with a `pyproject.toml` entry point
`atrium-photo-classification` and subcommands `embed`, `train`,
`predict`, `evaluate` (argparse, no extra CLI dependency). Every
subcommand takes `--out DIR` (run directory) and `--overwrite`.

Inputs: `embed` and `predict` take paths (files, directories, or
`@list.txt`); `train` and `evaluate` take `--dataset manifest.csv`. Images
or embeddings are chosen by `--embeddings FILE`; without it the tool
embeds images itself. `embed` and `train` from images need `--model`;
`predict` and `evaluate` take the embedding model from the classifier.

### Embedding backend: open_clip

open_clip covers the CLIP and SigLIP families (including multilingual
ones) by a single `name` + `pretrained` pair, which becomes the embedding
model identifier `open_clip:<name>/<pretrained>`. Alternatives: Hugging
Face transformers (wider, but model-specific preprocessing per family),
ONNX exports as in Immich (fast, but tied to someone else's export).
The identifier is namespaced so that another backend can be added later
without ambiguity.

torch, open_clip and transformers (needed by the NLLB text towers of
the multilingual models) are an optional extra (`pip install
atrium-photo-classification[embed]`); the base install covers
`predict`/`evaluate`/`train` from embeddings. The embedder is behind a
small interface so that tests use a deterministic fake embedder.

### Classifier: multinomial logistic regression

scikit-learn `LogisticRegression` on L2-normalised embeddings with
`C` (default 10), `class_weight` (`balanced` default) and `max_iter`
(default 3000) as parameters and a fixed `random_state`. Macro averages
in `evaluate` cover the categories present in the test split. This is
what the prototype validated; it is small, deterministic and its
probabilities are usable as confidence.
Alternatives (MLP, SVM with calibration) are for the `experiments`
branch.

### Model directory without pickle

`model.json` (description, see spec) + `weights.npz` with `coef` and
`intercept` as plain float arrays, loaded with `allow_pickle=False`.
Prediction computes softmax(X·coefᵀ + intercept) itself, so a model can
be loaded and used without scikit-learn's pickle. Alternative joblib was
rejected: loading a downloaded joblib file can execute code.

### Embeddings file: Parquet with key-value metadata

Columns `id` (string) and `embedding` (list<float32>); schema metadata
keys `embedding_model`, `dimension`, `normalized`. Parquet is compact,
typed and readable from any language. Alternative `.npy` + sidecar JSON
was rejected: two files that can drift apart.

### Paradata: own minimal RO-Crate writer

A module of a few dozen lines that builds the JSON-LD graph: descriptor,
root `Dataset` with `conformsTo` the Process Run Crate 0.5 profile,
`SoftwareApplication` (name, version, repository URL), one
`CreateAction` (`object`, `result`, `startTime`, `endTime`,
`actionStatus`, `error`, parameters as `PropertyValue`), `File` entities
with `sha256`. Conventions follow the ATRIUM `docs/rocrate_export.md`.
No dependency on ro-crate-py or on the ATRIUM shared modules, whose
record model does not apply here. The crate is written in a `finally`
block so a failed run still leaves one.

Inputs outside the run directory are contextual entities (`#input-…`),
not data entities, so the crate stays valid without containing them.
An image set becomes one entity (`Collection`) with `collectionSize`
and a SHA-256 over the sorted `id\tsha256(content)` lines. Error
messages stored in the crate carry no image ids; lists of ids go to the
terminal only. The root carries no `license`: the licence of a run's
outputs depends on its inputs, which the tool cannot know.

### Ids

The id of an image is its POSIX path relative to the input root (the
directory given, or the manifest's directory). The same id joins images,
embeddings, manifest rows and predictions.

## Risks / Trade-offs

- [open_clip and the CLIP weights are large downloads] → only in the
  `embed` extra; weights are cached by open_clip; the identifier pins the
  exact pretrained weights.
- [The same model name can give slightly different vectors on another
  machine or library version] → the crate records library versions; the
  model check compares identifiers, not vectors, and the README says so.
- [Logistic regression may be too weak for subtle categories (people at
  work in the field vs. events)] → kept as the baseline; alternatives are
  compared in `experiments` against the same test split.
- [Checksum over a large image set costs one extra read] → the files are
  read anyway for embedding; hash while reading.
- [Ids are file paths and may carry names from a collection into
  outputs] → outputs live in run directories, which are git-ignored; the
  crate holds no ids (only counts and checksums).

## Open Questions

- Default embedding model, if any: decided after the experiments; until
  then `--model` is required.
