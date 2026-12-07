# atrium-photo-classification

Coarse content classification of archaeological photographs. The tool
takes photos and returns a category with a confidence for each of them.
Nothing more, nothing less.

Part of the image workflow of the [ATRIUM](https://atrium-research.eu)
project.

## Categories

| category | what the photo shows |
|---|---|
| field | excavation, trench, feature, landscape, site, fieldwork |
| object | a find or an object mainly outside the field (studio, depository) |
| personal | people who are not doing fieldwork |
| event | an event, exhibition, conference or visit |
| aerial | an aerial photograph |
| plan / map / drawing | a reproduction of a plan, map or drawing |
| reproduction (other) | a reproduction of a print, photograph or document |
| unclear | the image alone does not decide |

## Input and output

- **Input:** images (files or a directory).
- **Output:** for each image, the category and the probabilities of all
  categories.
- The tool computes the embeddings itself (CLIP), whatever the source of
  the photos. It also accepts precomputed embeddings, if they declare
  the same CLIP model the classifier was trained on; others are refused.

Every run (training, evaluation, prediction) writes its paradata as an
[RO-Crate 1.2](https://w3id.org/ro/crate/1.2) with the
[Process Run Crate 0.5](https://w3id.org/ro/wfrun/process/0.5) profile:
one `CreateAction` with the tool version, inputs, outputs and metrics.

## Usage

```sh
pip install 'atrium-photo-classification[embed]'   # with CLIP (torch)
pip install atrium-photo-classification            # from embeddings only
```

Every command writes into its own run directory (`--out`), together with
the run's `ro-crate-metadata.json`; a non-empty run directory is refused
unless `--overwrite` is given.

```sh
M=open_clip:nllb-clip-base-siglip/mrl

# embeddings of a directory of images (recursive), files or @list.txt;
# ids are paths relative to the directory, as in the manifest
atrium-photo-classification embed ds/ --model $M --out runs/emb

# train on the train split of a dataset, from images or from embeddings
atrium-photo-classification train --dataset ds/manifest.csv \
    --embeddings runs/emb/embeddings.parquet --out runs/model

# classify images (embedded with the model's CLIP) or embeddings
atrium-photo-classification predict runs/model new-photos/ --out runs/pred

# measure the model on the test split
atrium-photo-classification evaluate runs/model --dataset ds/manifest.csv \
    --out runs/eval
```

The embedding model is `<backend>:<model>`; the only backend is
`open_clip`, with `<name>/<pretrained>` as listed by
`open_clip.list_pretrained()`.

Images are embedded on a GPU when PyTorch has a usable CUDA device.
`--device cpu` forces the CPU, `--device cuda` requires the GPU and fails
without it (for example with a CPU-only PyTorch build). The run crate
records the device used. A GPU needs a CUDA build of PyTorch, installed
from the PyTorch index before the `embed` extra.

When a large model does not fit the GPU, lower `--batch-size` (default
32) or add `--precision fp16`, which halves the memory of the model and
needs `--device cuda` or a usable GPU under `auto`. Vectors are stored as
float32 either way; fp16 embeddings differ from fp32 ones only slightly,
and the run crate records the batch size and the precision.

### Formats

- **Dataset manifest:** CSV with `id`, `label`, `split` (`train` or
  `test`) and optionally `weight` (used only by `evaluate`). `id` is the
  image path relative to the manifest. The split is part of the dataset;
  the tool does not split.
- **Embeddings:** Parquet with `id` (string) and `embedding` (list of
  float32); the schema metadata declares `embedding_model`, `dimension`
  and `normalized`. Files written by other means are accepted if they
  declare the model.
- **Model:** a run directory of `train` with `model.json` (embedding
  model, categories, classifier parameters, checksum of the training
  manifest) and `weights.npz` (plain arrays; loading runs no code).
- **Predictions:** CSV with `id`, `category`, `confidence` and
  `p:<category>` for every category of the model, sorted by `id`.
  `evaluate` adds the true `label` after `id` and writes `metrics.json`
  (accuracy, per-category precision, recall, F1, macro averages,
  confusion matrix; also weighted when the manifest has `weight`).

### Embeddings must match the classifier

A classifier only understands vectors of the CLIP model it was trained
on. `predict`, `evaluate` and `train` refuse an embeddings file that
declares another model, or none. The check compares model identifiers,
not vectors: embeddings computed elsewhere (another runtime, an ONNX
export) under the same name can still differ slightly.

### Paradata

The crate of a run (RO-Crate 1.2, Process Run Crate 0.5) holds one
`CreateAction`: the tool and its version, the parameters (including the
versions of torch, open_clip and transformers when images are embedded),
the input files by name and SHA-256, the written files, the metrics of
`evaluate`, start and end time and status. A set of input images is one
entity with its size and a checksum; individual images are never listed,
so a crate can be shared without the data. A failed run still writes its
crate, with the error.

## What does not belong here

The repository is public, and `main` holds only the tool and the
paradata:

- no photos, embeddings, annotations or metadata of a particular
  collection,
- nothing tied to a particular installation (Immich, CVAT, databases),
- nothing that writes to a collection or its metadata.

The training and test dataset is published separately, with its own
RO-Crate.

## Branches

| branch | content | lifetime |
|---|---|---|
| `main` | the tool | permanent |
| `data` | building the dataset from its sources | temporary, deleted once the dataset is published |
| `experiments` | probes and comparisons of variants | temporary |

## Licence

- Code: [MIT](LICENSE).
- Dataset and trained models: CC BY-NC 4.0, because part of the training
  data (photographs from the AIS CR Digiarchiv) is under this licence.
