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

## Trained models

The tool ships no classifier. Trained models are published on Hugging
Face in the collection
[arubrno/atrium-photo-classification](https://huggingface.co/collections/arubrno/atrium-photo-classification);
each model card lists its categories, training data and evaluation.
Pick one and set it as `MODEL_REPO` for the HTTP service, or download it
for the command line:

```sh
hf download <repo> --local-dir models/<name>
```

## Usage

```sh
pip install 'atrium-photo-classification[embed]'    # with CLIP (torch)
pip install 'atrium-photo-classification[service]'  # with HTTP API (FastAPI)
pip install atrium-photo-classification             # from embeddings only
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

- **Dataset:** `--dataset` takes one of two forms; either way the
  split is part of the dataset and the tool does not split.
  - *Manifest:* CSV with `id`, `label`, `split` (`train` or `test`) and
    optionally `weight` (used only by `evaluate`). `id` is the image
    path relative to the manifest.
  - *Imagefolder:* a directory in the
    [Hugging Face imagefolder](https://huggingface.co/docs/datasets/image_dataset#imagefolder)
    layout: images under `train/` and `test/`, described by
    `metadata.csv` at the root or directly in a split directory, with
    `file_name` (relative to that metadata file), `label` and
    optionally `weight`; other columns (for example `license`,
    `rights_holder`) are ignored. The id of an image is its path
    relative to the directory (`train/…`), the same id that `embed`
    gives for that directory. Only `metadata.csv` and the splits `train`
    and `test` are supported. A dataset on the Hub is downloaded first:
    `hf download <repo> --repo-type dataset --local-dir ds`.
- **Images:** any file Pillow opens (JPEG, PNG, TIFF, WebP, BMP…),
  at any size. Every image is decoded to 8-bit RGB before embedding:
  16-bit samples are scaled linearly (0–65535 to 0–255, never clipped),
  32-bit integers are first limited to 0–65535, floating-point images
  are stretched from their minimum to their maximum, only the first
  frame of a multi-page file is used, CMYK is converted without colour
  management and transparency is dropped. Each of these conversions is
  reported per image as a warning with a code: `bit-depth-reduced`,
  `float-rescaled`, `first-frame-only`, `cmyk-uncalibrated`,
  `alpha-dropped`. The CLI prints them to stderr
  (`warning: <path>: <code>: <message>`); a warning never stops an
  image from being classified and does not change the exit status.
  8-bit images get no warning and are converted as plain RGB.
- **Embeddings:** Parquet with `id` (string) and `embedding` (list of
  float32); the schema metadata declares `embedding_model`, `dimension`
  and `normalized`. Files written by other means are accepted if they
  declare the model.
- **Model:** a run directory of `train` with `model.json` (embedding
  model, categories, classifier parameters, checksum of the training
  dataset in `training_manifest_sha256`) and `weights.npz` (plain
  arrays; loading runs no code). The checksum is that of the manifest
  file, or for an imagefolder the SHA-256 of the sorted lines
  `<path>\t<sha256>` of its metadata files.
- **Predictions:** CSV with `id`, `category`, `confidence` and
  `p:<category>` for every category of the model, sorted by `id`.
  `evaluate` adds the true `label` after `id` and writes `metrics.json`
  (accuracy, per-category precision, recall, F1, macro averages,
  confusion matrix; also weighted when the dataset has `weight`).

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
entity with its size and a checksum, and so is a dataset directory (its
metadata files); individual images are never listed,
so a crate can be shared without the data. Decoding warnings are
recorded as counts of images per code (`decoding_warnings:<code>`),
also without naming the images. A failed run still writes its
crate, with the error.

## Docker and HTTP API

One multi-stage `Dockerfile` builds two images, each published to GHCR in
CPU (`:<version>`) and CUDA (`:<version>-cuda`) variants:

| image | stage | entry point | purpose |
|---|---|---|---|
| `ghcr.io/arubrno/atrium-photo-classification:<version>` | `base` | `atrium-photo-classification` | batch CLI |
| `ghcr.io/arubrno/atrium-photo-classification-api:<version>` | `api` | `python -m atrium_photo_classification.service` | HTTP service |

No weights are baked into the images. Both CLIP and the trained classifier
are cached in `/cache/huggingface` (`hf-cache` volume).

Copy `.env.example` to `.env` to choose CPU or GPU (`TORCH_INDEX_URL`,
`IMAGE_TAG_SUFFIX`, `COMPOSE_FILE`, `DEVICE`) and set the classifier
(required, there is no default) via `MODEL_REPO`, a model from
[Trained models](#trained-models), with optional `MODEL_REVISION`, or
via `MODEL_DIR`. Under Compose, `MODEL_DIR` is the host path of the
model directory (absolute or relative to the repository); Compose mounts
it read-only into the `api` service. Set `ATRIUM_UID` to your uid (`id -u`) so the `classify` service
can write to `./data`, `./models` and `./runs`, which ship empty with the
repository:

```sh
cp .env.example .env
# Edit .env: set MODEL_REPO or MODEL_DIR (see Trained models),
# and the GPU preset if using NVIDIA
docker compose --profile api up -d
until curl -fsS localhost:8000/ready; do sleep 5; done
curl -sS -X POST localhost:8000/predict -F "files=@photo.jpg"
```

Batch CLI runs use the `classify` service:

```sh
docker compose run --rm classify predict /models/my-model /data/photos \
    --out /runs/pred
```

### HTTP endpoints

| method | path | behaviour |
|---|---|---|
| `GET` | `/health` | liveness; 200 while the process runs |
| `GET` | `/ready` | 503 until classifier and CLIP are loaded, then 200 |
| `GET` | `/info` | tool version, embedding model, categories, device and limits |
| `POST` | `/predict` | multipart `files` (images) or `embeddings` (Parquet) -> JSON |

`POST /predict` returns `predictions` (sorted by `id`, with `category`,
`confidence` and `probabilities` for all categories), `warnings` (image
decoding warnings as `id`, `code`, `message`, sorted by `id` and `code`;
empty for an embeddings file) and `paradata` (a
self-contained Process Run Crate `CreateAction` with inlined `instrument`
and `object` entities). The service writes nothing on the server.

### Service environment variables

| variable | default | notes |
|---|---|---|
| `MODEL_DIR` | *(unset)* | trained model directory (overrides `MODEL_REPO`); a host path under Compose |
| `MODEL_REPO` | *(unset)* | Hugging Face Hub repository with `model.json` and `weights.npz` |
| `MODEL_REVISION` | *(unset)* | optional Hub branch, tag or commit |
| `PORT` | `8000` | HTTP listen port and container healthcheck port |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `PRECISION` | `fp32` | `fp32` or `fp16` (`fp16` requires CUDA) |
| `BATCH_SIZE` | `32` | embedding batch size |
| `MAX_UPLOAD_MB` | `50` | maximum total uploaded payload per request (over -> 413) |
| `MAX_IMAGES` | `100` | maximum image files per request (over -> 413) |

Startup fails immediately if neither `MODEL_DIR` nor `MODEL_REPO` is set.
Oversized requests return 413, invalid images or mismatched embeddings
return 422, and calls before readiness return 503.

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
