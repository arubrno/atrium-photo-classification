# atrium-photo-classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021554.svg)](https://doi.org/10.5281/zenodo.25021554)

Coarse content classification of archaeological photographs. The tool
takes photos and returns a category with a confidence for each of them.

It computes CLIP image embeddings and classifies them with a trained
linear classifier. The categories are those of the model you use; the
published models are listed under [Models](#models). Every run writes
its paradata as an [RO-Crate](#paradata).

Part of the image workflow of the [ATRIUM](https://atrium-research.eu)
project.

## Installation

The tool needs Python 3.11 or newer. Install it from GitHub:

```sh
R=git+https://github.com/arubrno/atrium-photo-classification@v2.0.0
pip install "atrium-photo-classification[embed] @ $R"    # classify photos
pip install "atrium-photo-classification[service] @ $R"  # + HTTP service
pip install "atrium-photo-classification @ $R"           # embeddings only
```

The `embed` extra brings PyTorch and open_clip. For a GPU, install a
CUDA build of PyTorch from the
[PyTorch index](https://pytorch.org/get-started/locally/) first.

Without installing anything, use the
[Docker images](#http-service-and-docker).

## Models

The tool ships no classifier. Trained models are published on Hugging
Face in the collection
[arubrno/atrium-photo-classification](https://huggingface.co/collections/arubrno/atrium-photo-classification).
Each model card lists the categories, the training data, the evaluation
and the CLIP model the classifier was trained on; the tool loads that
CLIP model itself.

A model is a directory with `model.json` (CLIP model, categories,
classifier parameters, checksum of the training dataset) and
`weights.npz` (plain arrays; loading runs no code). The command line
reads a downloaded directory, the HTTP service also a Hub repository.

## Usage

Every command writes into its own run directory (`--out`), together with
the paradata of the run (`ro-crate-metadata.json`). A non-empty run
directory is refused unless `--overwrite` is given.

### Classify photos

```sh
hf download arubrno/atrium-photo-classification-coarse \
    --local-dir models/coarse
atrium-photo-classification predict models/coarse photos/ --out runs/pred
```

Inputs are image files, directories (searched recursively, skipping
hidden files and directories) or `@list.txt` with one path per line.
`runs/pred/predictions.csv` has one row per image: `id` (its path,
relative to an input directory), `category`, `confidence` (the
probability of that category) and `p:<category>` for every category of
the model.

Confidence lets you trade coverage for accuracy: keep confident
predictions and review the rest by hand. The model card shows the
accuracy at each threshold.

### Measure a model

```sh
atrium-photo-classification evaluate models/coarse --dataset ds/ \
    --out runs/eval
```

`evaluate` classifies the `test` split of a [dataset](#datasets) and
writes the predictions with the true `label`, and `metrics.json`:
accuracy, precision, recall and F1 per category, macro averages and the
confusion matrix (also weighted when the dataset has `weight`).

### Train a model

```sh
CLIP=open_clip:PE-Core-L-14-336/meta
atrium-photo-classification embed ds/ --model $CLIP --out runs/emb
atrium-photo-classification train --dataset ds/ \
    --embeddings runs/emb/embeddings.parquet --out runs/model
atrium-photo-classification evaluate runs/model --dataset ds/ \
    --embeddings runs/emb/embeddings.parquet --out runs/eval
```

`train` fits a multinomial logistic regression on the `train` split
(`--C`, default 10; `--class-weight`, default `balanced`; `--max-iter`,
default 3000). Computing the embeddings once with `embed` saves
embedding the images again for `evaluate`; `train --model $CLIP`
without `--embeddings` embeds the images itself.

The CLIP model is `open_clip:<name>/<pretrained>`, as listed by
`open_clip.list_pretrained()`. The example uses the CLIP model of
`atrium-photo-classification-coarse`.

### Datasets

`--dataset` takes one of two forms. Either way the split is part of
the dataset; the tool does not split. Hidden files and directories in a
dataset directory (such as the `.cache/` that `hf download --local-dir`
leaves) are ignored.

- **Imagefolder:** a directory in the
  [Hugging Face imagefolder](https://huggingface.co/docs/datasets/image_dataset#imagefolder)
  layout: images under `train/` and `test/`, described by `metadata.csv`
  at the root or in each split directory, with `file_name` (relative to
  that metadata file), `label` and optionally `weight`. Other columns
  (for example `license`, `rights_holder`) are ignored. The id of an
  image is its path relative to the directory (`train/…`), the same id
  that `embed` gives for that directory. A dataset on the Hub is
  downloaded first:
  `hf download <repo> --repo-type dataset --local-dir ds`.
- **Manifest:** a CSV with `id` (the image path relative to the
  manifest), `label`, `split` (`train` or `test`) and optionally
  `weight` (used only by `evaluate`).

### GPU and memory

Images are embedded on a GPU when PyTorch has a usable CUDA device.
`--device cpu` forces the CPU; `--device cuda` requires the GPU and fails
without it. When a large CLIP model does not fit the GPU, lower
`--batch-size` (default 32) or add `--precision fp16`, which halves the
memory of the model and needs a GPU. Vectors are stored as float32
either way; fp16 embeddings differ from fp32 ones only slightly.

## HTTP service and Docker

One image, `ghcr.io/arubrno/atrium-photo-classification`, runs both the
command line and the HTTP service; it is published to GHCR in CPU
(`:<version>`) and CUDA (`:<version>-cuda`) variants. Its arguments are
those of the command line; `serve` starts the HTTP service
(`atrium-photo-classification serve` outside Docker, with the `service`
extra). Up to 1.1.0 the service was a separate image,
`atrium-photo-classification-api`, which is no longer published: use
this image with `serve` instead.

Each release is also tagged `latest` (CPU) and `latest-cuda` (CUDA),
which follow the newest stable release; pre-releases do not move them.
Compose uses `latest` unless `IMAGE_VERSION` in `.env` pins a version
(e.g. `2.0.0`), which keeps runs reproducible. The Compose file needs
2.0.0 or later.

No weights are baked into the images; CLIP and the classifier are
downloaded on first use and cached in the `hf-cache` volume.

```sh
cp .env.example .env
# Edit .env: set MODEL_REPO (or MODEL_DIR) and, with an NVIDIA GPU,
# the GPU preset
docker compose --profile api up -d
until curl -fsS localhost:8000/ready; do sleep 5; done
curl -sS -X POST localhost:8000/predict -F "files=@photo.jpg"
```

In `.env`, the classifier is required and has no default. Set
`MODEL_REPO` to a model from [Models](#models) (for example
`arubrno/atrium-photo-classification-coarse`), optionally pinned by
`MODEL_REVISION`, or `MODEL_DIR` to a downloaded model directory on the
host (absolute or relative to the repository; Compose mounts it
read-only). The GPU preset needs the NVIDIA Container Toolkit. On Linux,
set `ATRIUM_UID` to your uid (`id -u`) so that the command line can
write to `./data`, `./models` and `./runs`.

The command line runs in the `classify` service, with `./data`,
`./models` and `./runs` mounted as `/data`, `/models` and `/runs`:

```sh
docker compose run --rm classify predict /models/coarse /data/photos \
    --out /runs/pred
```

Without Compose, the service runs with `docker run` and `serve`. The
image has no healthcheck, so that long batch runs are not reported as
unhealthy; Compose adds one to the `api` service, and `docker run` takes
it as flags:

```sh
docker run -d -p 8000:8000 \
    -e MODEL_REPO=arubrno/atrium-photo-classification-coarse \
    --health-cmd "python -m atrium_photo_classification.service.healthcheck" \
    --health-interval 30s --health-timeout 5s --health-start-period 120s \
    ghcr.io/arubrno/atrium-photo-classification:latest serve
```

### Endpoints

| method | path | behaviour |
|---|---|---|
| `GET` | `/health` | liveness; 200 while the process runs |
| `GET` | `/ready` | 503 until classifier and CLIP are loaded, then 200 |
| `GET` | `/info` | tool version, CLIP model, categories, device and limits |
| `POST` | `/predict` | multipart `files` (images) or `embeddings` (Parquet) -> JSON |
| `POST` | `/embed` | multipart `files` (images) -> JSON vectors |

`POST /predict` returns `predictions` (sorted by `id`, with `category`,
`confidence` and `probabilities` of all categories), `warnings` (image
decoding warnings as `id`, `code`, `message`; empty for an embeddings
file) and `paradata` (a self-contained Process Run Crate
`CreateAction`). The service writes nothing on the server. Oversized
requests return 413, invalid images or mismatched embeddings 422, and
calls before readiness 503.

`POST /embed` returns the vectors of the classifier's CLIP model:
`embedding_model`, `dimension`, `embeddings` (sorted by `id`, each with
`vector`, a list of floats of unit length), `warnings` and `paradata`
as for `/predict` (without the classifier's files). It has the same
limits and errors as `/predict` and writes nothing on the server. A
client that compares vectors over time should check `embedding_model`
and re-embed when it changes.

### Environment variables

| variable | default | notes |
|---|---|---|
| `MODEL_REPO` | *(unset)* | Hugging Face Hub repository of the model |
| `MODEL_REVISION` | *(unset)* | optional Hub branch, tag or commit |
| `MODEL_DIR` | *(unset)* | model directory (overrides `MODEL_REPO`); a host path under Compose |
| `HF_TOKEN` | *(unset)* | token for private or gated Hub repositories |
| `PORT` | `8000` | HTTP port and healthcheck port |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `PRECISION` | `fp32` | `fp32` or `fp16` (`fp16` requires CUDA) |
| `BATCH_SIZE` | `32` | embedding batch size |
| `MAX_UPLOAD_MB` | `50` | maximum total upload per request (over -> 413) |
| `MAX_IMAGES` | `100` | maximum image files per request (over -> 413) |
| `GRACEFUL_SHUTDOWN_S` | `20` | seconds to finish requests on shutdown |

Startup fails immediately if neither `MODEL_REPO` nor `MODEL_DIR` is
set.

## Reference

### Images

Any file Pillow opens (JPEG, PNG, TIFF, WebP, BMP…), at any size. Every
image is decoded to 8-bit RGB before embedding, and each conversion is
reported per image as a warning with a code:

| code | conversion |
|---|---|
| `bit-depth-reduced` | 16-bit samples scaled linearly (0–65535 to 0–255, never clipped); 32-bit integers first limited to 0–65535 |
| `float-rescaled` | floating-point image stretched from its minimum to its maximum |
| `first-frame-only` | only the first frame of a multi-page file used |
| `cmyk-uncalibrated` | CMYK converted without colour management |
| `alpha-dropped` | transparency dropped |

The command line prints them to stderr
(`warning: <path>: <code>: <message>`). A warning never stops an image
from being classified and does not change the exit status; 8-bit images
get no warning.

### Embeddings

Parquet with `id` (string) and `embedding` (list of float32); the schema
metadata declares `embedding_model`, `dimension` and `normalized`.
Files written by other means are accepted if they declare the model.

A classifier only understands vectors of the CLIP model it was trained
on: `predict`, `evaluate` and `train` refuse embeddings that declare
another model, or none. The check compares model identifiers, not
vectors: embeddings computed elsewhere (another runtime, an ONNX
export) under the same name can still differ slightly.

### Paradata

Every run (embedding, training, evaluation, prediction) writes an
[RO-Crate 1.2](https://w3id.org/ro/crate/1.2) with the
[Process Run Crate 0.5](https://w3id.org/ro/wfrun/process/0.5) profile.
It holds one `CreateAction`: the tool and its version, the parameters
(with the versions of torch, open_clip and transformers when images are
embedded), the input files by name and SHA-256, the written files, the
metrics of `evaluate`, start and end time and status. A set of input
images is one entity with its size and a checksum, and so is a dataset
(its metadata files); individual images are never listed, so a crate
can be shared without the data. Decoding warnings are counted per code
(`decoding_warnings:<code>`), also without naming the images. A failed
run still writes its crate, with the error.

## Citation and licence

Cite the version you used, by the DOI of that version on Zenodo; all
versions are under the concept DOI
[10.5281/zenodo.25021554](https://doi.org/10.5281/zenodo.25021554),
which always resolves to the latest one. The citation metadata are in
[CITATION.cff](CITATION.cff). Cite a model or a dataset by the citation
on its card.

The code is under the [MIT licence](LICENSE). Models and datasets have
their own licences, stated on their cards.

## Authors and funding

David Spáčil ([ORCID 0009-0002-8856-2501](https://orcid.org/0009-0002-8856-2501)),
Institute of Archaeology of the Czech Academy of Sciences, Brno.

Developed in the project ATRIUM (Advancing FronTier Research In the
Arts and hUManities), funded by the European Union's Horizon Europe
programme under grant agreement No.
[101132163](https://cordis.europa.eu/project/id/101132163).
