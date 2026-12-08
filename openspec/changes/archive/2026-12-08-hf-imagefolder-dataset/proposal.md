## Why

Labelled datasets for this tool are going to be published on the Hugging
Face Hub. The Hub's native layout for image classification is the
imagefolder: images in split directories with a `metadata.csv` beside
them. Today `train` and `evaluate` read only the tool's own manifest, so
a downloaded Hub dataset would need a conversion step, and a second
description of the same data that can drift from the published one.

## What Changes

- `train` and `evaluate` accept, as `--dataset`, either the existing
  manifest CSV or a directory laid out as a Hugging Face imagefolder:
  `train/` and `test/` directories with `metadata.csv` files that have
  the columns `file_name` and `label`, optionally `weight`, and any
  other columns (for example `license`, `rights_holder`), which the tool
  ignores.
- In an imagefolder the split is the top-level directory of the image
  and the image id is its path relative to the dataset directory, the
  same id `embed` gives when run over that directory, so precomputed
  embeddings of the dataset match it.
- The run crate and the model record a checksum of the dataset's
  metadata files when the dataset is a directory.
- Not breaking: a manifest CSV is read exactly as before.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `training`: the requirement "Dataset manifest" gains the imagefolder
  form of a dataset and its validation rules.
- `run-paradata`: the requirement "Inputs described without their
  content" covers a dataset directory (its metadata files, not its
  images).

## Impact

- Code: `dataset.py` (second reader), `cli.py` (dataset input in the
  crate, help texts), the model's training dataset checksum.
- Docs: README section "Formats".
- No new dependency; loading from the Hub itself (download by repo id)
  stays outside the tool: the user downloads the dataset first.
