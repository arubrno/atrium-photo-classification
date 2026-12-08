## Context

`dataset.read()` parses a manifest CSV into rows (`id`, `label`,
`split`, `weight`) and `Manifest.root` (the manifest's directory)
resolves image paths. `train` and `evaluate` record the manifest as a
crate input by file checksum, and the model stores that checksum as
`training_manifest_sha256`. `embed` over a directory gives ids relative
to that directory.

## Goals / Non-Goals

**Goals:**
- Read a downloaded Hugging Face imagefolder dataset as it is published,
  without a converted copy.
- Keep the manifest CSV path unchanged.

**Non-Goals:**
- Downloading from the Hub by repo id (`hf://`), revisions, caching:
  the user runs `hf download --repo-type dataset` first.
- `metadata.jsonl` and `metadata.parquet`, and splits other than
  `train` and `test` (for example `validation`): they are refused with
  a clear error, not ignored.
- Images embedded in Parquet shards (the `push_to_hub` layout).
- Labels taken from directory names when there is no metadata file.

## Decisions

- **Dispatch on the path type.** `--dataset` that is a file is a
  manifest, a directory is an imagefolder. No new option; the help text
  names both forms. Alternative: a `--format` option; rejected as
  redundant.
- **Same row model.** The imagefolder reader returns the same `Manifest`
  (rows with id, label, split, weight) with `root` being the dataset
  directory, so `train`, `evaluate` and the embeddings lookup do not
  change.
- **Where metadata may be.** Only `<root>/metadata.csv` and
  `<root>/<split>/metadata.csv` are read. Any other `metadata.csv`
  found below the root is an error, so nothing is silently skipped.
  The Hub allows metadata at any level, but the datasets this tool
  targets need only these two.
- **Id and split.** id = path of the image relative to the root in
  POSIX form (`train/00/x.jpg`); split = first component. `file_name`
  must stay inside the root (no `..`, no absolute paths). Images are
  not required to exist when training from embeddings, as with the
  manifest.
- **Checksum of a directory dataset.** SHA-256 of the sorted lines
  `<relative path>\t<sha256 of the file>` over the metadata files, the
  same construction as the input images entity. It goes into the crate
  entity (with the count of files) and into `training_manifest_sha256`
  of the model; the field keeps its name for compatibility and its
  description in the README says it is the checksum of the dataset
  description.

## Risks / Trade-offs

- [Hub datasets with other layouts (Parquet, jsonl) are not read] →
  the error says which layouts are supported; add them when a dataset
  needs them.
- [A metadata file names an image that does not exist] → found only
  when images are read (as today with a manifest); with embeddings the
  missing id is reported by the embeddings lookup.
