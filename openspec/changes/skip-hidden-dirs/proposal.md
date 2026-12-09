## Why

`hf download <repo> --repo-type dataset --local-dir ds`, the way the
README tells users to get a dataset, leaves a hidden `ds/.cache/huggingface/`
directory with lock and metadata files such as
`.cache/huggingface/download/test/metadata.csv.lock`. The imagefolder
reader looks for metadata files recursively and fails on them ("only
metadata.csv is supported"), so `train` and `evaluate` on a freshly
downloaded dataset fail before the 1.0.0 release can be used as
documented. Directory scans for images have the same blind spot: any
image inside a hidden directory (a cache, `.git`, a trash folder) would
be embedded and classified.

## What Changes

- Scanning a directory, for images (`embed`, `predict`, `train` and
  `evaluate` reading images) and for imagefolder metadata files, skips
  every file and directory whose name starts with `.`, at any depth below
  the given directory.
- Paths given explicitly (an image file, a list file entry, the dataset
  directory itself) are used as given, even if a name starts with `.`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `embeddings`: directories are searched recursively for image files,
  skipping hidden files and directories.
- `training`: an imagefolder dataset ignores hidden files and directories
  when looking for metadata files.

## Impact

- `src/atrium_photo_classification/images.py` (`discover`) and
  `src/atrium_photo_classification/dataset.py` (`_metadata_files`).
- Tests for both.
- Ids, checksums and paradata of datasets and image sets without hidden
  entries stay the same; the checksum of the published dataset
  (`training_manifest_sha256` of the coarse model) is unchanged.
