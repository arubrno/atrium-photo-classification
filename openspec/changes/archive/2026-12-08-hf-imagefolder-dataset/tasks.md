## 1. Reader

- [x] 1.1 Add the imagefolder reader to `dataset.py` (metadata at the
      root and in split directories, `file_name`, `label`, optional
      `weight`, other columns ignored, id and split from the path) and
      dispatch `read()` on file vs directory; verify with tests for a
      valid dataset with per-split and root metadata, extra columns, and
      weights
- [x] 1.2 Validation errors (no metadata, misplaced metadata file,
      missing column, empty label, path outside `train/`/`test/` or the
      root, duplicate image); verify each with a parametrised test that
      checks the error names the file and row

## 2. Commands and paradata

- [x] 2.1 `train` and `evaluate`: record a directory dataset as one
      crate entity (count of metadata files, checksum over sorted paths
      and contents) and store that checksum in the model; update help
      texts; verify with a CLI test that trains and evaluates on an
      imagefolder from images and from embeddings made by `embed` over
      the same directory, and checks the crate entity
- [x] 2.2 Verify a manifest CSV still behaves as before: the full test
      suite passes unchanged

## 3. Documentation

- [x] 3.1 README "Formats" and "Usage": the two dataset forms, the
      Hub download command, the meaning of `training_manifest_sha256`
      for a directory; verify by reading the rendered section
