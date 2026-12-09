## 1. Code

- [x] 1.1 Add one helper that tells whether a path below a scanned root has
  a component starting with `.`, relative to that root. Verify by the
  tests of 1.2 and 1.3.
- [x] 1.2 In `images.discover`, skip hidden entries when scanning a
  directory; keep explicit files and list entries. Verify with a test in
  `tests/test_inputs.py`: a directory with two images, `.hidden.jpg` and
  `.cache/x.jpg` yields the two visible ids; an explicitly given
  `.hidden.jpg` is still accepted.
- [x] 1.3 In `dataset._metadata_files`, ignore hidden entries. Verify with
  a test in `tests/test_imagefolder.py`: an imagefolder with
  `.cache/huggingface/download/test/metadata.csv.lock` and
  `.cache/huggingface/download/train/metadata.csv.metadata` reads like
  the same dataset without `.cache` and has the same checksum.

## 2. Documentation

- [x] 2.1 In `README.md`, state that directory scans skip hidden files and
  directories (inputs of `predict` and `embed`, and datasets). Verify by
  reading the diff.

## 3. Verification

- [x] 3.1 Run `pytest` and `openspec validate skip-hidden-dirs --strict`;
  both pass.
- [x] 3.2 Download the metadata of the published dataset with
  `hf download --local-dir` and check that the tool reads it and that its
  checksum equals `training_manifest_sha256` of the coarse model.
