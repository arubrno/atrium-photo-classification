## 1. Decoder

- [x] 1.1 Change `images.decode`/`images.load` to return `Decoded(image,
  sha256, warnings)` with the scaling of `I;16*`, `I` and `F` from
  design decision 2; verify with unit tests on generated 16-bit, 32-bit
  and float images (32768 → 128, 65535 → 255, min–max for `F`)
- [x] 1.2 Add `first-frame-only`, `cmyk-uncalibrated` and `alpha-dropped`
  detection; verify with generated multi-page TIFF, CMYK JPEG and RGBA
  PNG tests, each yielding exactly the expected codes
- [x] 1.3 Verify that 8-bit L, RGB, P and 1 images decode byte-identically
  to `convert("RGB")` and get no warning (regression test)
- [x] 1.4 Check how Pillow opens a generated 48-bit RGB TIFF; if the mode
  is not 8-bit, handle it like `I;16` with `bit-depth-reduced`, and cover
  it with a test

## 2. CLI

- [x] 2.1 Carry warnings in `Embedded` and print
  `warning: <path>: <code>: <message>` to stderr in `embed_images`;
  verify with a CLI test that `predict` on one 16-bit TIFF and two JPEGs
  exits 0, classifies three images and prints one warning line
- [x] 2.2 Record `decoding_warnings:<code>` counts in the run crate in
  `embed` and `predict` (and `train`/`evaluate` when they read images);
  verify the crate holds the count and no image id, and no parameter
  for an 8-bit-only run

## 3. HTTP service

- [x] 3.1 Return `warnings` (sorted by `id`, `code`) in `POST /predict`
  for images and an empty list for embeddings requests; verify with
  service tests for a 16-bit upload, 8-bit uploads and an embeddings file
- [x] 3.2 Add `decoding_warnings:<code>` counts to the response
  `paradata`; verify in the same service tests

## 4. Documentation and checks

- [x] 4.1 Document accepted image modes, the conversions and the warning
  codes in `README.md` (Formats, HTTP endpoints, Paradata); verify the
  README matches the specs
- [x] 4.2 Run the full test suite and `openspec validate
  normalize-image-modes --strict`; both pass
- [ ] 4.3 After deployment, send a generated 16-bit greyscale gradient to
  the running service and check that its prediction equals that of the
  8-bit version and that `warnings` contains `bit-depth-reduced`
