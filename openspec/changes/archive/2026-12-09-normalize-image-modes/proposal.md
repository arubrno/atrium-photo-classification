## Why

Image decoding (`images.decode`) turns every image into RGB with Pillow's
`convert("RGB")`. For 16-bit and 32-bit integer images (Pillow modes
`I;16*` and `I`) this clips every value above 255 to 255, so a 16-bit
greyscale TIFF arrives at the CLIP model as an almost white picture. The
tool then classifies the wrong picture without any sign of trouble. Such
images are common among archival masters (16-bit scans of negatives), and
an evaluation on a sample of 400 archive TIFFs found 4 of them affected,
each with a wrong prediction. The same happens in the CLI and in the HTTP
API, which share the decoder.

## What Changes

- Integer images with more than 8 bits per sample (`I;16`, `I;16B`,
  `I;16L`, `I;16N`, `I`) are scaled linearly to 8 bits before conversion
  to RGB instead of being clipped.
- Decoding reports, per image, conversions that change or may change what
  the model sees: bit-depth reduction, use of only the first frame of a
  multi-frame file, CMYK converted without colour management, floating
  point (`F`) images rescaled from their value range, and dropped alpha
  channels.
- `POST /predict` returns these reports in a new `warnings` list
  (`id`, `code`, `message`); the response is otherwise unchanged and still
  HTTP 200.
- The CLI prints each report to stderr with the image path; the run's
  exit status is unchanged by warnings.
- Paradata (run crate and the API's `CreateAction`) records the number of
  images per warning code, without naming images.
- Input formats stay as they are: anything Pillow can open is accepted.
  Downscaling before upload remains an optional client-side optimisation.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `embeddings`: images are decoded to 8-bit RGB without clipping
  high-bit-depth data, and lossy or ambiguous conversions are reported
  per image.
- `http-service`: `POST /predict` returns decoding warnings and includes
  their counts in `paradata`.
- `run-paradata`: the crate records counts of decoding warnings by code.

## Impact

- Code: `src/atrium_photo_classification/images.py` (decoder),
  `embeddings.py` (`embed_images`, `Embedded`), `cli.py` (stderr and crate
  counts), `service/app.py` (response `warnings`, paradata), `rocrate.py`
  (warning counts).
- API: additive field `warnings` in the `POST /predict` response; clients
  that ignore unknown fields are unaffected.
- Predictions for high-bit-depth images change (they become correct);
  predictions for 8-bit images do not change.
- No new dependencies (NumPy and Pillow are already used).
