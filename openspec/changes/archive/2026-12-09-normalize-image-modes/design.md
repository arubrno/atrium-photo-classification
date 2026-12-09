## Context

All image reading goes through `images.decode(data)` (the HTTP service
calls it directly, the CLI through `images.load` in
`embeddings.embed_images`). It opens the bytes with Pillow, calls
`load()` and returns `im.convert("RGB")` with the SHA-256 of the bytes.
Pillow's conversion from `I;16*`/`I` to RGB clips at 255 and from `F` it
truncates. Decoded images go to `embed_loaded` (service) or are batched
in `embed_images` (CLI). Paradata never names individual images
(`run-paradata`, `http-service` specs).

## Goals / Non-Goals

**Goals:**

- One decoding function used by CLI and service, converting high bit
  depth correctly and returning warnings.
- Warnings visible to the user (stderr, response) and countable in
  paradata.
- No change of embeddings for 8-bit input.

**Non-Goals:**

- Colour management (ICC profiles, CMYK profiles).
- Contrast stretching or histogram adjustment of 16-bit scans; the
  mapping is fixed and linear so that equal inputs give equal outputs.
- EXIF orientation, compositing transparent images onto a background.
- Restricting accepted formats or downscaling on the server.

## Decisions

1. **Return type.** `decode(data)` returns `Decoded(image, sha256,
   warnings)`, where `warnings` is a list of `(code, message)`. `load(path)`
   returns the same. Callers are updated; there are no external users of
   these functions.
   *Alternative:* a separate `inspect()` call. Rejected: it would open
   each file twice and could disagree with the decoder.

2. **Scaling.** `I;16*`: NumPy `uint16` array, `round(v / 257)` to `uint8`,
   mode `L`. `I`: clip to 0–65535 then the same; message mentions
   clipping only when it happened. `F`: `(v - min) / (max - min) * 255`,
   constant image → 0. All produce `L`, then `convert("RGB")`.
   Dividing by 257 maps 65535 exactly to 255, the inverse of the usual
   8→16-bit expansion (×257).
   *Alternative:* `>> 8`. Rejected: 65535 → 255 too, but rounding is
   biased downwards.

3. **Frames.** If `getattr(im, "n_frames", 1) > 1`, `seek(0)` and warn
   `first-frame-only` with the count.

4. **16-bit RGB (48-bit).** Pillow opens such TIFF and PNG files directly
   as 8-bit `RGB` (high byte of each sample), so the image itself is
   not damaged. The source bit depth is read from the file header
   (TIFF tag 258 `BitsPerSample`, PNG `IHDR` bit depth) and a depth
   above 8 gets `bit-depth-reduced`.

5. **CMYK and alpha.** Detected by `im.mode == "CMYK"`, by an `A` band, or
   by `"transparency" in im.info`; the Pillow conversion is kept, only the
   warning is added.

6. **Carrying warnings.** `Embedded` gets `warnings: list[tuple[id, code,
   message]]`. `embed_images` fills it and prints
   `warning: <path>: <code>: <message>` to stderr. The service collects
   the warnings while decoding uploads (`embed_loaded` is unchanged) and
   adds `warnings` sorted by `(id, code)` to the response.

7. **Paradata.** A helper `RunCrate.decoding_warnings(warnings)` adds one
   parameter `decoding_warnings:<code>` with the count of distinct images
   per code, called wherever `input_images` is called. Parameters rather
   than a new entity type keep the crate within the existing Process Run
   Crate usage.

## Risks / Trade-offs

- [Predictions of existing runs on 16-bit images change] → intended; they
  were wrong. The tool version in paradata tells old and new runs apart.
- [Large 16-bit images double memory during NumPy conversion] → bounded
  by the existing upload limit in the service; acceptable in the CLI.
- [`F` images with outliers become dark after min–max rescaling] →
  reported with min and max in the warning; rare in photo archives.
