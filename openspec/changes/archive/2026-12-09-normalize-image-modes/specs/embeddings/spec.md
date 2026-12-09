## ADDED Requirements

### Requirement: Decode images to 8-bit RGB without clipping
Every command that reads images, and the HTTP service, SHALL decode each
image to 8-bit RGB before embedding as follows:

- 8-bit images (including bilevel, palette, greyscale and RGB) SHALL be
  converted as before.
- Integer images with 16 bits per sample SHALL be scaled linearly so that
  0 maps to 0 and 65535 maps to 255; values SHALL NOT be clipped at 255.
- 32-bit integer images SHALL be treated as 16-bit data: values SHALL be
  limited to 0–65535 and then scaled as 16-bit images.
- Floating-point images SHALL be rescaled linearly from their minimum to
  their maximum value onto 0–255; an image with a single value SHALL
  become black.
- Of a file with more than one frame or page, only the first SHALL be
  used.
- CMYK images SHALL be converted to RGB without colour management.
- An alpha channel or palette transparency SHALL be discarded.

The SHA-256 digest of an image SHALL remain the digest of the original
bytes.

#### Scenario: 16-bit greyscale TIFF
- **WHEN** a 16-bit greyscale image with values spread over 0–65535 is
  decoded
- **THEN** the resulting image uses the full 0–255 range in proportion
  to the original values, and a pixel of value 32768 becomes 128 rather
  than 255

#### Scenario: 8-bit image unchanged
- **WHEN** an 8-bit greyscale or RGB image is decoded
- **THEN** the result is identical to the result before this change, and
  its embedding does not change

#### Scenario: Floating-point image
- **WHEN** a floating-point image with values from 0.2 to 0.8 is decoded
- **THEN** 0.2 becomes 0 and 0.8 becomes 255

### Requirement: Report conversions that alter the image
Decoding SHALL report, per image, every conversion that changes or may
change what the model sees, as a warning with a stable code and a
human-readable message. The codes SHALL be:

- `bit-depth-reduced`: an integer image with more than 8 bits per sample
  was scaled to 8 bits; the message SHALL say when 32-bit values outside
  0–65535 were limited.
- `float-rescaled`: a floating-point image was rescaled; the message
  SHALL give the original minimum and maximum.
- `first-frame-only`: the file has more than one frame or page; the
  message SHALL give their number.
- `cmyk-uncalibrated`: a CMYK image was converted without colour
  management.
- `alpha-dropped`: an alpha channel or transparency was discarded.

An image MAY get more than one warning. Warnings SHALL NOT make an image
unreadable: the image SHALL be embedded and classified. The `embed` and
`predict` commands SHALL print each warning to stderr with the image path
and code, and SHALL NOT change their exit status because of warnings.

#### Scenario: Warning on the command line
- **WHEN** the user runs `predict` on a directory containing one 16-bit
  TIFF and two 8-bit JPEGs
- **THEN** all three images are classified, stderr has one line naming
  the TIFF and `bit-depth-reduced`, and the command exits with status 0

#### Scenario: Multi-page TIFF
- **WHEN** a TIFF with three pages is decoded
- **THEN** only the first page is embedded and the image gets a
  `first-frame-only` warning saying that the file has 3 frames

#### Scenario: Plain 8-bit JPEG
- **WHEN** an 8-bit RGB JPEG is decoded
- **THEN** it gets no warning
