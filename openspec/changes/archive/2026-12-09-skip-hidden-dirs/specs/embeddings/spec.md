## MODIFIED Requirements

### Requirement: Compute embeddings of images
The `embed` command SHALL compute one embedding per readable image with
the CLIP model named by the user and write them to an embeddings file.
Input SHALL be image files, directories (searched recursively for image
files) or a list file with one image path per line. A directory search
SHALL skip every file and directory whose name starts with `.`, at any
depth below the given directory; an image file or list entry given
explicitly SHALL be used even if its name starts with `.`. Each
embedding SHALL be L2-normalised.

#### Scenario: Directory of images
- **WHEN** the user runs `embed` on a directory with three JPEG and two
  PNG images and names a model
- **THEN** the embeddings file holds five rows, one per image, each with
  a vector of the model's dimension and unit length

#### Scenario: Unreadable image
- **WHEN** one of the input files is not a decodable image
- **THEN** that file gets no row, it is reported with its path and the
  reason, the other images are embedded and the command exits with a
  non-zero status

#### Scenario: Hidden entries in a directory
- **WHEN** the user runs `embed` on a directory with two images, an image
  `.hidden.jpg` and an image inside a subdirectory `.cache/`
- **THEN** the embeddings file holds two rows, for the two visible
  images only
