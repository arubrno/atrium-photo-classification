## ADDED Requirements

### Requirement: Decoding warnings counted in paradata
When images are read, the crate's action SHALL record, for every warning
code that occurred, the number of images that got that warning, as a run
parameter named `decoding_warnings:<code>`. Codes that did not occur
SHALL NOT be recorded. The crate SHALL NOT name the images that got a
warning.

#### Scenario: Prediction with high-bit-depth images
- **WHEN** `predict` runs over 100 images of which 4 are 16-bit TIFFs
- **THEN** the crate records `decoding_warnings:bit-depth-reduced` = 4
  and lists no image ids

#### Scenario: No warnings
- **WHEN** `predict` runs over 8-bit JPEGs only
- **THEN** the crate records no `decoding_warnings:` parameter
