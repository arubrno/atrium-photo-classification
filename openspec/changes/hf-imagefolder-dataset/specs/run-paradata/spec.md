## MODIFIED Requirements

### Requirement: Inputs described without their content
The crate SHALL describe inputs that are not in the run directory as
contextual entities with a name and a SHA-256 checksum (for the dataset
manifest, embeddings file and model) or, for sets of images, as one
entity with the number of images and a checksum over their sorted ids
and contents. A dataset given as a directory SHALL be described as one
entity with the number of its metadata files and a checksum over their
sorted paths and contents; its images SHALL be described like any other
set of input images. The crate SHALL NOT list individual input images or
copy any input file.

#### Scenario: Prediction over a directory
- **WHEN** `predict` runs over a directory of 1 000 images
- **THEN** the crate has one input entity with count 1 000 and a
  checksum, and no entity per image

#### Scenario: Training on a dataset directory
- **WHEN** `train` runs on an imagefolder dataset with two metadata
  files and an embeddings file
- **THEN** the crate has one dataset entity with count 2 and a checksum
  that changes when any metadata file changes, and no entity per image
