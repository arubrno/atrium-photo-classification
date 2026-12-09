# run-paradata Specification

## Purpose
Documents every run of the tool as an RO-Crate in its output directory,
so that each model, prediction and evaluation states how it was made.

## Requirements

### Requirement: Run directory
Every command SHALL write its outputs into a run directory given by the
user. The command SHALL refuse a non-empty run directory unless told to
overwrite it.

#### Scenario: Existing output
- **WHEN** the run directory already holds files and overwrite is not
  requested
- **THEN** the command fails before doing any work

### Requirement: RO-Crate of a run
Every run directory SHALL contain an `ro-crate-metadata.json` conforming
to RO-Crate 1.2 whose root declares the Process Run Crate 0.5 profile.
The crate SHALL hold one `CreateAction` with the tool as `instrument`
(name and version), the inputs as `object`, the files written as
`result`, start and end time, action status and the run parameters. Every
file in the run directory SHALL be listed in the root's `hasPart`.
Evaluation metrics SHALL also be recorded on the action.

#### Scenario: Successful run
- **WHEN** `train` finishes
- **THEN** the crate's action has status completed, lists the model
  files as results with their SHA-256, and names the embedding model and
  classifier parameters

#### Scenario: Failed run
- **WHEN** a command fails after creating the run directory
- **THEN** the crate is still written with status failed and the error
  message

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
