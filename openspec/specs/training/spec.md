# training Specification

## Purpose
Fits a classifier of image categories on a labelled dataset and stores it
as a self-describing model directory that is safe to load and share.

## Requirements

### Requirement: Dataset manifest
A dataset SHALL be given either as a CSV manifest or as a directory in
the Hugging Face imagefolder layout. The tool SHALL NOT split the data
itself; the split is part of the dataset.

A CSV manifest SHALL have the columns `id`, `label` and `split`, and
optionally `weight`. `id` SHALL be an image path relative to the
manifest's directory (or the embeddings id of that image), `split` SHALL
be `train` or `test`, and `weight` SHALL be a non-negative number used
only in evaluation.

An imagefolder dataset SHALL be a directory whose images lie under the
split directories `train/` and `test/` and are described by files named
`metadata.csv`, either at the dataset root or directly in a split
directory. A metadata file SHALL have the columns `file_name` (the image
path relative to the directory of that metadata file) and `label`, and
optionally `weight` with the same meaning as in a manifest; other
columns SHALL be ignored. The image id SHALL be the image path relative
to the dataset directory, with `/` as separator, and the split SHALL be
the first component of that path. Files and directories whose name
starts with `.` SHALL be ignored at any depth below the dataset
directory, both when looking for metadata files and when checking
their placement.

#### Scenario: Invalid manifest
- **WHEN** a manifest lacks a required column, has an empty label, an
  unknown split value or a duplicate id
- **THEN** the command fails and the error names the first offending row
  or column

#### Scenario: Imagefolder dataset
- **WHEN** the user gives a directory with `train/metadata.csv` and
  `test/metadata.csv` whose rows have `file_name`, `label`, `license`
  and `rights_holder`
- **THEN** the rows of `train/metadata.csv` form the train split with
  ids such as `train/<file_name>`, the rows of `test/metadata.csv` form
  the test split, and `license` and `rights_holder` have no effect

#### Scenario: Ids match embeddings of the directory
- **WHEN** the user runs `embed` over an imagefolder dataset directory
  and then `train` on that directory with the resulting embeddings file
- **THEN** every training id is found in the embeddings file

#### Scenario: Invalid imagefolder
- **WHEN** a dataset directory has no metadata file, a metadata file
  outside the root and the split directories, a metadata file without
  `file_name` or `label`, an empty label, an image path outside `train/`
  and `test/`, or the same image described twice
- **THEN** the command fails and the error names the metadata file and,
  where there is one, the offending row

#### Scenario: Dataset downloaded from the Hub
- **WHEN** the dataset directory was created by `hf download --local-dir`
  and holds, besides the dataset, a hidden `.cache/huggingface/`
  directory with files such as `download/test/metadata.csv.lock`
- **THEN** the dataset is read from `train/metadata.csv` and
  `test/metadata.csv` only, and its checksum is the same as without the
  hidden directory

### Requirement: Train a classifier
The `train` command SHALL fit a classifier on the rows with split `train`,
using embeddings computed by the tool from the images or taken from a
given embeddings file. The set of categories SHALL be the set of labels
in the training rows. Training with the same inputs and parameters SHALL
produce the same model.

#### Scenario: Train from images
- **WHEN** the user runs `train` on a manifest with images and names an
  embedding model
- **THEN** the tool embeds the training images and writes a model
  directory whose categories are the labels of the training rows

#### Scenario: Train from embeddings
- **WHEN** the user runs `train` with an embeddings file
- **THEN** no image is read and every training id must be present in the
  embeddings file, otherwise the command fails listing the missing ids

#### Scenario: Reproducible
- **WHEN** `train` runs twice with the same manifest, embeddings and
  parameters
- **THEN** both model directories hold identical weights

### Requirement: Model directory
A model directory SHALL hold a JSON description (tool version, embedding
model identifier and dimension, ordered list of categories, classifier
type and parameters, checksum of the training manifest) and the weights
in a format that loads without executing code. Loading a model SHALL NOT
use pickle or any other format that can run code.

#### Scenario: Model is self-describing
- **WHEN** a model directory is read
- **THEN** its description gives the embedding model, the categories in
  output order and the classifier parameters without loading the weights
