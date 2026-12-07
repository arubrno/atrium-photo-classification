# training Specification

## Purpose
Fits a classifier of image categories on a labelled dataset and stores it
as a self-describing model directory that is safe to load and share.

## Requirements

### Requirement: Dataset manifest
A dataset SHALL be described by a CSV manifest with the columns `id`,
`label` and `split`, and optionally `weight`. `id` SHALL be an image path
relative to the manifest's directory (or the embeddings id of that
image), `split` SHALL be `train` or `test`, and `weight` SHALL be a
non-negative number used only in evaluation. The tool SHALL NOT split the
data itself; the split is part of the dataset.

#### Scenario: Invalid manifest
- **WHEN** a manifest lacks a required column, has an empty label, an
  unknown split value or a duplicate id
- **THEN** the command fails and the error names the first offending row
  or column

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
