# prediction Specification

## Purpose
Classifies images, or their precomputed embeddings, with a trained model
and returns the category, its confidence and all category probabilities.

## Requirements

### Requirement: Predict categories
The `predict` command SHALL take a model directory and either images (as
in `embed`) or an embeddings file, and SHALL output for every input its
most probable category, the confidence of that category and the
probability of every category of the model. Probabilities of one input
SHALL sum to 1.

#### Scenario: Predict from images
- **WHEN** the user runs `predict` with a model and a directory of images
- **THEN** the tool embeds them with the model's embedding model and
  outputs one row per image

#### Scenario: Predict from embeddings
- **WHEN** the user runs `predict` with a model and an embeddings file
  declaring the model's embedding model
- **THEN** no image is read and the output has one row per embedding

### Requirement: Prediction output format
The prediction output SHALL be a CSV file with the columns `id`,
`category`, `confidence` and one column `p:<category>` per category of
the model, in the model's category order. `confidence` SHALL equal the
probability of `category`. Rows SHALL be ordered by `id`.

#### Scenario: Columns follow the model
- **WHEN** a model has the categories `field`, `object` and `aerial`
- **THEN** the output columns are `id`, `category`, `confidence`,
  `p:field`, `p:object`, `p:aerial`
