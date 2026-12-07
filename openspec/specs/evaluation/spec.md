# evaluation Specification

## Purpose
Measures how well a trained model classifies the held-out test split of a
dataset, optionally weighted to reflect the collection it will be used on.

## Requirements

### Requirement: Evaluate on the test split
The `evaluate` command SHALL classify the rows with split `test` of a
dataset manifest with a given model, from images or from an embeddings
file, and SHALL report accuracy, per-category precision, recall, F1 and
support, macro averages and the confusion matrix. Rows with a label that
is not a category of the model SHALL be reported and excluded.

#### Scenario: Metrics written
- **WHEN** the user runs `evaluate` on a dataset with a test split
- **THEN** the run directory holds the metrics as JSON and the
  per-row predictions in the prediction output format with an added
  `label` column

#### Scenario: No test rows
- **WHEN** the manifest has no row with split `test`
- **THEN** the command fails and says so

### Requirement: Weighted evaluation
When the manifest has a `weight` column, `evaluate` SHALL report every
metric both unweighted and weighted by `weight`.

#### Scenario: Weights change the estimate
- **WHEN** test rows of one category carry weight 2 and the others 1
- **THEN** the weighted accuracy counts each row of that category twice
  and the unweighted accuracy counts every row once
