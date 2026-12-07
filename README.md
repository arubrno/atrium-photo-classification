# atrium-photo-classification

Coarse content classification of archaeological photographs. The tool
takes photos and returns a category with a confidence for each of them.
Nothing more, nothing less.

Part of the image workflow of the [ATRIUM](https://atrium-research.eu)
project.

## Categories

| category | what the photo shows |
|---|---|
| field | excavation, trench, feature, landscape, site, fieldwork |
| object | a find or an object mainly outside the field (studio, depository) |
| personal | people who are not doing fieldwork |
| event | an event, exhibition, conference or visit |
| aerial | an aerial photograph |
| plan / map / drawing | a reproduction of a plan, map or drawing |
| reproduction (other) | a reproduction of a print, photograph or document |
| unclear | the image alone does not decide |

## Input and output

- **Input:** images (files or a directory).
- **Output:** for each image, the category and the probabilities of all
  categories.
- The tool computes the embeddings itself (CLIP), whatever the source of
  the photos. It also accepts precomputed embeddings, if they declare
  the same CLIP model the classifier was trained on; others are refused.

Every run (training, evaluation, prediction) writes its paradata as an
[RO-Crate 1.2](https://w3id.org/ro/crate/1.2) with the
[Process Run Crate 0.5](https://w3id.org/ro/wfrun/process/0.5) profile:
one `CreateAction` with the tool version, inputs, outputs and metrics.

## What does not belong here

The repository is public, and `main` holds only the tool and the
paradata:

- no photos, embeddings, annotations or metadata of a particular
  collection,
- nothing tied to a particular installation (Immich, CVAT, databases),
- nothing that writes to a collection or its metadata.

The training and test dataset is published separately, with its own
RO-Crate.

## Branches

| branch | content | lifetime |
|---|---|---|
| `main` | the tool | permanent |
| `data` | building the dataset from its sources | temporary, deleted once the dataset is published |
| `experiments` | probes and comparisons of variants | temporary |

## Licence

- Code: [MIT](LICENSE).
- Dataset and trained models: CC BY-NC 4.0, because part of the training
  data (photographs from the AIS CR Digiarchiv) is under this licence.
