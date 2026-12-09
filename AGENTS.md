# AGENTS.md

Instructions for AI agents working in this repository.

## Rules

Everything in the repository is in English: code, comments, OpenSpec,
documentation and commit messages.

The repository is public. The `main` branch holds only the tool and the
paradata (RO-Crates of runs): no photos, embeddings, annotations or
metadata of a particular collection, nothing tied to a particular
installation (Immich, CVAT) and nothing that writes to a collection.
Tests use made-up or generated data.

Without explicit permission an agent does not access real data (photos,
annotations, a running Immich or CVAT). For development and tests it
uses made-up or generated data.

Only anonymised values go into the repository (code, tests,
documentation, OpenSpec, commit messages): made-up names, file names and
identifiers, never real values seen while testing on real data.

The temporary branch `experiments` holds probes and comparisons of
variants; it may hold data and metadata and is deleted when development
ends.

`README.md` is for users of the tool: installation, configuration and
usage. Development rules belong here, the categories, training data and
evaluation of a model on its model card.

Changes go through OpenSpec (`openspec/`, commands `/opsx:*`). Changes
in `openspec/` are committed separately, not together with code.
An agent puts new work on a branch `agents/<agent>/<change-name>`, where
`<change-name>` is the name of the OpenSpec change (e.g.
`agents/claude/hf-imagefolder-dataset`). This rule takes precedence over
a branch assigned by the environment.

Archiving a change (`/opsx:archive`, including syncing the specs) belongs
in the same PR as its implementation: a separate `openspec:` commit
before merging, not after it. Pull requests from agent branches target
`main`.

The specification is `README.md` together with `openspec/specs/`. Update
them when the design changes; do not repeat them here.
