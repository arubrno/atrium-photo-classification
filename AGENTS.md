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

The temporary branches `data` and `experiments` may hold data and
metadata; they are deleted when development ends.

Changes go through OpenSpec (`openspec/`, commands `/opsx:*`). Changes
in `openspec/` are committed separately, not together with code.

The specification is `README.md` together with `openspec/specs/`. Update
them when the design changes; do not repeat them here.
