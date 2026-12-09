## Context

Both directory scans use `Path.rglob`: `images.discover` for image inputs
and `dataset._metadata_files` for imagefolder metadata. `rglob` descends
into hidden directories. See proposal.md for the failure this causes.

## Goals / Non-Goals

**Goals:**
- One rule for both scans, so that `embed ds/` and `train --dataset ds/`
  see the same images and ids.

**Non-Goals:**
- Ignore patterns or a configurable exclude list.
- Changing how explicitly given paths and list files are read.

## Decisions

- **Skip any name starting with `.`, not only `.cache`.** Hidden entries
  are tool or system state (`.cache`, `.git`, `.Trash-1000`,
  `.DS_Store`, AppleDouble `._*` files), never part of a dataset or a
  photo set. A rule for `.cache` alone would break again with the next
  tool. Alternative considered: honouring a `.gitignore`-like file;
  rejected as more than the problem needs.
- **Test path components relative to the scanned root.** The root itself
  may sit under a hidden directory (for example `~/.local/share/photos`);
  only components below it decide. One helper, used by both scans.

## Risks / Trade-offs

- [Someone keeps real photos in a hidden directory] → they are silently
  skipped. Mitigation: documented in the README; such photos can still
  be given as files or through a list file.
