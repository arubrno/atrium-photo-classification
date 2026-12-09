"""A labelled dataset: a manifest CSV or a Hugging Face imagefolder.

A manifest CSV has the columns id, label, split and optionally weight.
An imagefolder is a directory with the split directories train/ and
test/ and metadata.csv files (file_name, label, optional weight, other
columns ignored) at its root or directly in a split directory.
"""

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .errors import ToolError
from .images import visible_files
from .rocrate import sha256_file

REQUIRED = ("id", "label", "split")
SPLITS = ("train", "test")
METADATA = "metadata.csv"
IMAGEFOLDER_REQUIRED = ("file_name", "label")


@dataclass(frozen=True)
class Row:
    id: str
    label: str
    split: str
    weight: float | None


@dataclass
class Manifest:
    path: Path              # the manifest file or the dataset directory
    rows: list[Row]
    has_weight: bool
    root: Path              # image ids are relative to this directory
    metadata_files: list[Path]  # the files that describe the dataset

    @property
    def is_directory(self) -> bool:
        return self.path.is_dir()

    def split(self, name: str) -> list[Row]:
        return [r for r in self.rows if r.split == name]

    def sha256(self) -> str:
        """Checksum of the dataset description.

        For a manifest the SHA-256 of the file; for a directory the
        SHA-256 of the sorted lines '<relative path>\\t<sha256>' of its
        metadata files.
        """
        if not self.is_directory:
            return sha256_file(self.path)
        lines = sorted(f"{f.relative_to(self.root).as_posix()}\t"
                       f"{sha256_file(f)}\n" for f in self.metadata_files)
        return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def read(path: Path) -> Manifest:
    """A manifest CSV (a file) or an imagefolder dataset (a directory)."""
    path = Path(path)
    if path.is_dir():
        return read_imagefolder(path)
    if not path.is_file():
        raise ToolError(f"dataset {path} not found")
    return read_manifest(path)


def _weight(raw, where: str) -> float:
    try:
        weight = float(raw)
    except (TypeError, ValueError):
        raise ToolError(f"{where}: weight {raw!r} is not a number") from None
    if weight < 0 or math.isnan(weight) or math.isinf(weight):
        raise ToolError(f"{where}: weight must be a non-negative number")
    return weight


def read_manifest(path: Path) -> Manifest:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        for c in REQUIRED:
            if c not in cols:
                raise ToolError(f"{path}: missing column {c!r}")
        has_weight = "weight" in cols
        rows, seen = [], set()
        for n, r in enumerate(reader, start=2):  # line 1 is the header
            where = f"{path}, line {n}"
            i, label, split = (r["id"] or "").strip(), \
                (r["label"] or "").strip(), (r["split"] or "").strip()
            if not i:
                raise ToolError(f"{where}: empty id")
            if i in seen:
                raise ToolError(f"{where}: duplicate id", f"id {i!r}")
            seen.add(i)
            if not label:
                raise ToolError(f"{where}: empty label")
            if split not in SPLITS:
                raise ToolError(f"{where}: split must be one of {SPLITS}, "
                                f"got {split!r}")
            weight = _weight(r["weight"], where) if has_weight else None
            rows.append(Row(i, label, split, weight))
    return Manifest(path, rows, has_weight, path.parent, [path])


def _metadata_files(root: Path) -> list[Path]:
    """metadata.csv at the root and in the split directories, nowhere else.

    Hidden files and directories (such as the .cache/ that
    `hf download --local-dir` leaves) are ignored.
    """
    allowed = {root / METADATA} | {root / s / METADATA for s in SPLITS}
    for p in visible_files(root):
        if not p.name.startswith("metadata."):
            continue
        if p.name != METADATA:
            raise ToolError(f"{p}: only {METADATA} is supported as "
                            f"metadata of an imagefolder dataset")
        if p not in allowed:
            raise ToolError(f"{p}: metadata file outside the dataset root "
                            f"and the split directories {SPLITS}")
    found = sorted(p for p in allowed if p.is_file())
    if not found:
        raise ToolError(f"{root}: no {METADATA} at the root or in a split "
                        f"directory {SPLITS}")
    return found


def read_imagefolder(root: Path) -> Manifest:
    files = _metadata_files(root)
    rows, seen, has_weight = [], {}, None
    for meta in files:
        with open(meta, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            for c in IMAGEFOLDER_REQUIRED:
                if c not in cols:
                    raise ToolError(f"{meta}: missing column {c!r}")
            w = "weight" in cols
            if has_weight is not None and w != has_weight:
                raise ToolError(f"{meta}: column 'weight' must be in all "
                                f"metadata files or in none")
            has_weight = w
            base = PurePosixPath(meta.parent.relative_to(root).as_posix())
            for n, r in enumerate(reader, start=2):  # line 1 is the header
                where = f"{meta}, line {n}"
                name = (r["file_name"] or "").strip()
                label = (r["label"] or "").strip()
                if not name:
                    raise ToolError(f"{where}: empty file_name")
                rel = PurePosixPath(name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ToolError(f"{where}: file_name must be a path "
                                    f"inside the dataset", repr(name))
                parts = (base / rel).parts
                if parts and parts[0] == ".":
                    parts = parts[1:]
                if len(parts) < 2 or parts[0] not in SPLITS:
                    raise ToolError(f"{where}: image {name!r} is not under "
                                    f"a split directory {SPLITS}")
                i = PurePosixPath(*parts).as_posix()
                if i in seen:
                    raise ToolError(f"{where}: image described twice",
                                    f"{i!r}, first at {seen[i]}")
                seen[i] = where
                if not label:
                    raise ToolError(f"{where}: empty label")
                weight = _weight(r["weight"], where) if w else None
                rows.append(Row(i, label, parts[0], weight))
    return Manifest(root, rows, bool(has_weight), root, files)
