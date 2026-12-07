"""The dataset manifest: id, label, split and optional weight."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from .errors import ToolError

REQUIRED = ("id", "label", "split")
SPLITS = ("train", "test")


@dataclass(frozen=True)
class Row:
    id: str
    label: str
    split: str
    weight: float | None


@dataclass
class Manifest:
    path: Path
    rows: list[Row]
    has_weight: bool

    @property
    def root(self) -> Path:
        return self.path.parent

    def split(self, name: str) -> list[Row]:
        return [r for r in self.rows if r.split == name]


def read(path: Path) -> Manifest:
    path = Path(path)
    if not path.is_file():
        raise ToolError(f"manifest {path} not found")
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
            weight = None
            if has_weight:
                try:
                    weight = float(r["weight"])
                except (TypeError, ValueError):
                    raise ToolError(f"{where}: weight {r['weight']!r} "
                                    f"is not a number") from None
                if weight < 0 or math.isnan(weight) or math.isinf(weight):
                    raise ToolError(f"{where}: weight must be a "
                                    f"non-negative number")
            rows.append(Row(i, label, split, weight))
    return Manifest(path, rows, has_weight)
