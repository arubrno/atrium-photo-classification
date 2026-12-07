"""Prediction output: id, category, confidence, p:<category>..."""

import csv
from pathlib import Path

import numpy as np


def write(path: Path, ids: list[str], proba: np.ndarray,
          categories: list[str], labels: list[str] | None = None) -> None:
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    head = ["id"] + (["label"] if labels is not None else []) + \
        ["category", "confidence"] + [f"p:{c}" for c in categories]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        for i in order:
            p = proba[i]
            k = int(np.argmax(p))
            w.writerow([ids[i]] + ([labels[i]] if labels is not None else [])
                       + [categories[k], f"{p[k]:.6f}"]
                       + [f"{v:.6f}" for v in p])
