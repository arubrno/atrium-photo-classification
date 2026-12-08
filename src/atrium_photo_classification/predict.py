"""Prediction output: id, category, confidence, p:<category>..."""

import csv
from pathlib import Path

import numpy as np


def format_rows(ids: list[str], proba: np.ndarray,
                categories: list[str]) -> list[dict]:
    """Build sorted prediction records matching predictions.csv columns."""
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    rows = []
    for i in order:
        p = proba[i]
        k = int(np.argmax(p))
        rows.append({
            "id": ids[i],
            "category": categories[k],
            "confidence": float(p[k]),
            "probabilities": {c: float(v) for c, v in zip(categories, p)},
        })
    return rows


def write(path: Path, ids: list[str], proba: np.ndarray,
          categories: list[str], labels: list[str] | None = None) -> None:
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    rows = format_rows(ids, proba, categories)
    head = ["id"] + (["label"] if labels is not None else []) + \
        ["category", "confidence"] + [f"p:{c}" for c in categories]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        for i, row in zip(order, rows):
            w.writerow([row["id"]]
                       + ([labels[i]] if labels is not None else [])
                       + [row["category"], f"{row['confidence']:.6f}"]
                       + [f"{row['probabilities'][c]:.6f}"
                          for c in categories])
