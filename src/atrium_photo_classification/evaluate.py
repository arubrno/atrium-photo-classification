"""Metrics of a model on the test split, unweighted and weighted."""

import numpy as np


def metrics(true: list[str], pred: list[str], categories: list[str],
            weights: np.ndarray | None = None) -> dict:
    from sklearn.metrics import (confusion_matrix,
                                 precision_recall_fscore_support)

    w = None if weights is None else np.asarray(weights, dtype=float)
    p, r, f, s = precision_recall_fscore_support(
        true, pred, labels=categories, sample_weight=w, zero_division=0)
    cm = confusion_matrix(true, pred, labels=categories, sample_weight=w)
    ww = np.ones(len(true)) if w is None else w
    correct = np.array([a == b for a, b in zip(true, pred)])
    present = s > 0  # macro averages over categories present in the test
    return {
        "accuracy": float((ww * correct).sum() / ww.sum()),
        "per_category": {
            c: {"precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f[i]), "support": float(s[i])}
            for i, c in enumerate(categories)},
        "macro": {"precision": float(p[present].mean()),
                  "recall": float(r[present].mean()),
                  "f1": float(f[present].mean()),
                  "categories": int(present.sum())},
        "confusion_matrix": {
            "rows_true_columns_predicted": categories,
            "values": cm.tolist()}}
