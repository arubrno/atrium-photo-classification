"""Training the classifier and the model directory (no pickle)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import NAME, __version__
from .errors import ToolError

MODEL_JSON, WEIGHTS = "model.json", "weights.npz"
CLASSIFIER = "multinomial-logistic-regression"


@dataclass
class Model:
    embedding_model: str
    dimension: int
    categories: list[str]
    coef: np.ndarray       # (categories, dimension)
    intercept: np.ndarray  # (categories,)
    params: dict
    description: dict

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] != self.dimension:
            raise ToolError(f"embeddings have dimension {x.shape[1]}, "
                            f"the model expects {self.dimension}")
        z = x.astype(np.float64) @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def train(x: np.ndarray, labels: list[str], embedding_model: str,
          c: float, class_weight: str | None, max_iter: int,
          manifest_sha256: str) -> Model:
    from sklearn.linear_model import LogisticRegression

    categories = sorted(set(labels))
    if len(categories) < 2:
        raise ToolError("training needs at least two categories")
    params = {"C": c, "class_weight": class_weight, "max_iter": max_iter,
              "random_state": 0}
    clf = LogisticRegression(**params).fit(x, labels)
    assert list(clf.classes_) == categories
    coef = clf.coef_.astype(np.float64)
    intercept = clf.intercept_.astype(np.float64)
    if len(categories) == 2:  # sklearn keeps one row; softmax([0, z]) = σ(z)
        coef = np.vstack([np.zeros_like(coef[0]), coef[0]])
        intercept = np.array([0.0, intercept[0]])
    description = {
        "tool": NAME, "tool_version": __version__,
        "embedding_model": embedding_model, "dimension": int(x.shape[1]),
        "categories": categories,
        "classifier": {"type": CLASSIFIER, **params},
        "training_manifest_sha256": manifest_sha256,
        "training_rows": len(labels),
        "training_rows_per_category": {
            k: labels.count(k) for k in categories}}
    return Model(embedding_model, int(x.shape[1]), categories, coef,
                 intercept, params, description)


def save(model: Model, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MODEL_JSON).write_text(
        json.dumps(model.description, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    np.savez(directory / WEIGHTS, coef=model.coef, intercept=model.intercept)


def load(directory: Path) -> Model:
    directory = Path(directory)
    try:
        d = json.loads((directory / MODEL_JSON).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ToolError(f"{directory} is not a model directory "
                        f"(no {MODEL_JSON})") from None
    with np.load(directory / WEIGHTS, allow_pickle=False) as w:
        coef, intercept = w["coef"], w["intercept"]
    cats = d["categories"]
    if coef.shape != (len(cats), d["dimension"]) or \
            intercept.shape != (len(cats),):
        raise ToolError(f"{directory}: weights do not match {MODEL_JSON}")
    params = {k: v for k, v in d["classifier"].items() if k != "type"}
    return Model(d["embedding_model"], d["dimension"], cats, coef,
                 intercept, params, d)
