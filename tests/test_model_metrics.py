import csv

import numpy as np
import pytest

from atrium_photo_classification import evaluate as ev
from atrium_photo_classification import model as mdl
from atrium_photo_classification import predict as pr


def data(k, n=60, d=5, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (k, d))
    y = rng.integers(0, k, n)
    x = centres[y] + rng.normal(0, .8, (n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, [f"c{i}" for i in y]


@pytest.mark.parametrize("k", [2, 4])
def test_probabilities_match_sklearn(k):
    from sklearn.linear_model import LogisticRegression
    x, y = data(k)
    m = mdl.train(x, y, "fake:x", 10.0, "balanced", 3000, "0" * 64)
    ref = LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000,
                             random_state=0).fit(x, y)
    np.testing.assert_allclose(m.predict_proba(x), ref.predict_proba(x),
                               rtol=1e-6, atol=1e-9)
    assert m.categories == list(ref.classes_)


def test_save_load_round_trip(tmp_path):
    x, y = data(3)
    m = mdl.train(x, y, "fake:x", 1.0, None, 1000, "0" * 64)
    mdl.save(m, tmp_path)
    m2 = mdl.load(tmp_path)
    np.testing.assert_array_equal(m.predict_proba(x), m2.predict_proba(x))


def test_single_category_refused():
    from atrium_photo_classification.errors import ToolError
    with pytest.raises(ToolError, match="two categories"):
        mdl.train(np.eye(3), ["a"] * 3, "fake:x", 1.0, None, 100, "0")


def test_prediction_output(tmp_path):
    proba = np.array([[.2, .5, .3], [.7, .1, .2]])
    pr.write(tmp_path / "p.csv", ["b", "a"], proba,
             ["field", "object", "aerial"])
    with open(tmp_path / "p.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["id", "category", "confidence", "p:field",
                       "p:object", "p:aerial"]
    assert [r[0] for r in rows[1:]] == ["a", "b"]
    assert rows[1][1:3] == ["field", "0.700000"]
    for r in rows[1:]:
        assert abs(sum(map(float, r[3:])) - 1) < 1e-5
        assert float(r[2]) == max(map(float, r[3:]))


def test_metrics_hand_computed():
    cats = ["a", "b"]
    true = ["a", "a", "b", "b"]
    pred = ["a", "b", "b", "b"]
    m = ev.metrics(true, pred, cats)
    assert m["accuracy"] == 0.75
    assert m["per_category"]["a"] == {"precision": 1.0, "recall": 0.5,
                                      "f1": pytest.approx(2 / 3),
                                      "support": 2.0}
    assert m["per_category"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"]["values"] == [[1, 1], [0, 2]]
    # weight 2 on the rows of 'b': 1 + 2 + 2 correct of 1 + 1 + 2 + 2
    w = ev.metrics(true, pred, cats, np.array([1, 1, 2, 2]))
    assert w["accuracy"] == pytest.approx(5 / 6)
    assert w["confusion_matrix"]["values"] == [[1, 1], [0, 4]]


def test_macro_over_present_categories():
    m = ev.metrics(["a", "a"], ["a", "a"], ["a", "b"])
    assert m["macro"]["f1"] == 1.0 and m["macro"]["categories"] == 1
