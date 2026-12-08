import json

import pytest

from atrium_photo_classification import rundir
from atrium_photo_classification.cli import main
from atrium_photo_classification.errors import ToolError
from atrium_photo_classification.rocrate import (METADATA, PROFILE, SPEC,
                                                 sha256_file)

from conftest import FAKE


def test_rundir_refuses_non_empty(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/x").write_text("x")
    with pytest.raises(ToolError, match="not empty"):
        rundir.prepare(tmp_path / "run", overwrite=False)
    rundir.prepare(tmp_path / "run", overwrite=True)
    assert not any((tmp_path / "run").iterdir())


def test_cli_refuses_non_empty_before_work(tmp_path, dataset, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "keep").write_text("x")
    assert main(["train", "--dataset", str(dataset), "--model", FAKE,
                 "--out", str(run)]) == 2
    assert sorted(p.name for p in run.iterdir()) == ["keep"]


def check_crate(run):
    """The RO-Crate 1.2 rules this tool relies on."""
    c = json.loads((run / METADATA).read_text(encoding="utf-8"))
    assert c["@context"] == "https://w3id.org/ro/crate/1.2/context"
    g = {e["@id"]: e for e in c["@graph"]}
    assert len(g) == len(c["@graph"]), "duplicate @id"
    d = g[METADATA]
    assert d["conformsTo"]["@id"] == SPEC and d["about"]["@id"] == "./"
    root = g["./"]
    for k in ("name", "description", "datePublished"):
        assert root[k]
    assert root["conformsTo"]["@id"] == PROFILE and PROFILE in g
    parts = {p["@id"] for p in root["hasPart"]}
    files = {p.relative_to(run).as_posix() for p in run.rglob("*")
             if p.is_file() and p.name != METADATA}
    assert parts == files
    for f in files:
        assert g[f]["sha256"] == sha256_file(run / f)

    def refs(x):
        if isinstance(x, dict):
            if set(x) == {"@id"}:
                yield x["@id"]
            for v in x.values():
                yield from refs(v)
        elif isinstance(x, list):
            for v in x:
                yield from refs(v)

    for e in c["@graph"]:
        for r in refs({k: v for k, v in e.items() if k != "@id"}):
            assert r in g or r.startswith("http"), f"dangling {r}"
    return c, g


def test_crate_of_train(tmp_path, dataset):
    run = tmp_path / "m"
    assert main(["train", "--dataset", str(dataset), "--model", FAKE,
                 "--out", str(run)]) == 0
    c, g = check_crate(run)
    a = g["#run"]
    assert a["actionStatus"]["@id"].endswith("CompletedActionStatus")
    assert {r["@id"] for r in a["result"]} >= {"model.json", "weights.npz"}
    params = {g[o["@id"]]["name"]: g[o["@id"]]["value"]
              for o in a["object"] if o["@id"].startswith("#param-")}
    assert params["embedding_model"] == FAKE and params["C"] == 10.0
    images = g["#input-images"]
    assert images["collectionSize"] == 27 and len(images["sha256"]) == 64
    text = (run / METADATA).read_text()
    assert "img0" not in text and "sub0" not in text


def test_crate_of_evaluate_has_metrics(tmp_path, dataset):
    main(["train", "--dataset", str(dataset), "--model", FAKE,
          "--out", str(tmp_path / "m")])
    run = tmp_path / "ev"
    assert main(["evaluate", str(tmp_path / "m"), "--dataset", str(dataset),
                 "--out", str(run)]) == 0
    _, g = check_crate(run)
    names = {g[r["@id"]]["name"] for r in g["#run"]["result"]
             if r["@id"].startswith("#metric-")}
    assert names == {"accuracy", "macro_f1", "weighted_accuracy",
                     "weighted_macro_f1"}


def test_failed_run_writes_crate(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,label\na.jpg,field\n")
    run = tmp_path / "run"
    assert main(["train", "--dataset", str(bad), "--model", FAKE,
                 "--out", str(run)]) == 1
    _, g = check_crate(run)
    assert g["#run"]["actionStatus"]["@id"].endswith("FailedActionStatus")
    assert "missing column 'split'" in g["#run"]["error"]


def test_in_memory_create_action_and_format_rows(tmp_path):
    import numpy as np
    from atrium_photo_classification import predict as pr
    from atrium_photo_classification.rocrate import RunCrate

    rows = pr.format_rows(["b.jpg", "a.jpg"],
                          np.array([[0.2, 0.8], [0.7, 0.3]]),
                          ["field", "object"])
    assert [r["id"] for r in rows] == ["a.jpg", "b.jpg"]
    assert rows[0]["category"] == "field"
    assert rows[0]["confidence"] == pytest.approx(0.7)
    assert list(rows[0]["probabilities"].keys()) == ["field", "object"]

    crate = RunCrate("predict")
    crate.input_bytes("embeddings", "e.parquet", b"abc", "embeddings file")
    crate.param("embedding_model", FAKE)
    action = crate.create_action()
    assert action["@type"] == "CreateAction"
    assert action["@id"].startswith("urn:uuid:")
    assert action["instrument"]["@type"] == "SoftwareApplication"
    assert action["actionStatus"]["@id"].endswith("CompletedActionStatus")
    objs = {o["@id"]: o for o in action["object"]}
    assert objs["#input-embeddings"]["contentSize"] == "3"
    assert len(objs["#input-embeddings"]["sha256"]) == 64
    assert objs["#param-embedding_model"]["value"] == FAKE
    assert not any(tmp_path.iterdir())
