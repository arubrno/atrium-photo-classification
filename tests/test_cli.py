import csv
import json

import numpy as np
import pytest

from atrium_photo_classification import embeddings as em
from atrium_photo_classification import model as mdl
from atrium_photo_classification.cli import main
from atrium_photo_classification.rocrate import METADATA

from conftest import FAKE, FakeEmbedder
from atrium_photo_classification.images import discover


def crate(run):
    return json.loads((run / METADATA).read_text(encoding="utf-8"))


def action(c):
    return next(e for e in c["@graph"] if e.get("@type") == "CreateAction")


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for c in ("embed", "train", "predict", "evaluate"):
        assert c in out


def test_end_to_end(tmp_path, dataset):
    emb, model, pred, ev = (tmp_path / n for n in
                            ("emb", "model", "pred", "eval"))
    root = dataset.parent
    assert main(["embed", str(root), "--model", FAKE, "--out", str(emb)]) == 0
    assert main(["train", "--dataset", str(dataset), "--embeddings",
                 str(emb / "embeddings.parquet"), "--out", str(model)]) == 0
    assert main(["predict", str(model), str(root / "field"),
                 "--out", str(pred)]) == 0
    assert main(["evaluate", str(model), "--dataset", str(dataset),
                 "--embeddings", str(emb / "embeddings.parquet"),
                 "--out", str(ev)]) == 0
    m = json.loads((ev / "metrics.json").read_text())
    assert m["test_rows"] == 9 and m["unweighted"]["accuracy"] == 1.0
    assert "weighted" in m
    with open(ev / "predictions.csv", encoding="utf-8") as f:
        assert next(csv.reader(f))[:4] == ["id", "label", "category",
                                           "confidence"]
    with open(pred / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["category"] for r in rows} == {"field"}
    for run in (emb, model, pred, ev):
        assert action(crate(run))["actionStatus"]["@id"].endswith(
            "CompletedActionStatus")


def test_train_from_images_matches_embeddings(tmp_path, dataset):
    a, b, e = tmp_path / "a", tmp_path / "b", tmp_path / "e"
    assert main(["train", "--dataset", str(dataset), "--model", FAKE,
                 "--out", str(a)]) == 0
    main(["embed", str(dataset.parent), "--model", FAKE, "--out", str(e)])
    assert main(["train", "--dataset", str(dataset), "--embeddings",
                 str(e / "embeddings.parquet"), "--out", str(b)]) == 0
    ma, mb = mdl.load(a), mdl.load(b)
    assert ma.categories == mb.categories == ["aerial", "field", "object"]
    np.testing.assert_allclose(ma.coef, mb.coef, rtol=1e-5, atol=1e-6)


def test_train_is_reproducible(tmp_path, dataset):
    for n in ("a", "b"):
        assert main(["train", "--dataset", str(dataset), "--model", FAKE,
                     "--out", str(tmp_path / n)]) == 0
    assert (tmp_path / "a/weights.npz").read_bytes() == \
        (tmp_path / "b/weights.npz").read_bytes()


def test_model_is_self_describing_and_pickle_free(tmp_path, dataset):
    main(["train", "--dataset", str(dataset), "--model", FAKE,
          "--out", str(tmp_path / "m")])
    d = json.loads((tmp_path / "m/model.json").read_text())
    assert d["embedding_model"] == FAKE and d["dimension"] == 12
    assert d["categories"] == ["aerial", "field", "object"]
    assert d["classifier"]["type"] == mdl.CLASSIFIER
    with np.load(tmp_path / "m/weights.npz", allow_pickle=False) as w:
        assert all(w[k].dtype != object for k in w.files)


def test_train_missing_ids_listed(tmp_path, dataset, capsys):
    e = tmp_path / "e"
    main(["embed", str(dataset.parent / "field"), "--model", FAKE,
          "--out", str(e)])
    rc = main(["train", "--dataset", str(dataset), "--embeddings",
               str(e / "embeddings.parquet"), "--out", str(tmp_path / "m")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "missing from the embeddings" in err
    assert "object/sub0/img00.png" in err
    # the crate records the failure but not the ids
    text = (tmp_path / "m" / METADATA).read_text()
    assert "FailedActionStatus" in text and "img00" not in text


def test_predict_refuses_mismatched_embeddings(tmp_path, dataset, capsys):
    main(["train", "--dataset", str(dataset), "--model", FAKE,
          "--out", str(tmp_path / "m")])
    main(["embed", str(dataset.parent), "--model", "fake:other",
          "--out", str(tmp_path / "e")])
    rc = main(["predict", str(tmp_path / "m"), "--embeddings",
               str(tmp_path / "e/embeddings.parquet"),
               "--out", str(tmp_path / "p")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "fake:other" in err and FAKE in err
    assert not (tmp_path / "p/predictions.csv").exists()


def test_evaluate_without_test_rows(tmp_path, dataset, capsys):
    main(["train", "--dataset", str(dataset), "--model", FAKE,
          "--out", str(tmp_path / "m")])
    only_train = tmp_path / "train.csv"
    lines = dataset.read_text().splitlines()
    only_train.write_text("\n".join([lines[0]] + [
        line for line in lines[1:] if ",train," in line]) + "\n")
    rc = main(["evaluate", str(tmp_path / "m"), "--dataset",
               str(only_train), "--out", str(tmp_path / "ev")])
    assert rc == 1 and "no row with split 'test'" in capsys.readouterr().err


def test_evaluate_excludes_unknown_labels(tmp_path, dataset, capsys):
    main(["train", "--dataset", str(dataset), "--model", FAKE,
          "--out", str(tmp_path / "m")])
    text = dataset.read_text().replace(
        "field/sub0/img10.jpg,field,test", "field/sub0/img10.jpg,unseen,test")
    assert "unseen" in text
    changed = dataset.parent / "changed.csv"
    changed.write_text(text)
    assert main(["evaluate", str(tmp_path / "m"), "--dataset", str(changed),
                 "--out", str(tmp_path / "ev")]) == 0
    m = json.loads((tmp_path / "ev/metrics.json").read_text())
    assert m["excluded_rows"] == 1 and m["test_rows"] == 8
    assert "field/sub0/img10.jpg: unseen" in capsys.readouterr().err


def params(run):
    c = crate(run)
    g = {e["@id"]: e for e in c["@graph"]}
    return {g[o["@id"]]["name"]: g[o["@id"]]["value"]
            for o in action(c)["object"] if o["@id"].startswith("#param-")}


@pytest.mark.parametrize("requested, cuda, used", [
    ("auto", True, "cuda"), ("auto", False, "cpu"), ("cpu", True, "cpu"),
    ("cuda", True, "cuda")])
def test_resolve_device(requested, cuda, used):
    assert em.resolve_device(requested, cuda) == used


def test_resolve_device_cuda_missing():
    with pytest.raises(em.ToolError, match="CUDA"):
        em.resolve_device("cuda", False)


def test_device_recorded_in_crate(tmp_path, dataset):
    run = tmp_path / "e"
    assert main(["embed", str(dataset.parent), "--model", FAKE,
                 "--device", "cpu", "--out", str(run)]) == 0
    assert params(run)["device"] == "cpu"


def test_device_cuda_missing_fails(tmp_path, dataset, capsys):
    run = tmp_path / "e"
    assert main(["embed", str(dataset.parent), "--model", FAKE,
                 "--device", "cuda", "--out", str(run)]) == 1
    assert "CUDA" in capsys.readouterr().err
    assert not (run / "embeddings.parquet").exists()


def test_device_ignored_with_embeddings(tmp_path, dataset):
    e, m, p = tmp_path / "e", tmp_path / "m", tmp_path / "p"
    main(["embed", str(dataset.parent), "--model", FAKE, "--out", str(e)])
    main(["train", "--dataset", str(dataset), "--embeddings",
          str(e / "embeddings.parquet"), "--out", str(m)])
    assert main(["predict", str(m), "--embeddings",
                 str(e / "embeddings.parquet"), "--device", "cuda",
                 "--out", str(p)]) == 0
    assert "device" not in params(p)


def test_batch_size_limits_batches(dataset):
    refs = discover([str(dataset.parent)])
    f = FakeEmbedder("rgb-2x2")
    emb = em.embed_images(refs, f, batch_size=4)
    assert max(f.batches) <= 4 and sum(f.batches) == len(refs)
    assert len(emb.ids) == len(refs)


def test_batch_size_and_precision_recorded(tmp_path, dataset):
    run = tmp_path / "e"
    assert main(["embed", str(dataset.parent), "--model", FAKE,
                 "--batch-size", "8", "--out", str(run)]) == 0
    p = params(run)
    assert p["batch_size"] == 8 and p["precision"] == "fp32"


def test_fp16_without_cuda_fails(tmp_path, dataset, capsys):
    run = tmp_path / "e"
    assert main(["embed", str(dataset.parent), "--model", FAKE,
                 "--precision", "fp16", "--out", str(run)]) == 1
    assert "fp16 needs a CUDA device" in capsys.readouterr().err
    assert not (run / "embeddings.parquet").exists()


@pytest.mark.parametrize("value", ["0", "-3", "x"])
def test_invalid_batch_size(tmp_path, dataset, value):
    with pytest.raises(SystemExit) as e:
        main(["embed", str(dataset.parent), "--model", FAKE,
              "--batch-size", value, "--out", str(tmp_path / "e")])
    assert e.value.code == 2


def _grey16_tiff(path):
    a = np.tile(np.linspace(0, 65535, 24), (16, 1)).astype(np.uint16)
    from PIL import Image
    Image.fromarray(a).save(path)


def test_predict_warns_on_16bit_and_counts_in_crate(tmp_path, dataset,
                                                    capsys):
    model, pred = tmp_path / "m", tmp_path / "pred"
    assert main(["train", "--dataset", str(dataset), "--model", FAKE,
                 "--out", str(model)]) == 0
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    src = dataset.parent / "field/sub0"
    for f in sorted(src.glob("*.jpg"))[:2]:
        (imgs / f.name).write_bytes(f.read_bytes())
    _grey16_tiff(imgs / "scan16.tif")
    capsys.readouterr()
    assert main(["predict", str(model), str(imgs), "--out", str(pred)]) == 0
    err = capsys.readouterr().err
    lines = [l for l in err.splitlines() if l.startswith("warning:")]
    assert len(lines) == 1
    assert "scan16.tif" in lines[0] and "bit-depth-reduced" in lines[0]
    with open(pred / "predictions.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3
    text = (pred / METADATA).read_text(encoding="utf-8")
    params = {p["name"]: p["value"] for p in crate(pred)["@graph"]
              if p.get("@type") == "PropertyValue"}
    assert params["decoding_warnings:bit-depth-reduced"] == 1
    assert "scan16.tif" not in text


def test_no_decoding_warning_params_for_8bit(tmp_path, dataset):
    run = tmp_path / "emb"
    assert main(["embed", str(dataset.parent), "--model", FAKE,
                 "--out", str(run)]) == 0
    assert "decoding_warnings:" not in (run / METADATA).read_text(
        encoding="utf-8")
