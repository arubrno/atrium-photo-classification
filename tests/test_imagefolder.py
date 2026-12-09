"""Hugging Face imagefolder datasets: reading, validation, CLI."""

import json

import pytest

from atrium_photo_classification import dataset as ds
from atrium_photo_classification import model as mdl
from atrium_photo_classification.cli import main
from atrium_photo_classification.errors import ToolError
from atrium_photo_classification.rocrate import METADATA

from conftest import FAKE


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_per_split_metadata(imagefolder):
    m = ds.read(imagefolder)
    assert m.is_directory and m.root == imagefolder
    assert len(m.split("train")) == 27 and len(m.split("test")) == 9
    assert "train/f0/field-00.png" in {r.id for r in m.rows}
    assert not m.has_weight
    assert len(m.metadata_files) == 2


def test_hidden_entries_ignored(imagefolder):
    before = ds.read(imagefolder)
    cache = imagefolder / ".cache/huggingface/download"
    write(cache / "test/metadata.csv.lock", "")
    write(cache / "train/metadata.csv.metadata", "x\n")
    write(cache / "train/metadata.csv", "file_name,label\n")
    after = ds.read(imagefolder)
    assert [r.id for r in after.rows] == [r.id for r in before.rows]
    assert after.metadata_files == before.metadata_files
    assert after.sha256() == before.sha256()


def test_root_metadata_and_weight(tmp_path):
    write(tmp_path / "metadata.csv",
          "file_name,label,weight,license\n"
          "train/a.png,field,1,CC BY 4.0\n"
          "./test/sub/b.png,object,2.5,\n")
    m = ds.read(tmp_path)
    assert [(r.id, r.split, r.weight) for r in m.rows] == [
        ("train/a.png", "train", 1.0), ("test/sub/b.png", "test", 2.5)]
    assert m.has_weight


def test_sha256_follows_metadata(imagefolder):
    a = ds.read(imagefolder).sha256()
    p = imagefolder / "test" / "metadata.csv"
    p.write_text(p.read_text(encoding="utf-8").replace(
        "CC BY 4.0", "CC BY-NC 4.0", 1), encoding="utf-8")
    assert ds.read(imagefolder).sha256() != a


@pytest.mark.parametrize("files, message", [
    ({}, "no metadata.csv"),
    ({"train/x/metadata.csv": "file_name,label\na.png,field\n"},
     "outside the dataset root"),
    ({"train/metadata.jsonl": "{}\n"}, "only metadata.csv"),
    ({"train/metadata.csv": "file_name\na.png\n"}, "missing column 'label'"),
    ({"train/metadata.csv": "file_name,label\na.png,\n"},
     "line 2: empty label"),
    ({"metadata.csv": "file_name,label\nvalidation/a.png,field\n"},
     "not under a split directory"),
    ({"metadata.csv": "file_name,label\na.png,field\n"},
     "not under a split directory"),
    ({"train/metadata.csv": "file_name,label\n../test/a.png,field\n"},
     "inside the dataset"),
    ({"metadata.csv": "file_name,label\ntrain/a.png,field\n",
      "train/metadata.csv": "file_name,label\na.png,object\n"},
     "described twice"),
    ({"train/metadata.csv": "file_name,label,weight\na.png,field,1\n",
      "test/metadata.csv": "file_name,label\nb.png,field\n"},
     "all metadata files or in none"),
])
def test_imagefolder_errors(tmp_path, files, message):
    for name, text in files.items():
        write(tmp_path / name, text)
    with pytest.raises(ToolError, match=message):
        ds.read(tmp_path)


def test_cli_train_evaluate(tmp_path, imagefolder):
    emb, a, b, ev = (tmp_path / n for n in ("emb", "a", "b", "ev"))
    assert main(["embed", str(imagefolder), "--model", FAKE,
                 "--out", str(emb)]) == 0
    e = str(emb / "embeddings.parquet")
    assert main(["train", "--dataset", str(imagefolder), "--embeddings", e,
                 "--out", str(a)]) == 0
    assert main(["train", "--dataset", str(imagefolder), "--model", FAKE,
                 "--out", str(b)]) == 0
    assert mdl.load(a).categories == ["aerial", "field", "object"]
    assert main(["evaluate", str(a), "--dataset", str(imagefolder),
                 "--embeddings", e, "--out", str(ev)]) == 0
    m = json.loads((ev / "metrics.json").read_text())
    assert m["test_rows"] == 9 and m["unweighted"]["accuracy"] == 1.0
    digest = ds.read(imagefolder).sha256()
    model_json = json.loads((a / mdl.MODEL_JSON).read_text())
    assert model_json["training_manifest_sha256"] == digest
    for run in (a, ev):
        graph = json.loads((run / METADATA).read_text())["@graph"]
        d = next(x for x in graph if x["@id"] == "#input-dataset")
        assert d["collectionSize"] == 2 and d["sha256"] == digest
        assert not any("field-00" in json.dumps(x) for x in graph)
