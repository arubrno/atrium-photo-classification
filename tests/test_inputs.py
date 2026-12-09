import numpy as np
import pytest

from atrium_photo_classification import dataset as ds
from atrium_photo_classification import embeddings as em
from atrium_photo_classification.cli import main
from atrium_photo_classification.errors import ToolError
from atrium_photo_classification.images import discover

from conftest import FAKE


def test_discover_nested_and_list(tmp_path, dataset):
    root = dataset.parent
    refs = discover([str(root)])
    assert len(refs) == 36
    assert "field/sub0/img00.png" in {r.id for r in refs}
    lst = root / "list.txt"
    lst.write_text("field/sub0/img00.png\n\nobject/sub1/img01.jpg\n")
    assert [r.id for r in discover([f"@{lst}"])] == [
        "field/sub0/img00.png", "object/sub1/img01.jpg"]
    assert [r.id for r in discover([str(root / "field/sub0/img00.png")])] \
        == ["img00.png"]


def test_discover_skips_hidden_entries(tmp_path, dataset):
    src = dataset.parent / "field/sub0/img00.png"
    root = tmp_path / "photos"
    for rel in ("a.png", "sub/b.png", ".hidden.png", ".cache/c.png",
                "sub/.git/d.png"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(src.read_bytes())
    assert [r.id for r in discover([str(root)])] == ["a.png", "sub/b.png"]
    # explicit paths are used as given
    assert [r.id for r in discover([str(root / ".hidden.png")])] \
        == [".hidden.png"]
    # a hidden directory above the scanned root does not matter
    assert len(discover([str(root / ".cache")])) == 1


def test_discover_duplicate_ids(dataset):
    root = dataset.parent
    with pytest.raises(ToolError, match="duplicate image id"):
        discover([str(root / "field/sub0"), str(root / "object/sub0")])


def test_embed_directory(tmp_path, dataset):
    run = tmp_path / "e"
    assert main(["embed", str(dataset.parent / "field"), "--model", FAKE,
                 "--out", str(run)]) == 0
    e = em.read(run / "embeddings.parquet")
    assert len(e.ids) == 12 and e.vectors.shape == (12, 12)
    assert e.model_id == FAKE
    np.testing.assert_allclose(np.linalg.norm(e.vectors, axis=1), 1,
                               rtol=1e-6)


def test_embed_unreadable_image(tmp_path, dataset, capsys):
    d = dataset.parent / "field"
    (d / "broken.jpg").write_bytes(b"not an image")
    run = tmp_path / "e"
    assert main(["embed", str(d), "--model", FAKE, "--out", str(run)]) == 1
    assert "broken.jpg" in capsys.readouterr().err
    e = em.read(run / "embeddings.parquet")
    assert len(e.ids) == 12 and "broken.jpg" not in e.ids


def test_embeddings_round_trip_and_normalisation(tmp_path):
    x = np.array([[3, 4, 0], [0, 0, 2]], np.float32)
    em.write(tmp_path / "e.parquet", em.Embedded(["a", "b"], x, "fake:x"))
    e = em.read(tmp_path / "e.parquet")
    assert e.ids == ["a", "b"] and e.model_id == "fake:x"
    np.testing.assert_allclose(e.vectors, [[.6, .8, 0], [0, 0, 1]])


def test_embeddings_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ToolError, match="duplicate"):
        em.write(tmp_path / "e.parquet",
                 em.Embedded(["a", "a"], np.ones((2, 3)), "fake:x"))


def test_foreign_embeddings_file(tmp_path):
    """A Parquet file written by other means is accepted."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.table({"id": ["a"], "embedding": [[1.0, 0.0]]})
    pq.write_table(t.replace_schema_metadata(
        {"embedding_model": "fake:x"}), tmp_path / "f.parquet")
    e = em.read(tmp_path / "f.parquet")
    em.check_model(e, "fake:x", "f")
    pq.write_table(t, tmp_path / "n.parquet")
    with pytest.raises(ToolError, match="not declared"):
        em.check_model(em.read(tmp_path / "n.parquet"), "fake:x", "n")


@pytest.mark.parametrize("content, message", [
    ("id,label\na,field\n", "missing column 'split'"),
    ("id,label,split\na,,train\n", "line 2: empty label"),
    ("id,label,split\na,field,valid\n", "line 2: split must be"),
    ("id,label,split\na,field,train\na,field,test\n", "line 3: duplicate"),
    ("id,label,split,weight\na,field,test,-1\n", "non-negative"),
    ("id,label,split,weight\na,field,test,x\n", "not a number"),
])
def test_manifest_errors(tmp_path, content, message):
    p = tmp_path / "m.csv"
    p.write_text(content)
    with pytest.raises(ToolError, match=message):
        ds.read(p)


def test_decode_and_embed_loaded(tmp_path, dataset):
    from atrium_photo_classification import images as im_mod
    p1 = dataset.parent / "field/sub0/img00.png"
    p2 = dataset.parent / "object/sub1/img01.jpg"
    im1, d1, w1 = im_mod.decode(p1.read_bytes())
    im2, d2, w2 = im_mod.decode(p2.read_bytes())
    assert w1 == [] and w2 == []
    assert im1.mode == "RGB" and len(d1) == 64
    emb = em.embed_loaded([("a.png", im1, d1), ("b.jpg", im2, d2)],
                          em.get_embedder(FAKE), batch_size=1)
    assert emb.ids == ["a.png", "b.jpg"]
    assert emb.vectors.shape == (2, 12)
    assert emb.image_digest == im_mod.set_digest({"a.png": d1, "b.jpg": d2})


def test_read_bytes_parquet_and_invalid(tmp_path):
    x = np.array([[3, 4, 0], [0, 0, 2]], np.float32)
    p = tmp_path / "e.parquet"
    em.write(p, em.Embedded(["a", "b"], x, "fake:x"))
    e = em.read_bytes(p.read_bytes(), "upload.parquet")
    assert e.ids == ["a", "b"] and e.model_id == "fake:x"
    np.testing.assert_allclose(e.vectors, [[.6, .8, 0], [0, 0, 1]])
    with pytest.raises(ToolError, match="invalid Parquet"):
        em.read_bytes(b"not parquet", "bad.parquet")
