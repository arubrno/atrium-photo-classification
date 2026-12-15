"""Tests for the FastAPI prediction service, config, loader and probes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from atrium_photo_classification import NAME, __version__
from atrium_photo_classification import embeddings as em
from atrium_photo_classification import images as im_mod
from atrium_photo_classification.cli import main as cli_main
from atrium_photo_classification.errors import ToolError
from atrium_photo_classification.service import Config, create_app, load_config
from atrium_photo_classification.service import healthcheck
from atrium_photo_classification.service.loader import ServiceState

from conftest import FAKE


@pytest.fixture
def trained_model(tmp_path, dataset):
    """Train a tiny model on the synthetic dataset using FakeEmbedder."""
    out = tmp_path / "model"
    rc = cli_main(["train", "--dataset", str(dataset), "--model", FAKE,
                   "--out", str(out)])
    assert rc == 0
    return out


# ── Config tests ─────────────────────────────────────────────────────────────

def test_config_defaults_and_overrides(trained_model):
    cfg = load_config({"MODEL_DIR": str(trained_model)})
    assert cfg.port == 8000
    assert cfg.host == "0.0.0.0"
    assert cfg.model_dir == trained_model
    assert cfg.device == "auto"
    assert cfg.precision == "fp32"
    assert cfg.batch_size == 32
    assert cfg.max_upload_mb == 50.0
    assert cfg.max_images == 100

    cfg2 = load_config({
        "MODEL_REPO": "arubrno/example",
        "MODEL_REVISION": "v1",
        "PORT": "9001",
        "DEVICE": "cpu",
        "BATCH_SIZE": "8",
        "MAX_UPLOAD_MB": "12.5",
        "MAX_IMAGES": "5",
    })
    assert cfg2.port == 9001
    assert cfg2.model_repo == "arubrno/example"
    assert cfg2.model_revision == "v1"
    assert cfg2.batch_size == 8
    assert cfg2.max_upload_mb == 12.5
    assert cfg2.max_images == 5


def test_config_missing_model_fails():
    with pytest.raises(ToolError, match="MODEL_DIR or MODEL_REPO"):
        load_config({})


@pytest.mark.parametrize("env, match", [
    ({"MODEL_DIR": "/nonexistent/path"}, "MODEL_DIR"),
    ({"MODEL_REPO": "org/repo", "PORT": "0"}, "PORT"),
    ({"MODEL_REPO": "org/repo", "PORT": "70000"}, "PORT"),
    ({"MODEL_REPO": "org/repo", "MAX_IMAGES": "0"}, "MAX_IMAGES"),
    ({"MODEL_REPO": "org/repo", "MAX_UPLOAD_MB": "-1"}, "MAX_UPLOAD_MB"),
    ({"MODEL_REPO": "org/repo", "BATCH_SIZE": "abc"}, "BATCH_SIZE"),
    ({"MODEL_REPO": "org/repo", "DEVICE": "tpu"}, "unknown device"),
    ({"MODEL_REPO": "org/repo", "DEVICE": "cuda"}, "CUDA"),
    ({"MODEL_REPO": "org/repo", "DEVICE": "cpu", "PRECISION": "fp16"},
     "fp16"),
])
def test_config_invalid_values(monkeypatch, env, match):
    monkeypatch.setattr(
        "atrium_photo_classification.service.config._cuda_available",
        lambda: False,
    )
    with pytest.raises(ToolError, match=match):
        load_config(env)


# ── Loader tests ─────────────────────────────────────────────────────────────

def test_loader_local_and_hub(trained_model):
    st = ServiceState(Config(model_dir=trained_model, device="cpu"))
    st.load_sync()
    assert st.status == "ready"
    assert st.loaded is not None
    assert st.loaded.source == {"type": "local"}
    assert st.loaded.model.embedding_model == FAKE
    assert len(st.loaded.model_json_sha256) == 64
    assert len(st.loaded.weights_sha256) == 64

    with patch("huggingface_hub.snapshot_download",
               return_value=str(trained_model)) as mock_dl:
        st_hub = ServiceState(Config(model_repo="arubrno/photo-clf",
                                     model_revision="v0.1", device="cpu"))
        st_hub.load_sync()
    mock_dl.assert_called_once_with(
        repo_id="arubrno/photo-clf",
        revision="v0.1",
        allow_patterns=["model.json", "weights.npz"],
    )
    assert st_hub.status == "ready"
    assert st_hub.loaded is not None
    assert st_hub.loaded.source == {
        "type": "huggingface", "repo": "arubrno/photo-clf", "revision": "v0.1"
    }


def test_loader_failure_state(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    st = ServiceState(Config(model_dir=empty, device="cpu"))
    st.load_sync()
    assert st.status == "failed"
    assert st.loaded is None
    assert st.error and "model.json" in st.error


# ── HTTP API tests ───────────────────────────────────────────────────────────

def test_probes_before_ready_and_on_failure(trained_model, tmp_path):
    st_loading = ServiceState(Config(model_dir=trained_model, device="cpu"))
    with TestClient(create_app(state=st_loading)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/info").status_code == 503
        assert client.post("/predict").status_code == 503

    empty = tmp_path / "empty"
    empty.mkdir()
    st_fail = ServiceState(Config(model_dir=empty, device="cpu"))
    st_fail.load_sync()
    with TestClient(create_app(state=st_fail)) as client:
        assert client.get("/health").status_code == 200
        r = client.get("/ready")
        assert r.status_code == 503
        assert "model.json" in r.json()["detail"]


def test_ready_info_and_predict_images(trained_model, dataset, tmp_path):
    cfg = Config(model_dir=trained_model, device="cpu", batch_size=2,
                 max_upload_mb=10.0, max_images=10)
    st = ServiceState(cfg)
    st.load_sync()

    p1 = dataset.parent / "field/sub0/img00.png"
    p2 = dataset.parent / "aerial/sub0/img00.png"
    b1, b2 = p1.read_bytes(), p2.read_bytes()

    before = set(trained_model.iterdir())
    with TestClient(create_app(state=st)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        info = client.get("/info")
        assert info.status_code == 200
        body = info.json()
        assert body["service"] == NAME
        assert body["version"] == __version__
        assert body["embedding_model"] == FAKE
        assert body["categories"] == ["aerial", "field", "object"]
        assert body["device"] == "cpu"
        assert body["precision"] == "fp32"
        assert body["model_source"] == {"type": "local"}
        assert body["limits"] == {"max_upload_mb": 10.0, "max_images": 10}

        resp = client.post(
            "/predict",
            files=[
                ("files", ("z_field.png", b1, "image/png")),
                ("files", ("a_aerial.png", b2, "image/png")),
            ],
        )
        assert resp.status_code == 200
        data = resp.json()
        preds = data["predictions"]
        assert [p["id"] for p in preds] == ["a_aerial.png", "z_field.png"]
        assert preds[0]["category"] == "aerial"
        assert preds[1]["category"] == "field"
        for p in preds:
            probs = p["probabilities"]
            assert list(probs.keys()) == ["aerial", "field", "object"]
            assert sum(probs.values()) == pytest.approx(1.0)
            assert p["confidence"] == pytest.approx(probs[p["category"]])

        # Verify in-response CreateAction paradata
        pd = data["paradata"]
        assert pd["@type"] == "CreateAction"
        assert pd["@id"].startswith("urn:uuid:")
        assert pd["instrument"]["@type"] == "SoftwareApplication"
        assert pd["instrument"]["softwareVersion"] == __version__
        assert pd["actionStatus"]["@id"].endswith("CompletedActionStatus")
        objs = {o["@id"]: o for o in pd["object"]}
        assert objs["#input-model"]["sha256"] == st.loaded.model_json_sha256
        assert objs["#input-model-weights"]["sha256"] \
            == st.loaded.weights_sha256
        assert objs["#param-embedding_model"]["value"] == FAKE
        assert objs["#param-device"]["value"] == "cpu"
        assert objs["#param-precision"]["value"] == "fp32"
        assert objs["#param-batch_size"]["value"] == 2
        assert objs["#param-fake_version"]["value"] == "1"
        img_col = objs["#input-images"]
        assert img_col["@type"] == "Collection"
        assert img_col["collectionSize"] == 2
        expected_digest = im_mod.set_digest({
            "z_field.png": hashlib.sha256(b1).hexdigest(),
            "a_aerial.png": hashlib.sha256(b2).hexdigest(),
        })
        assert img_col["sha256"] == expected_digest
        pd_text = json.dumps(pd)
        assert "z_field.png" not in pd_text
        assert "a_aerial.png" not in pd_text

    # No files written in model directory
    assert set(trained_model.iterdir()) == before
    assert data["warnings"] == []


def test_predict_returns_decoding_warnings(trained_model, dataset):
    from PIL import Image
    import io
    cfg = Config(model_dir=trained_model, device="cpu", batch_size=2,
                 max_upload_mb=10.0, max_images=10)
    st = ServiceState(cfg)
    st.load_sync()
    a = np.tile(np.linspace(0, 65535, 24), (16, 1)).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "TIFF")
    jpg = (dataset.parent / "field/sub0/img00.png").read_bytes()
    with TestClient(create_app(state=st)) as client:
        resp = client.post("/predict", files=[
            ("files", ("b.png", jpg, "image/png")),
            ("files", ("a.tif", buf.getvalue(), "image/tiff")),
        ])
    assert resp.status_code == 200
    data = resp.json()
    assert [p["id"] for p in data["predictions"]] == ["a.tif", "b.png"]
    assert [(w["id"], w["code"]) for w in data["warnings"]] \
        == [("a.tif", "bit-depth-reduced")]
    assert data["warnings"][0]["message"]
    objs = {o["@id"]: o for o in data["paradata"]["object"]}
    assert objs["#param-decoding_warnings:bit-depth-reduced"]["value"] == 1
    assert "a.tif" not in json.dumps(data["paradata"])


def test_lifespan_loads_model_in_background(trained_model):
    import time
    cfg = Config(model_dir=trained_model, device="cpu")
    with TestClient(create_app(cfg)) as client:
        assert client.get("/health").status_code == 200
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if client.get("/ready").status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/ready").status_code == 200
        assert client.get("/info").json()["embedding_model"] == FAKE


def test_predict_embeddings_and_validation(trained_model, dataset, tmp_path):
    cfg = Config(model_dir=trained_model, device="cpu")
    st = ServiceState(cfg)
    st.load_sync()

    emb_dir = tmp_path / "emb"
    assert cli_main(["embed", str(dataset.parent / "object/sub0"),
                     "--model", FAKE, "--out", str(emb_dir)]) == 0
    pq_bytes = (emb_dir / "embeddings.parquet").read_bytes()

    with TestClient(create_app(state=st)) as client:
        # Spy on embedder to ensure embeddings path does not run embed()
        before_calls = len(st.loaded.embedder.batches)
        resp = client.post(
            "/predict",
            files={"embeddings": ("vec.parquet", pq_bytes,
                                  "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.json()["warnings"] == []
        assert len(st.loaded.embedder.batches) == before_calls
        body = resp.json()
        assert len(body["predictions"]) == 6
        objs = {o["@id"]: o for o in body["paradata"]["object"]}
        assert objs["#input-embeddings"]["name"] == "vec.parquet"
        assert objs["#input-embeddings"]["contentSize"] == str(len(pq_bytes))
        assert objs["#input-embeddings"]["sha256"] \
            == hashlib.sha256(pq_bytes).hexdigest()

        # Wrong model in embeddings -> 422 naming both models
        wrong_p = tmp_path / "wrong.parquet"
        em.write(wrong_p, em.Embedded(["x"], np.ones((1, 12), np.float32),
                                      "fake:other"))
        r_wrong = client.post(
            "/predict",
            files={"embeddings": ("wrong.parquet", wrong_p.read_bytes(),
                                  "application/octet-stream")},
        )
        assert r_wrong.status_code == 422
        assert "fake:other" in r_wrong.json()["detail"]
        assert FAKE in r_wrong.json()["detail"]

        # Corrupt Parquet -> 422
        r_bad_pq = client.post(
            "/predict",
            files={"embeddings": ("bad.parquet", b"not parquet",
                                  "application/octet-stream")},
        )
        assert r_bad_pq.status_code == 422

        # Neither files nor embeddings -> 422
        assert client.post("/predict").status_code == 422

        # Both files and embeddings -> 422
        img_b = (dataset.parent / "field/sub0/img00.png").read_bytes()
        r_both = client.post(
            "/predict",
            files=[
                ("files", ("a.png", img_b, "image/png")),
                ("embeddings", ("v.parquet", pq_bytes,
                                "application/octet-stream")),
            ],
        )
        assert r_both.status_code == 422


def test_predict_422_and_413_limits(trained_model, dataset):
    img_b = (dataset.parent / "field/sub0/img00.png").read_bytes()
    cfg = Config(model_dir=trained_model, device="cpu",
                 max_images=2, max_upload_mb=0.01)  # ~10 KiB
    st = ServiceState(cfg)
    st.load_sync()

    with TestClient(create_app(state=st)) as client:
        # Corrupt image in batch -> 422 (all-or-nothing)
        r_corrupt = client.post(
            "/predict",
            files=[
                ("files", ("ok.png", img_b, "image/png")),
                ("files", ("bad.png", b"not an image", "image/png")),
            ],
        )
        assert r_corrupt.status_code == 422

        # Duplicate filename -> 422
        r_dup = client.post(
            "/predict",
            files=[
                ("files", ("same.png", img_b, "image/png")),
                ("files", ("same.png", img_b, "image/png")),
            ],
        )
        assert r_dup.status_code == 422

        # Too many images -> 413
        r_many = client.post(
            "/predict",
            files=[
                ("files", ("a.png", img_b, "image/png")),
                ("files", ("b.png", img_b, "image/png")),
                ("files", ("c.png", img_b, "image/png")),
            ],
        )
        assert r_many.status_code == 413

        # Oversized upload -> 413
        r_big = client.post(
            "/predict",
            files=[("files", ("big.png", b"\x00" * 20_000, "image/png"))],
        )
        assert r_big.status_code == 413


def test_main_fails_fast_without_model_and_healthcheck(monkeypatch):
    # __main__ exits 1 with message when neither MODEL_DIR nor MODEL_REPO set
    proc = subprocess.run(
        [sys.executable, "-m", "atrium_photo_classification.service"],
        env={"PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "MODEL_DIR or MODEL_REPO" in proc.stderr

    # healthcheck returns 1 on unreachable port, 0 on HTTP 200
    monkeypatch.setenv("PORT", "1")
    assert healthcheck.main() == 1

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv("PORT", "8765")
    with patch("urllib.request.urlopen", return_value=_FakeResp()) as m:
        assert healthcheck.main() == 0
    m.assert_called_once_with("http://127.0.0.1:8765/health", timeout=4)


# ── /embed ───────────────────────────────────────────────────────────────────

def _ready_state(trained_model, **kw):
    cfg = Config(model_dir=trained_model, device="cpu", batch_size=2, **kw)
    st = ServiceState(cfg)
    st.load_sync()
    return st


def test_embed_images(trained_model, dataset, tmp_path, monkeypatch):
    st = _ready_state(trained_model, max_upload_mb=10.0, max_images=10)
    b1 = (dataset.parent / "field/sub0/img00.png").read_bytes()
    b2 = (dataset.parent / "aerial/sub0/img00.png").read_bytes()
    before = set(trained_model.iterdir())
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    with TestClient(create_app(state=st)) as client:
        resp = client.post("/embed", files=[
            ("files", ("z_field.png", b1, "image/png")),
            ("files", ("a_aerial.png", b2, "image/png")),
        ])
    assert resp.status_code == 200
    data = resp.json()
    assert data["embedding_model"] == FAKE
    dim = data["dimension"]
    assert dim == st.loaded.embedder.dimension
    assert [e["id"] for e in data["embeddings"]] \
        == ["a_aerial.png", "z_field.png"]
    for e in data["embeddings"]:
        assert len(e["vector"]) == dim
        assert np.linalg.norm(e["vector"]) == pytest.approx(1.0, abs=1e-5)
    assert data["warnings"] == []

    pd = data["paradata"]
    assert pd["@type"] == "CreateAction"
    objs = {o["@id"]: o for o in pd["object"]}
    assert objs["#param-embedding_model"]["value"] == FAKE
    assert objs["#param-device"]["value"] == "cpu"
    assert objs["#param-precision"]["value"] == "fp32"
    assert objs["#param-batch_size"]["value"] == 2
    assert objs["#param-fake_version"]["value"] == "1"
    assert "#input-model" not in objs
    assert "#input-model-weights" not in objs
    assert objs["#input-images"]["collectionSize"] == 2
    assert objs["#input-images"]["sha256"] == im_mod.set_digest({
        "z_field.png": hashlib.sha256(b1).hexdigest(),
        "a_aerial.png": hashlib.sha256(b2).hexdigest(),
    })
    pd_text = json.dumps(pd)
    assert "z_field.png" not in pd_text and "a_aerial.png" not in pd_text
    # Nothing persisted: neither in the model directory nor the cwd.
    assert set(trained_model.iterdir()) == before
    assert list(cwd.iterdir()) == []


def test_embed_vector_matches_prediction_input(trained_model, dataset):
    st = _ready_state(trained_model, max_upload_mb=10.0, max_images=10)
    b = (dataset.parent / "field/sub0/img00.png").read_bytes()
    with TestClient(create_app(state=st)) as client:
        data = client.post("/embed", files=[
            ("files", ("x.png", b, "image/png"))]).json()
        pred = client.post("/predict", files=[
            ("files", ("x.png", b, "image/png"))]).json()
    vec = np.asarray(data["embeddings"][0]["vector"], np.float32)
    im, digest, _ = im_mod.decode(b)
    ref = em.embed_loaded([("x.png", im, digest)], st.loaded.embedder).vectors
    np.testing.assert_allclose(vec, ref[0], atol=1e-6)
    proba = st.loaded.model.predict_proba(vec[None, :])[0]
    probs = pred["predictions"][0]["probabilities"]
    assert list(probs.values()) == pytest.approx(proba.tolist())


def test_embed_warnings(trained_model, dataset):
    from PIL import Image
    import io
    st = _ready_state(trained_model, max_upload_mb=10.0, max_images=10)
    a = np.tile(np.linspace(0, 65535, 24), (16, 1)).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "TIFF")
    png = (dataset.parent / "field/sub0/img00.png").read_bytes()
    with TestClient(create_app(state=st)) as client:
        data = client.post("/embed", files=[
            ("files", ("b.png", png, "image/png")),
            ("files", ("a.tif", buf.getvalue(), "image/tiff")),
        ]).json()
    assert [(w["id"], w["code"]) for w in data["warnings"]] \
        == [("a.tif", "bit-depth-reduced")]
    objs = {o["@id"]: o for o in data["paradata"]["object"]}
    assert objs["#param-decoding_warnings:bit-depth-reduced"]["value"] == 1


def test_embed_errors_and_limits(trained_model, dataset):
    img_b = (dataset.parent / "field/sub0/img00.png").read_bytes()
    st_loading = ServiceState(Config(model_dir=trained_model, device="cpu"))
    with TestClient(create_app(state=st_loading)) as client:
        assert client.post("/embed", files=[
            ("files", ("a.png", img_b, "image/png"))]).status_code == 503

    st = _ready_state(trained_model, max_images=2, max_upload_mb=0.01)
    with TestClient(create_app(state=st)) as client:
        assert client.post("/embed").status_code == 422
        assert client.post("/embed", files=[
            ("files", ("ok.png", img_b, "image/png")),
            ("files", ("bad.png", b"not an image", "image/png")),
        ]).status_code == 422
        assert client.post("/embed", files=[
            ("files", ("same.png", img_b, "image/png")),
            ("files", ("same.png", img_b, "image/png")),
        ]).status_code == 422
        assert client.post("/embed", files=[
            ("files", (f"{c}.png", img_b, "image/png")) for c in "abc"
        ]).status_code == 413
        assert client.post("/embed", files=[
            ("files", ("big.png", b"\x00" * 20_000, "image/png"))
        ]).status_code == 413


def test_serve_without_model_fails(monkeypatch, capsys):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    assert cli_main(["serve"]) != 0
    assert "MODEL_DIR or MODEL_REPO" in capsys.readouterr().err


def test_serve_starts_service(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "atrium_photo_classification.service.__main__.main",
        lambda: calls.append(1) or 0)
    assert cli_main(["serve"]) == 0
    assert calls == [1]


def test_serve_without_service_extra(monkeypatch, capsys):
    monkeypatch.setitem(
        sys.modules, "atrium_photo_classification.service.__main__", None)
    assert cli_main(["serve"]) != 0
    err = capsys.readouterr().err
    assert "service" in err and "pip install" in err
