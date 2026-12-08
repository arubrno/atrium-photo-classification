"""Synthetic images, manifests and a deterministic fake embedder."""

import csv
import random

import numpy as np
import pytest
from PIL import Image

from atrium_photo_classification import embeddings as em

FAKE = "fake:rgb-2x2"
COLOURS = {"field": (200, 40, 40), "object": (40, 200, 40),
           "aerial": (40, 40, 200)}


class FakeEmbedder:
    """Embedding = pixels of the image shrunk to 2×2, as 12 floats."""

    dimension = 12

    def __init__(self, spec, device="auto", precision="fp32"):
        self.model_id = f"fake:{spec}"
        self.device = em.resolve_device(device, cuda_available=False)
        em.check_precision(precision, self.device)
        self.precision = precision
        self.batches = []

    def embed(self, images):
        self.batches.append(len(images))
        return np.stack([np.asarray(i.resize((2, 2)), np.float32).ravel()
                         for i in images])

    def versions(self):
        return {"fake": "1"}


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch):
    monkeypatch.setitem(em.BACKENDS, "fake", FakeEmbedder)


def make_image(path, colour, rnd, size=(24, 16)):
    path.parent.mkdir(parents=True, exist_ok=True)
    px = np.clip(np.array(colour) + rnd.normalvariate(0, 25), 0, 255)
    noise = np.random.default_rng(rnd.randrange(1 << 30)).normal(
        0, 20, (size[1], size[0], 3))
    arr = np.clip(px + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture
def dataset(tmp_path):
    """Images of three colour categories, nested, with a manifest.

    12 images per category, 9 train and 3 test; test rows of 'aerial'
    carry weight 2, the others 1.
    """
    rnd = random.Random(1)
    root = tmp_path / "ds"
    rows = []
    for cat, colour in COLOURS.items():
        for n in range(12):
            ext = "png" if n % 3 == 0 else "jpg"
            rel = f"{cat}/sub{n % 2}/img{n:02d}.{ext}"
            make_image(root / rel, colour, rnd)
            split = "test" if n >= 9 else "train"
            weight = 2 if (cat == "aerial" and split == "test") else 1
            rows.append({"id": rel, "label": cat, "split": split,
                         "weight": weight})
    rows.sort(key=lambda r: r["id"])
    manifest = root / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "label", "split", "weight"])
        w.writeheader()
        w.writerows(rows)
    return manifest


@pytest.fixture
def imagefolder(tmp_path):
    """The same three colour categories as a Hugging Face imagefolder.

    train/ and test/ with one metadata.csv each; extra columns license
    and rights_holder; images nested two levels below the split.
    """
    rnd = random.Random(2)
    root = tmp_path / "hf"
    for split, ns in (("train", range(9)), ("test", range(9, 12))):
        rows = []
        for cat, colour in COLOURS.items():
            for n in ns:
                rel = f"{cat[0]}{n % 2}/{cat}-{n:02d}.png"
                make_image(root / split / rel, colour, rnd)
                rows.append({"file_name": rel, "label": cat,
                             "license": "CC BY 4.0",
                             "rights_holder": "Example Institute"})
        with open(root / split / "metadata.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return root
