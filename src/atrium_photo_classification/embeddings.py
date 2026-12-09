"""Embedding images and the embeddings file."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .errors import ToolError
from .images import ImageRef, load, set_digest

KEY_MODEL, KEY_DIM, KEY_NORM = b"embedding_model", b"dimension", b"normalized"
BATCH = 32
DEVICES = ("auto", "cpu", "cuda")
PRECISIONS = ("fp32", "fp16")


def resolve_device(requested: str, cuda_available: bool) -> str:
    """Device to embed on: 'auto' prefers CUDA, 'cuda' requires it."""
    if requested not in DEVICES:
        raise ToolError(f"unknown device {requested!r}; expected one of "
                        f"{', '.join(DEVICES)}")
    if requested == "cuda" and not cuda_available:
        raise ToolError("--device cuda: no usable CUDA device (is the "
                        "installed PyTorch a CUDA build?)")
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    return requested


def check_precision(precision: str, device: str) -> None:
    """Half precision is for GPU memory; refuse it elsewhere."""
    if precision not in PRECISIONS:
        raise ToolError(f"unknown precision {precision!r}; expected one "
                        f"of {', '.join(PRECISIONS)}")
    if precision == "fp16" and device != "cuda":
        raise ToolError(f"--precision fp16 needs a CUDA device, the "
                        f"device used is {device!r}")


class Embedder(Protocol):
    model_id: str
    dimension: int
    device: str
    precision: str

    def embed(self, images: list) -> np.ndarray: ...

    def versions(self) -> dict[str, str]: ...


class OpenClipEmbedder:
    """CLIP/SigLIP via open_clip; model id 'open_clip:<name>/<pretrained>'."""

    def __init__(self, spec: str, device: str = "auto",
                 precision: str = "fp32"):
        try:
            import open_clip
            import torch
        except ImportError as e:
            raise ToolError(
                "embedding images needs the 'embed' extra: "
                "pip install 'atrium-photo-classification[embed]'") from e
        name, sep, pretrained = spec.partition("/")
        if not sep or not name or not pretrained:
            raise ToolError(f"open_clip model must be '<name>/<pretrained>', "
                            f"got {spec!r}")
        self._torch, self._open_clip = torch, open_clip
        self.device = resolve_device(device, torch.cuda.is_available())
        check_precision(precision, self.device)
        self.precision = precision
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=pretrained, device=self.device)
        if precision == "fp16":
            self.model.half()
        self.model.eval()
        self.model_id = f"open_clip:{name}/{pretrained}"
        with torch.no_grad():
            from PIL import Image
            probe = self.embed([Image.new("RGB", (32, 32))])
        self.dimension = int(probe.shape[1])

    def embed(self, images: list) -> np.ndarray:
        torch = self._torch
        x = torch.stack([self.preprocess(i) for i in images]).to(self.device)
        if self.precision == "fp16":
            x = x.half()
        with torch.no_grad():
            return self.model.encode_image(x).float().cpu().numpy()

    def versions(self) -> dict[str, str]:
        v = {"torch": self._torch.__version__,
             "open_clip": self._open_clip.__version__}
        try:
            import transformers
            v["transformers"] = transformers.__version__
        except ImportError:
            pass
        return v


# Backends by the namespace of the model id; tests register a fake one.
BACKENDS = {"open_clip": OpenClipEmbedder}


def get_embedder(model_id: str, device: str = "auto",
                 precision: str = "fp32") -> Embedder:
    ns, sep, spec = model_id.partition(":")
    if not sep or ns not in BACKENDS:
        raise ToolError(f"unknown embedding model {model_id!r}; expected "
                        f"'<backend>:<model>' with backend in "
                        f"{sorted(BACKENDS)}")
    return BACKENDS[ns](spec, device, precision)


def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return (x / n).astype(np.float32)


@dataclass
class Embedded:
    ids: list[str]
    vectors: np.ndarray            # (n, dimension), unit length
    model_id: str
    image_digest: str | None = None  # checksum of the image set, if read
    failed: list[tuple[str, str]] | None = None  # (id, reason)
    warnings: list[tuple[str, str, str]] | None = None  # (id, code, message)


def embed_loaded(items: list[tuple[str, object, str]], embedder: Embedder,
                 batch_size: int = BATCH) -> Embedded:
    """Embed already-decoded (id, image, sha256) items in batches."""
    if batch_size < 1:
        raise ToolError(f"batch size must be at least 1, got {batch_size}")
    ids, vecs, digests = [], [], {}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        vecs.append(np.asarray(embedder.embed([im for _, im, _ in chunk]),
                               dtype=np.float32))
        for item_id, _, digest in chunk:
            ids.append(item_id)
            digests[item_id] = digest
    x = (np.concatenate(vecs) if vecs
         else np.zeros((0, embedder.dimension), np.float32))
    return Embedded(ids, normalize(x), embedder.model_id,
                    set_digest(digests), [])


def embed_images(refs: list[ImageRef], embedder: Embedder,
                 batch_size: int = BATCH) -> Embedded:
    """Embed readable images; unreadable ones are collected, not fatal."""
    if batch_size < 1:
        raise ToolError(f"batch size must be at least 1, got {batch_size}")
    ids, vecs, digests, failed, warnings = [], [], {}, [], []
    batch_ids, batch = [], []

    def flush():
        if batch:
            vecs.append(np.asarray(embedder.embed(batch), dtype=np.float32))
            ids.extend(batch_ids)
            batch.clear()
            batch_ids.clear()

    for r in refs:
        try:
            im, digest, image_warnings = load(r.path)
        except Exception as e:  # noqa: BLE001 - any decoding failure
            failed.append((r.id, f"{type(e).__name__}: {e}"))
            print(f"cannot read {r.path}: {e}", file=sys.stderr)
            continue
        for code, message in image_warnings:
            warnings.append((r.id, code, message))
            print(f"warning: {r.path}: {code}: {message}", file=sys.stderr)
        digests[r.id] = digest
        batch.append(im)
        batch_ids.append(r.id)
        if len(batch) == batch_size:
            flush()
    flush()
    x = (np.concatenate(vecs) if vecs
         else np.zeros((0, embedder.dimension), np.float32))
    return Embedded(ids, normalize(x), embedder.model_id,
                    set_digest(digests), failed, warnings)


def write(path: Path, emb: Embedded) -> None:
    if len(set(emb.ids)) != len(emb.ids):
        raise ToolError("duplicate ids in embeddings")
    dim = emb.vectors.shape[1]
    table = pa.table({
        "id": pa.array(emb.ids, pa.string()),
        "embedding": pa.array(list(emb.vectors.astype(np.float32)),
                              pa.list_(pa.float32()))})
    table = table.replace_schema_metadata({
        KEY_MODEL: emb.model_id.encode(), KEY_DIM: str(dim).encode(),
        KEY_NORM: b"true"})
    pq.write_table(table, path)


def _parse_table(table: pa.Table, source: str) -> Embedded:
    if not {"id", "embedding"} <= set(table.column_names):
        raise ToolError(f"{source}: columns 'id' and 'embedding' required")
    meta = table.schema.metadata or {}
    model = meta.get(KEY_MODEL, b"").decode()
    ids = table.column("id").to_pylist()
    if len(set(ids)) != len(ids):
        raise ToolError(f"{source}: duplicate ids")
    rows = table.column("embedding").to_pylist()
    if rows and len({len(r) for r in rows}) != 1:
        raise ToolError(f"{source}: vectors of different lengths")
    x = np.asarray(rows, dtype=np.float32).reshape(len(rows), -1)
    if KEY_DIM in meta and rows and int(meta[KEY_DIM]) != x.shape[1]:
        raise ToolError(f"{source}: declared dimension {meta[KEY_DIM]!r} "
                        f"differs from the vectors ({x.shape[1]})")
    return Embedded(ids, normalize(x), model)


def read(path: Path) -> Embedded:
    """Read an embeddings file; vectors come back unit length."""
    path = Path(path)
    if not path.is_file():
        raise ToolError(f"embeddings file {path} not found")
    try:
        table = pq.read_table(path)
    except (pa.ArrowInvalid, OSError) as e:
        raise ToolError(f"{path}: invalid Parquet file: {e}") from None
    return _parse_table(table, str(path))


def read_bytes(data: bytes, source: str = "embeddings.parquet") -> Embedded:
    """Read embeddings from raw Parquet bytes; vectors come back unit length."""
    try:
        table = pq.read_table(pa.BufferReader(data))
    except (pa.ArrowInvalid, OSError) as e:
        raise ToolError(f"{source}: invalid Parquet file: {e}") from None
    return _parse_table(table, source)


def check_model(emb: Embedded, expected: str, source: str) -> None:
    """Refuse embeddings that do not declare the expected model."""
    if not emb.model_id:
        raise ToolError(f"{source}: the embedding model is not declared; "
                        f"expected {expected!r}")
    if emb.model_id != expected:
        raise ToolError(f"{source}: embeddings from model "
                        f"{emb.model_id!r}, but the classifier needs "
                        f"{expected!r}")
