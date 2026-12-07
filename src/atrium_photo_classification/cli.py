"""Command line: embed, train, predict, evaluate."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import NAME, __version__
from . import dataset as ds
from . import embeddings as em
from . import evaluate as ev
from . import model as mdl
from . import predict as pr
from . import rundir
from .errors import ToolError
from .images import ImageRef, discover
from .rocrate import RunCrate

EMBEDDINGS = "embeddings.parquet"
PREDICTIONS = "predictions.csv"
METRICS = "metrics.json"


def _embed_refs(refs, model_id, crate, strict, a):
    embedder = em.get_embedder(model_id, a.device, a.precision)
    crate.param("device", embedder.device)
    crate.param("precision", embedder.precision)
    crate.param("batch_size", a.batch_size)
    for k, v in embedder.versions().items():
        crate.param(f"{k}_version", v)
    emb = em.embed_images(refs, embedder, a.batch_size)
    crate.input_images(len(refs), emb.image_digest)
    if emb.failed:
        crate.note(f"{len(emb.failed)} of {len(refs)} images could not "
                   f"be read.")
        if strict:
            raise ToolError(
                f"{len(emb.failed)} images could not be read",
                "\n".join(f"{i}: {why}" for i, why in emb.failed))
    return emb


def _rows_vectors(manifest, rows, embeddings, model_id, crate, a):
    """Vectors of manifest rows, from an embeddings file or the images."""
    if embeddings:
        emb = em.read(embeddings)
        crate.input_file("embeddings", embeddings, "embeddings file")
        em.check_model(emb, model_id, str(embeddings))
        index = {i: k for k, i in enumerate(emb.ids)}
        missing = [r.id for r in rows if r.id not in index]
        if missing:
            raise ToolError(f"{len(missing)} dataset ids are missing from "
                            f"the embeddings file", "\n".join(missing))
        return emb.vectors[[index[r.id] for r in rows]]
    refs = [ImageRef(r.id, manifest.root / r.id) for r in rows]
    emb = _embed_refs(refs, model_id, crate, strict=True, a=a)
    index = {i: k for k, i in enumerate(emb.ids)}
    return emb.vectors[[index[r.id] for r in rows]]


def cmd_embed(a, out, crate):
    crate.param("embedding_model", a.model)
    refs = discover(a.inputs)
    emb = _embed_refs(refs, a.model, crate, strict=False, a=a)
    crate.param("dimension", int(emb.vectors.shape[1]))
    em.write(out / EMBEDDINGS, emb)
    print(f"{len(emb.ids)} of {len(refs)} images embedded -> "
          f"{out / EMBEDDINGS}")
    if emb.failed:
        raise ToolError(f"{len(emb.failed)} images could not be read; "
                        f"the others were embedded")


def cmd_train(a, out, crate):
    manifest = ds.read(a.dataset)
    crate.input_file("dataset", a.dataset, "dataset manifest")
    rows = manifest.split("train")
    if not rows:
        raise ToolError("the manifest has no row with split 'train'")
    model_id = a.model
    if a.embeddings:
        declared = em.read(a.embeddings).model_id
        if model_id and declared and declared != model_id:
            raise ToolError(f"--model {model_id!r} differs from the model "
                            f"of the embeddings file {declared!r}")
        model_id = model_id or declared
    if not model_id:
        raise ToolError("give --model or --embeddings with a declared model")
    crate.param("embedding_model", model_id)
    for k in ("C", "class_weight", "max_iter"):
        crate.param(k, getattr(a, k))
    x = _rows_vectors(manifest, rows, a.embeddings, model_id, crate, a)
    from .rocrate import sha256_file
    m = mdl.train(x, [r.label for r in rows], model_id, a.C,
                  a.class_weight, a.max_iter, sha256_file(Path(a.dataset)))
    mdl.save(m, out)
    crate.param("categories", m.categories)
    print(f"model with {len(m.categories)} categories trained on "
          f"{len(rows)} rows -> {out}")


def _load_model(path, crate):
    m = mdl.load(path)
    crate.input_file("model", Path(path) / mdl.MODEL_JSON,
                     "model description")
    crate.input_file("model-weights", Path(path) / mdl.WEIGHTS,
                     "model weights")
    crate.param("embedding_model", m.embedding_model)
    return m


def cmd_predict(a, out, crate):
    m = _load_model(a.model_dir, crate)
    if a.embeddings:
        if a.inputs:
            raise ToolError("give images or --embeddings, not both")
        emb = em.read(a.embeddings)
        crate.input_file("embeddings", a.embeddings, "embeddings file")
        em.check_model(emb, m.embedding_model, str(a.embeddings))
    elif a.inputs:
        emb = _embed_refs(discover(a.inputs), m.embedding_model, crate,
                          strict=False, a=a)
    else:
        raise ToolError("give images or --embeddings")
    pr.write(out / PREDICTIONS, emb.ids, m.predict_proba(emb.vectors),
             m.categories)
    print(f"{len(emb.ids)} predictions -> {out / PREDICTIONS}")
    if emb.failed:
        raise ToolError(f"{len(emb.failed)} images could not be read; "
                        f"the others were classified")


def cmd_evaluate(a, out, crate):
    m = _load_model(a.model_dir, crate)
    manifest = ds.read(a.dataset)
    crate.input_file("dataset", a.dataset, "dataset manifest")
    rows = manifest.split("test")
    if not rows:
        raise ToolError("the manifest has no row with split 'test'")
    excluded = [r for r in rows if r.label not in m.categories]
    if excluded:
        print(f"{len(excluded)} test rows have a label the model does not "
              f"know and are excluded:", file=sys.stderr)
        for r in excluded:
            print(f"  {r.id}: {r.label}", file=sys.stderr)
        crate.note(f"{len(excluded)} test rows with unknown labels were "
                   f"excluded.")
    rows = [r for r in rows if r.label in m.categories]
    if not rows:
        raise ToolError("no test row has a label the model knows")
    x = _rows_vectors(manifest, rows, a.embeddings, m.embedding_model, crate,
                      a)
    proba = m.predict_proba(x)
    pred = [m.categories[k] for k in proba.argmax(axis=1)]
    true = [r.label for r in rows]
    result = {"test_rows": len(rows), "excluded_rows": len(excluded),
              "unweighted": ev.metrics(true, pred, m.categories)}
    crate.metric("accuracy", result["unweighted"]["accuracy"])
    crate.metric("macro_f1", result["unweighted"]["macro"]["f1"])
    if manifest.has_weight:
        w = np.array([r.weight for r in rows])
        result["weighted"] = ev.metrics(true, pred, m.categories, w)
        crate.metric("weighted_accuracy", result["weighted"]["accuracy"])
        crate.metric("weighted_macro_f1", result["weighted"]["macro"]["f1"])
    (out / METRICS).write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    pr.write(out / PREDICTIONS, [r.id for r in rows], proba, m.categories,
             labels=true)
    print(f"accuracy {result['unweighted']['accuracy']:.4f} on "
          f"{len(rows)} test rows -> {out / METRICS}")


def _positive(v: str) -> int:
    try:
        n = int(v)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, "
                                         f"got {v!r}")
    return n


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=NAME, description="Coarse content classification of "
                               "archaeological photographs.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def run_args(s):
        s.add_argument("--out", required=True, type=Path,
                       help="run directory for the outputs and the crate")
        s.add_argument("--overwrite", action="store_true",
                       help="replace a non-empty run directory")
        s.add_argument("--device", choices=em.DEVICES, default="auto",
                       help="where to embed images: auto (GPU if usable), "
                            "cpu or cuda (default auto)")
        s.add_argument("--batch-size", dest="batch_size", type=_positive,
                       default=em.BATCH,
                       help=f"images per batch (default {em.BATCH}); "
                            "lower it when the GPU runs out of memory")
        s.add_argument("--precision", choices=em.PRECISIONS, default="fp32",
                       help="fp16 halves GPU memory, needs cuda "
                            "(default fp32)")

    s = sub.add_parser("embed", help="compute embeddings of images")
    s.add_argument("inputs", nargs="+",
                   help="image files, directories or @list files")
    s.add_argument("--model", required=True,
                   help="embedding model, e.g. open_clip:<name>/<pretrained>")
    run_args(s)
    s.set_defaults(func=cmd_embed)

    s = sub.add_parser("train", help="train a classifier on a dataset")
    s.add_argument("--dataset", required=True, type=Path,
                   help="manifest CSV (id, label, split[, weight])")
    s.add_argument("--embeddings", type=Path,
                   help="precomputed embeddings instead of the images")
    s.add_argument("--model", help="embedding model when reading images")
    s.add_argument("--C", type=float, default=10.0,
                   help="inverse regularisation strength (default 10)")
    s.add_argument("--class-weight", dest="class_weight",
                   choices=["balanced", "none"], default="balanced")
    s.add_argument("--max-iter", dest="max_iter", type=int, default=3000)
    run_args(s)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("predict", help="classify images or embeddings")
    s.add_argument("model_dir", type=Path, help="model directory")
    s.add_argument("inputs", nargs="*",
                   help="image files, directories or @list files")
    s.add_argument("--embeddings", type=Path,
                   help="precomputed embeddings instead of images")
    run_args(s)
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("evaluate", help="measure a model on the test split")
    s.add_argument("model_dir", type=Path, help="model directory")
    s.add_argument("--dataset", required=True, type=Path,
                   help="manifest CSV (id, label, split[, weight])")
    s.add_argument("--embeddings", type=Path,
                   help="precomputed embeddings instead of the images")
    run_args(s)
    s.set_defaults(func=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if getattr(a, "class_weight", None) == "none":
        a.class_weight = None
    try:
        out = rundir.prepare(a.out, a.overwrite)
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    crate = RunCrate(a.command, out)
    try:
        a.func(a, out, crate)
    except ToolError as e:
        crate.write(error=str(e))
        print(f"error: {e}", file=sys.stderr)
        if e.detail:
            print(e.detail, file=sys.stderr)
        return 1
    except BaseException as e:
        crate.write(error=f"{type(e).__name__}: {e}")
        raise
    crate.write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
