"""Give embeddings computed earlier the ids of the built dataset.

The images of the dataset are byte copies of the Immich previews and the
Digiarchiv previews that were embedded during development, under other
names. This script matches them through OUT/plan.csv of
build_dataset.py (asset id of a preview, ident of a Digiarchiv file) and
writes one embeddings file whose ids are the dataset ids
(`train/<shard>/<file>`). Every dataset image must get exactly one
vector; a vector found in two input files must agree in both.

    python3 -I dataset/rekey_embeddings.py DATASET OUT.parquet EMB.parquet...

For a published model, embed the dataset directory itself instead, so
that the run crate checksums the dataset images directly.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def key(path):
    """Asset id of an Immich preview, else the file stem (ident)."""
    name = path.rsplit("/", 1)[-1]
    if "_preview." in name:
        return name.split("_preview.")[0]
    return name.rsplit(".", 1)[0]


def main():
    ds, out, inputs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    plan = list(csv.DictReader(open(ds / "plan.csv", encoding="utf-8")))
    meta = {}
    for split in ("train", "test"):
        for r in csv.DictReader(open(ds / split / "metadata.csv",
                                     encoding="utf-8")):
            meta[(split, r["orig_id"])] = f"{split}/{r['file_name']}"
    want = {key(r["path"]): meta[(r["split"], r["orig_id"])] for r in plan}
    if len(want) != len(plan):
        sys.exit("two dataset images share a source key")

    model, vec = None, {}
    for f in inputs:
        t = pq.read_table(f)
        m = (t.schema.metadata or {}).get(b"embedding_model")
        if m is None or (model and m != model):
            sys.exit(f"{f}: embedding model {m!r} differs or is missing")
        model, md = m, t.schema.metadata
        ids = t.column("id").to_pylist()
        x = np.asarray(t.column("embedding").to_pylist(), dtype=np.float32)
        for i, v in zip(ids, x):
            k = key(i)
            if k not in want:
                continue
            if k in vec:
                cos = float(vec[k] @ v / np.linalg.norm(vec[k])
                            / np.linalg.norm(v))
                if cos < 0.9999:
                    sys.exit(f"{k}: vectors in two files differ ({cos})")
                continue
            vec[k] = v
    missing = sorted(set(want) - set(vec))
    if missing:
        sys.exit(f"{len(missing)} dataset images without a vector: "
                 f"{missing[:5]}")
    ids = sorted(want.values())
    back = {v: k for k, v in want.items()}
    table = pa.table({
        "id": pa.array(ids, pa.string()),
        "embedding": pa.array([vec[back[i]].tolist() for i in ids],
                              pa.list_(pa.float32()))})
    pq.write_table(table.replace_schema_metadata(md), out)
    print(f"{len(ids)} vectors, model {model.decode()} -> {out}")


if __name__ == "__main__":
    main()
