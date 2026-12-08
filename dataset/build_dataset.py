"""Build the labelled dataset as a Hugging Face imagefolder.

Temporary script of the `data` branch: it reads the working files of the
labelling (CVAT exports, label tables, the Digiarchiv snapshot) of the
ARÚB photo archive and writes

    OUT/train/<shard>/<file>.<ext>
    OUT/test/<shard>/<file>.<ext>
    OUT/train/metadata.csv, OUT/test/metadata.csv
        file_name, orig_id, label, dokument_typ, license, rights_holder

The split is the one used in development: annotated and confirmed
photos keep their sample's split, aerial photos are split by series
(Brno) and by locality (Prague), photos chosen by a model for manual
checks go to train only. Photos excluded during labelling are left out.

Licence and rights holder: a photo published in Digiarchiv (AMČR) gets
the licence and organisation of its AMČR record (OAI-PMH, cached);
any other photo is CC BY 4.0, rights holder ARÚB.

    python3 -I dataset/build_dataset.py --n59 DIR --thumbs DIR \\
        --ln-csv 'GLOB' --digiarchiv CSV --out OUT [--dry-run]

--dry-run prints the composition and writes nothing but OUT/plan.csv.
"""

import argparse
import csv
import glob
import hashlib
import json
import random
import re
import shutil
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

LABELS = {"terén": "field", "předmět": "object", "osobní": "personal",
          "událost": "event", "letecká": "aerial",
          "plán / mapa / kresba": "plan / map / drawing",
          "reprodukce jiná": "reproduction (other)", "nejasné": "unclear"}
TEST_SHARE = 0.15          # share of Brno series and Prague localities
PRAGUE_SEED = 59
SHARDS = 16
ARUB = "Archeologický ústav AV ČR, Brno, v.v.i."  # as in AMČR
ARUP = "Archeologický ústav AV ČR, Praha, v.v.i."
CC_BY = "CC BY 4.0"
OAI = ("https://api.aiscr.cz/2.2/oai?verb=GetRecord&metadataPrefix=oai_amcr"
       "&identifier=https://api.aiscr.cz/id/")
NS = {"a": "https://api.aiscr.cz/schema/amcr/2.2/"}
# AMČR licence entries (heslo id) -> SPDX-like short name
LICENCES = {"HES-001489": "CC BY-NC 4.0"}
THUMBS_IN_TSV = "/data/thumbs/"


def series(orig_id):
    """Series key: photos of one series never span train and test."""
    m = re.fullmatch(r"(N_\d+)_\d+", orig_id)
    if m:
        return m[1]
    m = re.fullmatch(r"(.*?)(\d+)", orig_id)
    if m:
        return f"{m[1]}{int(m[2]) // 10}"
    return orig_id


def rows(path, **kw):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, **kw))


def cvat_labels(xml):
    """orig_id -> label of a CVAT for images 1.1 export (one tag each)."""
    out = {}
    for im in ET.parse(xml).getroot().iter("image"):
        o = im.get("name").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        tags = [t.get("label") for t in im.iter("tag")]
        if len(tags) != 1:
            sys.exit(f"{xml}: image {o} has {len(tags)} tags")
        out[o] = tags[0]
    return out


class Plan:
    """Items keyed by asset (ARÚB) or ident_cely (Prague aerial)."""

    def __init__(self, excluded):
        self.items = {}
        self.excluded = excluded
        self.skipped = Counter()

    def add(self, key, orig_id, label, split, source, path, replace=False):
        if orig_id in self.excluded:
            self.skipped["excluded"] += 1
            return
        if label not in LABELS:
            sys.exit(f"{source}: unknown label {label!r} ({orig_id})")
        if key in self.items and not replace:
            self.skipped[f"{source}: already in {self.items[key]['source']}"] \
                += 1
            return
        self.items[key] = {"orig_id": orig_id, "label": LABELS[label],
                           "split": split, "source": source,
                           "path": str(path)}


def plan(a):
    n59 = Path(a.n59)
    excluded = {r["orig_id"] for r in rows(n59 / "vyrazene.csv")}
    p = Plan(excluded)
    emb = pq.read_table(n59 / "embeddingy_20261204.parquet",
                        columns=["asset_id", "orig_id"]).to_pydict()
    asset_of = {o: s for s, o in zip(emb["asset_id"], emb["orig_id"]) if o}
    preview = {r["asset_id"]: r["preview"].replace(
                   THUMBS_IN_TSV, a.thumbs.rstrip("/") + "/", 1)
               for r in rows(n59 / "nahledy_20261204.tsv", delimiter="\t")}

    # 1. annotation rounds: the sample's split (round 2 train, extra test)
    annotated = set()
    for sample, ann, split in (
            ("vzorek.csv", "anotace_20261206.csv", None),
            ("vzorek_osobni2.csv", "anotace_osobni2_20261206.csv", "train"),
            ("vzorek_test_osobni.csv", "anotace_test_osobni_20261206.csv",
             "test")):
        asset = {r["orig_id"]: r["asset_id"] for r in rows(n59 / sample)}
        for r in rows(n59 / ann):
            if not r["label"]:
                continue
            s = split or ("train" if r["sada"] == "trenink" else "test")
            k = asset[r["orig_id"]]
            p.add(k, r["orig_id"], r["label"], s, ann, preview[k])
            annotated.add(r["orig_id"])

    # 2. confirmed photos (fonds with a document tag); aerial from #56 no
    for r in rows(n59 / "potvrzene.csv"):
        if r["kategorie"] == "letecká" or r["orig_id"] in annotated:
            continue
        s = "train" if r["sada"] == "trenink" else "test"
        p.add(r["asset_id"], r["orig_id"], r["kategorie"], s,
              "potvrzene.csv", preview[r["asset_id"]])

    # 3. Brno aerial photos of Digiarchiv that are in the archive
    test_series = {series(i["orig_id"]) for i in p.items.values()
                   if i["split"] == "test"}
    for f in sorted(glob.glob(a.ln_csv)):
        for r in rows(f):
            if "Brno" not in r["organizace"] or \
                    r["dokument_typ_dokumentu"] == "letecká fotografie metody":
                continue
            o = re.sub(r"\s*\(původce\)\s*$", "",
                       r["dokument_oznaceni_originalu"]).strip()
            if o not in asset_of:
                p.skipped["Brno aerial without asset"] += 1
                continue
            if o in annotated and p.items.get(
                    asset_of[o], {}).get("label") != "aerial":
                p.skipped["Brno aerial annotated otherwise"] += 1
                continue
            # replaces a confirmed photo of the same asset, as in training
            k = asset_of[o]
            s = ("test" if series(o) in test_series or
                 random.Random(series(o)).random() < TEST_SHARE else "train")
            p.add(k, o, "letecká", s, "LN Brno", preview[k], replace=True)

    # 4. Prague aerial photos downloaded from Digiarchiv, split by locality
    d = pq.read_table(n59 / "digiarchiv_ln_emb.parquet",
                      columns=["ident_cely"]).column("ident_cely").to_pylist()
    desc = {r["ident_cely"]: r["popis"] or r["ident_cely"]
            for r in rows(n59 / "digiarchiv_ln_vyber.csv")}
    localities = sorted({desc[x] for x in d})
    random.Random(PRAGUE_SEED).shuffle(localities)
    test_loc = set(localities[:round(TEST_SHARE * len(localities))])
    for x in d:
        p.add(x, x, "letecká", "test" if desc[x] in test_loc else "train",
              "LN Praha", n59 / "digiarchiv_ln" / f"{x}.png")

    # 5. manual checks of model proposals (19-22, 29, E, F): train only
    for r in rows(n59 / "kontroly_anotace.csv"):
        k = r["asset_id"]
        if k in p.items:
            if r["kontrola"] != "29" or p.items[k]["label"] != "aerial":
                sys.exit(f"check {r['kontrola']}: {r['orig_id']} twice")
            continue
        p.add(k, r["orig_id"], r["label"], "train",
              f"check {r['kontrola']}", preview[k])
    for sample, xml, name in (
            ("vzorek_kontrola_e.csv", "kontrola_e_export", "check E"),
            ("vzorek_kontrola_f.csv", "kontrola_f_export", "check F")):
        lab = cvat_labels(n59 / xml / "annotations.xml")
        for r in rows(n59 / sample):
            if r["orig_id"] not in lab:
                p.skipped[f"{name}: no label"] += 1
                continue
            k = r["asset_id"]
            if k in p.items:
                if p.items[k]["label"] != LABELS[lab[r["orig_id"]]]:
                    sys.exit(f"{name}: {r['orig_id']} labelled otherwise")
                p.skipped[f"{name}: already labelled"] += 1
                continue
            p.add(k, r["orig_id"], lab[r["orig_id"]], "train", name,
                  preview[k])

    # Digiarchiv: ARÚB photos by the snapshot, Prague aerial by ident
    da = {r["orig_id"]: r["ident_cely"] for r in rows(a.digiarchiv)}
    for k, i in p.items.items():
        i["ident_cely"] = k if i["source"] == "LN Praha" \
            else da.get(i["orig_id"], "")
    return p


def file_name(orig_id, ext, used):
    """<shard>/<safe orig_id>.<ext>, unique within a split."""
    safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", orig_id)
    shard = int(hashlib.sha1(orig_id.encode()).hexdigest(), 16) % SHARDS
    name = f"{shard:02d}/{safe}{ext}"
    if name in used:
        sys.exit(f"file name collision: {name}")
    used.add(name)
    return name


def rights_holder(organisation, ident):
    """The institute itself, never a branch (Mikulčice is ARÚB)."""
    for prefix, holder in (("Archeologický ústav AV ČR, Brno", ARUB),
                           ("Archeologický ústav AV ČR, Praha", ARUP)):
        if organisation.startswith(prefix):
            return holder
    sys.exit(f"{ident}: unexpected organisation {organisation!r}")


def fetch_record(ident):
    """(licence, organisation) of an AMČR record."""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(OAI + ident, timeout=60) as r:
                xml = r.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if b"403 Forbidden" in xml:
        raise RuntimeError(f"{ident}: record not accessible")
    root = ET.fromstring(xml)
    lic = root.find(".//a:licence", NS)
    org = root.find(".//a:organizace", NS)
    if lic is None or org is None:
        raise RuntimeError(f"{ident}: no licence or organisation")
    return {"licence_id": lic.get("id"), "licence": lic.text,
            "organizace": org.text}


def records(idents, cache):
    """AMČR records, cached in a JSON lines file."""
    known = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # cut off by an interrupted run
                continue
            known[r["ident"]] = r
    todo = sorted(set(idents) - set(known))
    print(f"AMČR records: {len(known)} cached, {len(todo)} to fetch")
    with open(cache, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(4) as ex:
        for n, (ident, rec) in enumerate(zip(todo, ex.map(fetch_record,
                                                          todo)), 1):
            rec["ident"] = ident
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            known[ident] = rec
            if n % 250 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    return known


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n59", required=True, help="labelling working dir")
    ap.add_argument("--thumbs", required=True,
                    help="Immich thumbs directory (previews)")
    ap.add_argument("--ln-csv", required=True,
                    help="glob of the Digiarchiv aerial exports LN_*.csv")
    ap.add_argument("--digiarchiv", required=True,
                    help="snapshot of ARÚB photos in Digiarchiv (CSV)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=16,
                    help="parallel image copies (default 16)")
    a = ap.parse_args()

    p = plan(a)
    a.out.mkdir(parents=True, exist_ok=True)
    items = sorted(p.items.values(), key=lambda i: (i["split"], i["orig_id"]))
    with open(a.out / "plan.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["split", "orig_id", "label", "source",
                               "ident_cely", "path"],
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(items)
    print(f"{len(items)} items -> {a.out / 'plan.csv'}")
    print("skipped:", dict(p.skipped))
    for split in ("train", "test"):
        c = Counter(i["label"] for i in items if i["split"] == split)
        print(f"{split}: {sum(c.values())}", dict(sorted(c.items())))
    print("by source:", dict(Counter(i["source"] for i in items)))
    da = [i for i in items if i["ident_cely"]]
    print(f"in Digiarchiv: {len(da)}",
          dict(Counter(i["source"] for i in da)))
    missing = [i for i in items if not Path(i["path"]).is_file()]
    print(f"missing image files: {len(missing)}",
          [i["orig_id"] for i in missing[:5]])
    if a.dry_run:
        return
    if missing:
        sys.exit("missing image files, nothing written")

    recs = records([i["ident_cely"] for i in da],
                   a.out.parent / "amcr_records.jsonl")
    copies = []
    for split in ("train", "test"):
        meta, used = [], set()
        for i in (i for i in items if i["split"] == split):
            src = Path(i["path"])
            name = file_name(i["orig_id"], src.suffix.lower(), used)
            dst = a.out / split / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                copies.append((src, dst))
            if i["ident_cely"]:
                r = recs[i["ident_cely"]]
                if r["licence_id"] not in LICENCES:
                    sys.exit(f"unknown licence {r['licence_id']} "
                             f"{r['licence']!r} ({i['ident_cely']})")
                lic, holder = LICENCES[r["licence_id"]], \
                    rights_holder(r["organizace"], i["ident_cely"])
            else:
                lic, holder = CC_BY, ARUB
            meta.append({"file_name": name, "orig_id": i["orig_id"],
                         "label": i["label"], "dokument_typ": "",
                         "license": lic, "rights_holder": holder})
        with open(a.out / split / "metadata.csv", "w", encoding="utf-8",
                  newline="") as f:
            w = csv.DictWriter(f, list(meta[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(meta)
        print(f"{split}: {len(meta)} images -> {a.out / split}")
    print(f"copying {len(copies)} images, {a.jobs} at a time", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, _ in enumerate(ex.map(lambda c: copy(*c), copies), 1):
            if n % 1000 == 0:
                print(f"  {n}/{len(copies)}", flush=True)


def copy(src, dst):
    """Copy via a temporary name, so an interrupted run leaves no stub."""
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


if __name__ == "__main__":
    main()
