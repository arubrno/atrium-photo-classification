# Dataset build (temporary branch `data`)

This branch holds what is needed to assemble the training dataset from
the working files of the labelling at ARÚB. It is not merged into `main`
and is deleted when development ends; the published dataset (with its
own RO-Crate) is what makes the work reproducible.

## build_dataset.py

Builds the dataset as a Hugging Face imagefolder:

```
OUT/train/metadata.csv   OUT/train/<shard>/<orig_id>.<ext>
OUT/test/metadata.csv    OUT/test/<shard>/<orig_id>.<ext>
```

`metadata.csv`: `file_name`, `orig_id`, `label`, `dokument_typ`,
`license`, `rights_holder`. Images are copied unchanged (Immich previews,
Digiarchiv previews), so embeddings computed earlier from the same
files stay valid. `dokument_typ` is empty in the first version.

Composition and split (as in development):

- annotation rounds: the split of their sample (round 2 train only,
  the extra personal test set test only); photos excluded during
  labelling are left out;
- confirmed photos of fonds with a document tag: the split of the
  sample; aerial photos from the corrections of #56 are not used;
- aerial photos of Digiarchiv: Brno by series (15 % of series and the
  series of the test set go to test), Prague by locality (15 %);
- manual checks of model proposals (tasks 19-22, 29, checks E and F):
  train only, because a model chose them.

Licence: a photo published in Digiarchiv (AMČR) gets the licence and
organisation of its AMČR record (OAI-PMH `GetRecord`, cached in
`amcr_records.jsonl` next to `OUT`); any other photo is CC BY 4.0 with
ARÚB as rights holder.

```sh
python3 -I dataset/build_dataset.py --n59 _temp/n59 \
    --thumbs /mnt/x/fotoarchiv/immich-data/library/thumbs \
    --ln-csv "$HOME/Stažené/LN_*.csv" \
    --digiarchiv _temp/digiarchiv_foto.csv --out _temp/n59/dataset/hf \
    [--dry-run]
```

`--dry-run` writes only `OUT/plan.csv` and prints the composition.
Needs `pyarrow`.

## rekey_embeddings.py

Gives embeddings computed during development (from the same preview
files) the ids of the built dataset, through `OUT/plan.csv`; every
dataset image gets exactly one vector. For a published model, embed the
dataset directory itself instead, so that the run crate checksums the
dataset images directly.

```sh
python3 -I dataset/rekey_embeddings.py _temp/n59/dataset/hf \
    pe_embeddings.parquet EMB.parquet [EMB.parquet ...]
```
