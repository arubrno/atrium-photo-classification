"""Figures for the model card, in the ATRIUM visual identity.

Reads the trained model (model.json, weights.npz), the dataset
(imagefolder with metadata.csv) and its embeddings, classifies the test
split and draws into OUT:

    confusion_matrix.png    A: rows = true category, share per row
    coverage.png            B: accuracy vs. share of photos kept by a
                               confidence threshold
    embedding_map.png       C: t-SNE of test embeddings, one panel per
                               category, misclassified photos marked
    examples.png            D: example test photos per category with the
                               predicted category and confidence

    python3 -I dataset/figures.py MODEL DATASET EMBEDDINGS KIT OUT

KIT is the unpacked "ATRIUM Communications Kit" (fonts, brandmark).
Needs numpy, pyarrow, matplotlib, scikit-learn, Pillow.
"""

import csv
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

# ATRIUM brand palette (Brand Guidelines, p. 11)
CLAY = "#A6503E"
SUNBLEACHED = "#E8DAC8"
SANDSTONE = "#D39770"
GRANITE = "#3A3736"
SURFACE = "#FFFFFF"
MUTED = "#8C8784"      # Granite at ~55 % on white: axes, secondary text
GRID = "#ECE7E1"

# threshold -> label offset (points): left of the point, above or below
THRESHOLDS = {0.5: (-12, -30), 0.7: (-12, -30), 0.9: (-12, -32),
              0.95: (-12, 14)}


def brand_fonts(kit: Path):
    for f in kit.rglob("Barlow-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Barlow", "font.size": 10,
        "text.color": GRANITE, "axes.labelcolor": GRANITE,
        "axes.edgecolor": MUTED, "xtick.color": GRANITE,
        "ytick.color": GRANITE, "axes.titleweight": "semibold",
        "axes.titlesize": 12, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.dpi": 200})


def title(fig, text, sub):
    fig.text(0.012, 0.985, text, ha="left", va="top", fontsize=15,
             fontweight="semibold", color=GRANITE)
    fig.text(0.012, 0.935, sub, ha="left", va="top", fontsize=10,
             color=MUTED)


def load(model_dir: Path, ds: Path, emb: Path):
    m = json.loads((model_dir / "model.json").read_text())
    w = np.load(model_dir / "weights.npz", allow_pickle=False)
    cats = m["categories"]
    t = pq.read_table(emb).to_pydict()
    index = {i: k for k, i in enumerate(t["id"])}
    rows = []
    for r in csv.DictReader(open(ds / "test" / "metadata.csv",
                                 encoding="utf-8")):
        rows.append({"id": f"test/{r['file_name']}", "label": r["label"]})
    x = np.asarray([t["embedding"][index[r["id"]]] for r in rows],
                   dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = x @ w["coef"].T + w["intercept"]
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    for r, pr in zip(rows, p):
        r["pred"] = cats[int(pr.argmax())]
        r["conf"] = float(pr.max())
    return cats, rows, x, m


def fig_confusion(cats, rows, out):
    n = len(cats)
    c = np.zeros((n, n), int)
    ix = {k: i for i, k in enumerate(cats)}
    for r in rows:
        c[ix[r["label"]], ix[r["pred"]]] += 1
    share = c / c.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list(
        "atrium", [SURFACE, SUNBLEACHED, SANDSTONE, CLAY])
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.87, bottom=0.2)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if c[i, j] == 0:
                continue
            dark = share[i, j] > 0.55
            ax.text(j, i, f"{share[i, j]:.0%}\n{c[i, j]}" if i == j
                    else f"{c[i, j]}", ha="center", va="center",
                    fontsize=9 if i == j else 8.5,
                    fontweight="semibold" if i == j else "regular",
                    color=SURFACE if dark else GRANITE)
    ax.set_xticks(range(n), cats, rotation=35, ha="right")
    ax.set_yticks(range(n), cats)
    ax.set_xlabel("predicted category")
    ax.set_ylabel("true category")
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    acc = np.trace(c) / c.sum()
    title(fig, "Confusion matrix (test split)",
          f"{c.sum():,} photos, accuracy {acc:.1%}. Diagonal: share "
          f"of the category recognised; elsewhere: number of photos.")
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)


def fig_coverage(rows, out):
    conf = np.array([r["conf"] for r in rows])
    ok = np.array([r["pred"] == r["label"] for r in rows])
    order = np.argsort(-conf)
    cov = np.arange(1, len(conf) + 1) / len(conf)
    acc = np.cumsum(ok[order]) / np.arange(1, len(conf) + 1)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.8, bottom=0.12)
    ax.plot(cov * 100, acc * 100, color=CLAY, linewidth=2)
    for th, offset in THRESHOLDS.items():
        kept = conf >= th
        cv, ac = kept.mean() * 100, ok[kept].mean() * 100
        ax.plot(cv, ac, "o", color=CLAY, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.annotate(f"confidence ≥ {th:g}\n{ac:.1f} % correct, "
                    f"{cv:.0f} % kept", (cv, ac), xytext=offset,
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=GRANITE)
    ax.set_xlim(0, 101)
    lo = np.floor(acc.min() * 100) - 1
    ax.set_ylim(lo, 100.5)
    ax.set_xlabel("photos kept, sorted by confidence (%)")
    ax.set_ylabel("accuracy of kept photos (%)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    title(fig, "Accuracy and coverage",
          "Keeping only predictions above a confidence threshold trades "
          "coverage for accuracy (test split).")
    fig.savefig(out / "coverage.png")
    plt.close(fig)


def fig_map(cats, rows, x, out):
    from sklearn.manifold import TSNE
    xy = TSNE(n_components=2, perplexity=40, init="pca",
              random_state=0).fit_transform(x)
    lab = np.array([r["label"] for r in rows])
    wrong = np.array([r["pred"] != r["label"] for r in rows])
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.07,
                        wspace=0.04, hspace=0.16)
    for ax, cat in zip(axes.ravel(), cats):
        ax.scatter(xy[:, 0], xy[:, 1], s=3, color=GRID, linewidths=0)
        mine = lab == cat
        ax.scatter(xy[mine & ~wrong, 0], xy[mine & ~wrong, 1], s=7,
                   color=SANDSTONE, linewidths=0)
        ax.scatter(xy[mine & wrong, 0], xy[mine & wrong, 1], s=22,
                   facecolor=CLAY, edgecolor=SURFACE, linewidths=0.8)
        ax.set_title(f"{cat}  ({mine.sum()}, {(mine & wrong).sum()} "
                     f"misclassified)", fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    from matplotlib.lines import Line2D
    dot = dict(marker="o", linestyle="", markeredgewidth=0)
    fig.legend(handles=[
        Line2D([], [], color=SANDSTONE, markersize=6, **dot,
               label="photo of the category, classified correctly"),
        Line2D([], [], color=CLAY, markersize=7, **dot,
               label="photo of the category, misclassified"),
        Line2D([], [], color=GRID, markersize=6, **dot,
               label="other test photos")],
        loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=3,
        frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.6)
    title(fig, "Map of the test photos",
          "t-SNE of the PE-Core embeddings; each panel highlights one "
          "category of the true labels. Positions only show neighbourhood.")
    fig.savefig(out / "embedding_map.png")
    plt.close(fig)


def fig_examples(cats, rows, ds, out, per=3):
    rnd = random.Random(59)
    fig, axes = plt.subplots(len(cats), per,
                             figsize=(per * 2.3 + 1.6, len(cats) * 2.05))
    fig.subplots_adjust(left=0.2, right=0.99, top=0.95, bottom=0.01,
                        wspace=0.05, hspace=0.25)
    for i, cat in enumerate(cats):
        pool = [r for r in rows if r["label"] == cat
                and r["pred"] == cat]
        pick = rnd.sample(pool, per)
        axes[i, 0].text(-0.08, 0.5, cat, transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=11,
                        fontweight="semibold")
        for ax, r in zip(axes[i], pick):
            im = Image.open(ds / r["id"]).convert("RGB")
            im = ImageOps.fit(im, (480, 360))
            ax.imshow(im)
            ax.set_title(f"{r['pred']} · {r['conf']:.2f}", fontsize=8,
                         color=MUTED, loc="left", pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.text(0.012, 0.995, "Example test photos", ha="left", va="top",
             fontsize=15, fontweight="semibold")
    fig.text(0.012, 0.978, "Randomly chosen, correctly classified; "
             "predicted category · confidence.", ha="left", va="top",
             fontsize=10, color=MUTED)
    fig.savefig(out / "examples.png", dpi=110)
    plt.close(fig)


def main():
    model, ds, emb, kit, out = map(Path, sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    brand_fonts(kit)
    cats, rows, x, _ = load(model, ds, emb)
    acc = np.mean([r["pred"] == r["label"] for r in rows])
    print(f"{len(rows)} test photos, accuracy {acc:.4f}")
    fig_confusion(cats, rows, out)
    fig_coverage(rows, out)
    fig_map(cats, rows, x, out)
    fig_examples(cats, rows, ds, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
