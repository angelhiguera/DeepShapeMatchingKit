"""Decompose the frozen seven group AUROCs, with a separate unresolved stratum."""

import csv

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Patch
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from geometry import (
    CATEGORIES,
    GRAY,
    GROUPS,
    LABEL_COLORS,
    OUT,
    ROOT,
    assignments,
    context_sheet,
    load,
    surface,
)
from scripts.semantic_overlap.descriptor_eval.score import write_csv
from scripts.semantic_overlap.descriptor_eval.within_region import SEEDS
from scripts.semantic_overlap.export_overlap_viewer import (
    validation_pairs,
    verified_predictions,
)

PREVIOUS = ROOT / "within-region-overlap"
STRATA = ("same", "opposite", "unresolved")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def counters(gt, logits, status):
    pos, neg = np.flatnonzero(gt), np.flatnonzero(~gt)
    delta = logits[pos, None] - logits[neg]
    ps, ns = status[pos, None], status[neg]
    resolved = np.isin(ps, ["A", "B"]) & np.isin(ns, ["A", "B"])
    masks = {
        "same": resolved & (ps == ns),
        "opposite": resolved & (ps != ns),
        "unresolved": ~resolved,
    }
    assert np.all(sum(m.astype(int) for m in masks.values()) == 1)
    result = {}
    for key, mask in {"original": np.ones_like(delta, bool), **masks}.items():
        values = delta[mask]
        wins, ties, losses = (
            int(test.sum()) for test in (values > 0, values == 0, values < 0)
        )
        result[key] = dict(
            comparisons=len(values),
            wins=wins,
            ties=ties,
            losses=losses,
            auroc=(wins + ties / 2) / len(values) if len(values) else "",
        )
    for key in ("comparisons", "wins", "ties", "losses"):
        assert sum(result[s][key] for s in STRATA) == result["original"][key]
    return result


def probability_sheet(meshes, pair, truth, scores, dest):
    fig, axes = plt.subplots(8, 4, figsize=(12, 15))
    fig.subplots_adjust(
        left=0.14, bottom=0.055, right=0.985, top=0.91, hspace=0.06, wspace=0.04
    )
    fig.suptitle(
        "Pair-conditioned overlap probabilities",
        y=0.993,
        fontsize=17,
        fontweight="bold",
    )
    handles = [
        Patch(color=c, label=l)
        for c, l in zip([*LABEL_COLORS, GRAY], [*CATEGORIES, "unlabeled"])
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.974),
        frameon=False,
        ncol=8,
        fontsize=9,
    )
    fig.text(
        0.5,
        0.928,
        "GT mask: green = overlap, gray = outside. Each mesh is shown from two opposite views.",
        ha="center",
    )
    cmap = plt.get_cmap("viridis")
    for k, name in enumerate(pair):
        m = meshes[name]
        gt = truth[name]
        colors = np.array([to_rgb(c) for c in [*LABEL_COLORS, GRAY]])[m["ids"]]
        fields = [
            ("Anatomy", colors),
            ("GT mask", np.where(gt[:, None], to_rgb("#158174"), to_rgb(GRAY))),
        ]
        for seed in SEEDS:
            for arm in ("E2", "E5"):
                fields.append(
                    (f"{arm} · {seed}", cmap(expit(scores[name, arm, seed]))[:, :3])
                )
        for row, (label, colors) in enumerate(fields):
            for view, (az, el) in enumerate([(0, 14), (180, -14)]):
                ax = axes[row, 2 * k + view]
                surface(ax, m, colors, (m["yaw"] + az, el), probability=row >= 2)
                if row == 0:
                    ax.set_title(name + (" · I" if view == 0 else " · II"), fontsize=9)
            if k == 0:
                pos = axes[row, 0].get_subplotspec().get_position(fig)
                fig.text(
                    0.12,
                    pos.y0 + pos.height / 2,
                    label,
                    ha="right",
                    va="center",
                    fontsize=11,
                )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        cax=fig.add_axes([0.32, 0.031, 0.42, 0.009]),
        orientation="horizontal",
    )
    bar.set_label("Overlap probability")
    fig.savefig(dest, dpi=130)
    plt.close(fig)


def main():
    original = read_csv(PREVIOUS / "group-auroc.csv")
    archived = {
        (r["source"], r["target"], r["category"], int(r["seed"])): r
        for r in original
        if r["category"] in ("foreleg", "hind leg")
    }
    assert set(archived) == {(*g, s) for g in GROUPS for s in SEEDS}
    meshes = {src: load(src) for src, _, _ in GROUPS}
    audits = {
        k: assignments(meshes[k[0]], *k)
        for k in dict.fromkeys(
            [(s, c) for s, t, c in GROUPS] + [(t, c) for s, t, c in GROUPS]
        )
    }
    # Reviewed geometry is now fixed. Only at this point load directional GT or network outputs.
    pairs = validation_pairs()
    scores, truth = {}, {}
    for pair, batch in pairs.items():
        for shape in batch.values():
            name = shape["name"][0]
            if name in meshes:
                assert name not in truth and set(pair) == next(
                    {s, t} for s, t, _ in GROUPS if s == name
                )
                np.testing.assert_array_equal(
                    shape["verts"][0].numpy(), meshes[name]["v"].astype("f4")
                )
                truth[name] = shape["partiality_mask"].flatten().numpy().astype(bool)
    checkpoints = []
    for arm in ("E2", "E5"):
        for seed in SEEDS:
            preds, sha = verified_predictions(pairs, arm, seed, return_logits=True)
            checkpoints.append(dict(model=arm, seed=seed, step=15200, sha256=sha))
            for (_, name), (logits, _) in preds.items():
                if name in meshes:
                    scores[name, arm, seed] = logits
    records, counts, summary, vertices = [], [], [], []
    for i, (src, tgt, cat) in enumerate(GROUPS, 1):
        m = meshes[src]
        idx = np.flatnonzero(m["ids"] == CATEGORIES.index(cat))
        status = audits[src, cat][idx]
        gt = truth[src][idx]
        assert np.all(status != "")
        meta = dict(group=i, source=src, target=tgt, category=cat)
        for v, s in zip(idx, status):
            vertices.append(dict(**meta, source_vertex=v, assignment=s))
        for s in ("A", "B", "attachment", "mislabeled"):
            counts.append(
                dict(
                    **meta,
                    assignment=s,
                    positive=int((gt & (status == s)).sum()),
                    negative=int((~gt & (status == s)).sum()),
                )
            )
        for arm in ("E2", "E5"):
            runs = []
            for seed in SEEDS:
                ref = archived[src, tgt, cat, seed]
                assert (gt.sum(), (~gt).sum()) == (
                    int(ref["positive"]),
                    int(ref["negative"]),
                )
                logits = scores[src, arm, seed][idx]
                result = counters(gt, logits, status)
                runs.append(result)
                np.testing.assert_allclose(
                    [roc_auc_score(gt, logits), result["original"]["auroc"]],
                    float(ref[arm]),
                    atol=1e-12,
                    rtol=0,
                )
                for s, r in result.items():
                    records.append(dict(**meta, model=arm, seed=seed, subset=s, **r))
            for subset in ("original", *STRATA):
                n = runs[0][subset]["comparisons"]
                vals = [r[subset]["auroc"] for r in runs]
                summary.append(
                    dict(
                        **meta,
                        model=arm,
                        subset=subset,
                        comparisons=n,
                        mean_auroc=np.mean(vals) if n else "",
                        sd_auroc=np.std(vals, ddof=1) if n else "",
                    )
                )
    write_csv(OUT / "vertices.csv", vertices)
    write_csv(OUT / "limb-counts.csv", counts)
    write_csv(OUT / "per-seed.csv", records)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "checkpoints.csv", checkpoints)
    drawn = set()
    for src, tgt, cat in GROUPS:
        pair = tuple(sorted((src, tgt)))
        stem = "--".join(pair)
        if pair not in drawn:
            probability_sheet(meshes, pair, truth, scores, OUT / (stem + ".png"))
            drawn.add(pair)
        if (pair, cat) not in drawn:
            context_sheet(
                meshes, *pair, cat, OUT / (stem + "--" + cat.replace(" ", "-") + ".png")
            )
            drawn.add((pair, cat))


if __name__ == "__main__":
    main()
