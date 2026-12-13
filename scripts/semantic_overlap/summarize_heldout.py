"""Summarize paired official-loader outputs and render fixed-rule extreme cases."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

METRICS = ["iou", "balanced_accuracy", "precision", "recall", "bce", "auroc", "average_precision",
           "gt_fraction", "pred_fraction"]
COLORS = np.array([[0.75, 0.79, 0.82], [0.07, 0.57, 0.49], [0.89, 0.44, 0.09], [0.58, 0.30, 0.70]])


def projection(verts, faces):
    # A single broadside orthographic projection and identical depth order for all three panels.
    centered = verts - verts.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    if axes[0, np.argmax(np.abs(axes[0]))] < 0:
        axes[0] *= -1
    # The PartialSMAL quadrupeds have their feet toward positive Y.
    if axes[1, 1] > 0:
        axes[1] *= -1
    axes[2] = np.cross(axes[0], axes[1])
    tri = (centered @ axes.T)[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([-.25, .35, .9])
    shade = .80 + .20 * np.abs(normals @ (light / np.linalg.norm(light)))
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    return tri[order, :, :2], faces[order], shade[order, None]


def case_figure(examples, raw, path, title):
    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 2.85*len(examples)+.7), squeeze=False)
    for row, (source, target, delta) in enumerate(examples):
        with np.load(raw / "vertices" / f"{source}__{target}.npz") as data:
            gt = data["gt"]
            triangles, faces, shade = projection(data["verts"], data["faces"])
            panels = [("Ground truth", gt.astype(int))]
            for arm in ("E0", "E1"):
                pred = data[arm] > 0
                state = np.select([gt & pred, ~gt & pred, gt & ~pred], [1, 2, 3], default=0)
                iou = np.count_nonzero(pred & gt) / np.count_nonzero(pred | gt)
                panels.append((f"{arm}   IoU {iou:.3f}", state))
        for ax, (label, state) in zip(axes[row], panels):
            color = COLORS[state[faces]].mean(axis=1) * shade
            ax.add_collection(PolyCollection(triangles, facecolors=color, edgecolors="face", linewidths=.18))
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(label, fontsize=11)
        axes[row, 0].text(0, -.10, f"{source} → {target}   Δ {delta:+.3f}",
                          transform=axes[row, 0].transAxes, fontsize=9, clip_on=False)
    fig.suptitle(title, x=.06, ha="left", fontsize=15, fontweight="bold")
    fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(COLORS, (
        "Outside overlap", "Overlap / true positive", "False positive", "Missed overlap"))],
        loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.04, right=.98, bottom=.12, top=.86, wspace=.06, hspace=.45)
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def differences(values):
    return dict(mean=float(values.mean()), std_population=float(values.std(ddof=0)),
                quantiles={str(q): float(values.quantile(q)) for q in (0,.1,.25,.5,.75,.9,1)},
                improved=int((values > 0).sum()), tied=int((values == 0).sum()), degraded=int((values < 0).sum()))


def summarize(raw, out):
    info = json.loads((raw / "evaluation.json").read_text())
    instances = pd.read_csv(raw / "instances.csv")
    keys = ["source", "target", "arm"]
    groups = instances.groupby(keys)
    assert groups.size().eq(2).all() and groups["map"].nunique().eq(2).all()
    assert groups["gt_positives"].nunique().eq(1).all()
    # Mean over occurrences first, even if a future platform produces small numerical differences.
    masks = groups[["vertices", "gt_positives", "pred_positives", "true_positives", *METRICS]].mean()
    wide = masks.unstack("arm")
    wide.columns = [f"{arm}_{metric}" for metric, arm in wide.columns]
    wide = wide.reset_index()
    for col in ("vertices", "gt_positives", "gt_fraction"):
        assert wide[f"E0_{col}"].equals(wide[f"E1_{col}"])
        wide[col] = wide.pop(f"E0_{col}")
        wide.drop(columns=f"E1_{col}", inplace=True)
    wide["iou_delta"] = wide.E1_iou - wide.E0_iou
    keys = [tuple(sorted(pair)) for pair in wide[["source", "target"]].itertuples(index=False, name=None)]
    wide["mesh_a"], wide["mesh_b"] = zip(*keys)
    pair_groups = wide.groupby(["mesh_a", "mesh_b"])
    assert pair_groups.size().eq(2).all()
    pairs = pair_groups[["E0_iou","E1_iou"]].mean().reset_index()
    pairs["iou_delta"] = pairs.E1_iou - pairs.E0_iou
    pairs = pairs.sort_values(["iou_delta","mesh_a","mesh_b"])
    assert len(wide) == info["unique_masks"] and len(wide)*2 == info["mask_instances"]
    macro = masks.groupby("arm")[METRICS].mean()
    official = instances.groupby("arm")[METRICS].mean()
    np.testing.assert_allclose(official, macro, rtol=0, atol=1e-12)
    for arm in ("E0", "E1"):
        np.testing.assert_allclose(pairs[f"{arm}_iou"].mean(), macro.loc[arm,"iou"])
    bins = np.minimum((wide.gt_fraction*4).astype(int),3)
    by_overlap = []
    for i, label in enumerate(("[0,0.25)", "[0.25,0.50)", "[0.50,0.75)", "[0.75,1]")):
        subset = wide[bins == i]
        by_overlap.append(dict(gt_overlap_band=label, masks=len(subset), pairs=len(subset.groupby(["mesh_a","mesh_b"])),
                               **subset[[f"{a}_{m}" for a in ("E0","E1") for m in METRICS if m!="gt_fraction"]
                                        + ["gt_fraction","iou_delta"]].mean().to_dict()))

    out.mkdir(parents=True, exist_ok=False)
    wide.to_csv(out/"masks.csv", index=False)
    pairs.to_csv(out/"pairs.csv", index=False)
    pd.DataFrame(by_overlap).to_csv(out/"overlap-bands.csv", index=False)
    for name in ("evaluation.json", "instances.csv"):
        shutil.copyfile(raw/name, out/name)
    stats = dict(official_instance_means=official.to_dict(orient="index"), unique_mask_means=macro.to_dict(orient="index"),
                 mask_iou_differences=differences(wide.iou_delta), pair_iou_differences=differences(pairs.iou_delta))
    (out/"summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    for pos, kind in ((0,"degradation"), (-1,"improvement")):
        p = pairs.iloc[pos]
        examples = wide[(wide.mesh_a==p.mesh_a) & (wide.mesh_b==p.mesh_b)]
        case_figure(list(examples[["source","target","iou_delta"]].itertuples(index=False, name=None)),
                    raw, out/f"pair-{kind}.png", f"Largest pair {kind}  ·  mean IoU change {p.iou_delta:+.3f}")
    ordered = wide.sort_values(["iou_delta","source","target"])
    case_figure(list(ordered.iloc[[-1,0]][["source","target","iou_delta"]].itertuples(index=False, name=None)),
                raw, out/"mask-extremes.png", "Largest directional mask gain and loss")
    fig, ax = plt.subplots(figsize=(7.4,3.8), layout="constrained")
    delta = wide.iou_delta
    lo = min(-.1, np.floor(delta.min()*10)/10)
    hi = max(.1, np.ceil(delta.max()*10)/10)
    ax.hist(delta, bins=np.linspace(lo,hi,round((hi-lo)*10)+1), color="#37758a", edgecolor="white")
    ax.axvline(0,color="#303030",lw=1)
    ax.set(title="Held-out IoU change by directional mask", xlabel="E1 minus E0 IoU", ylabel="Unique masks")
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"mask-iou-differences.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    summarize(args.raw,args.out)
