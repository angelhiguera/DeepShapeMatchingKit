"""Aggregate the official mask scores and render the three prespecified cases."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from scripts.semantic_overlap.official_test.freeze import ARMS, METRICS, OUT, SEEDS, sha
from scripts.semantic_overlap.summarize_heldout import projection

MEASURES = list(METRICS)
BANDS = ("[0,0.25)", "[0.25,0.50)", "[0.50,0.75)", "[0.75,1]")


def summarize_seeds(frame, groups):
    long = frame.melt(id_vars=[*groups, "seed"], value_vars=MEASURES,
                      var_name="metric", value_name="value")
    return long.groupby([*groups, "metric"], as_index=False).agg(
        n_estimates=("value", "count"), mean=("value", "mean"), sample_sd=("value", "std"))


def render_cases(data, raw, out):
    iou = data[data.seed == "1234"].pivot(index=["source", "target"], columns="arm", values="iou")
    ordered = iou.assign(delta=iou.E6-iou.E2).reset_index().sort_values(["delta", "source", "target"])
    cases = ordered.iloc[[-1, (len(ordered)-1)//2, 0]].copy()
    cases["case"] = ["Largest gain", "Median change", "Largest decline"]
    cases.to_csv(out/"visual-cases.csv", index=False)
    colors = np.array([[.80, .83, .84], [.04, .52, .43]])
    methods = ["Ground truth", *ARMS, "EchoMatch"]
    fig, axes = plt.subplots(3, 7, figsize=(15, 7.8))
    fig.subplots_adjust(left=.025, right=.985, bottom=.08, top=.86, hspace=.70, wspace=.06)
    for i, row in enumerate(cases.itertuples()):
        zpath = raw/"vertices"/f"{row.source}__{row.target}.npz"
        with np.load(zpath) as z:
            tri, faces, shade = projection(z["verts"], z["faces"])
            gt = z["gt"]
            masks = [gt, *(z[f"{arm}_1234"] > 0 for arm in ARMS), z["EchoMatch_published"] > .5]
            for j, (ax, name, mask) in enumerate(zip(axes[i], methods, masks)):
                color = colors[mask[faces].astype(int)].mean(axis=1)*shade
                ax.add_collection(PolyCollection(tri, facecolors=color, edgecolors="face", linewidths=.18))
                ax.autoscale_view()
                ax.set_aspect("equal")
                ax.axis("off")
                if j == 0:
                    label = f"{gt.mean():.1%} overlap"
                else:
                    value = np.count_nonzero(mask & gt)/np.count_nonzero(mask | gt)
                    label = f"IoU {value:.3f}"
                ax.set_title(f"{name}\n{label}", fontsize=9, pad=2)
        top = axes[i, 0].get_subplotspec().get_position(fig).y1
        fig.text(.028, top+.043, f"{row.case}   ·   E6 − E2 {row.delta:+.3f}   ·   {row.source} → {row.target}",
                 fontsize=11, weight="semibold")
    fig.suptitle("Overlap on the source mesh", x=.025, y=.987, ha="left", fontsize=17, weight="bold")
    fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors, ("Outside overlap", "Overlap"))],
               loc="lower center", ncol=2, frameon=False, title="Seed 1234 for E2–E6")
    fig.savefig(out/"mask-comparison.png", dpi=155)
    plt.close(fig)


def archive_scores(raw, out):
    """Use one offset index for all predictors so metrics can be rescored offline."""
    names, offsets = [], [0]
    fields = {f"{arm}_{seed}":[] for arm in ARMS for seed in SEEDS}
    fields.update(EchoMatch_published=[], gt=[])
    for path in sorted((raw/"vertices").glob("*.npz")):
        with np.load(path) as arrays:
            names.append(path.stem)
            offsets.append(offsets[-1] + len(arrays["gt"]))
            for key, values in fields.items():
                values.append(arrays[key])
    np.savez_compressed(out/"vertex-scores.npz", direction=names, offsets=offsets,
                        **{key:np.concatenate(values) for key,values in fields.items()})


def report(raw, out):
    info = json.loads((raw/"evaluation.json").read_bytes())
    assert sha(raw/"per-direction.csv") == info["directions_sha256"]
    assert len(info["raw_sha256"]) == 100
    for name, digest in info["raw_sha256"].items():
        assert sha(raw/"vertices"/name) == digest
    data = pd.read_csv(raw/"per-direction.csv", dtype={"seed":str})
    assert len(data) == 1600 and np.isfinite(data[MEASURES]).all().all()
    assert not data.duplicated(["source", "target", "arm", "seed"]).any()
    assert data.groupby(["source", "target"]).size().eq(16).all()
    keys = ["arm", "seed"]
    assert data.groupby(keys).size().eq(100).all()
    assert data.groupby([*keys, "pair"]).size().eq(2).all()
    assert set(zip(data.arm, data.seed)) == {(a,str(s)) for a in ARMS for s in SEEDS} | {("EchoMatch","published")}
    ds = data.groupby([*keys,"pair"], as_index=False)[MEASURES].mean()
    ds.to_csv(out/"per-pair.csv", index=False)
    runs = data.groupby(keys, as_index=False)[MEASURES].mean()
    np.testing.assert_allclose(runs[MEASURES], ds.groupby(keys)[MEASURES].mean())
    manifest = json.loads((out/"selection.json").read_bytes())
    updates = {(r["arm"], str(r["seed"])):r["selected_update"] for r in manifest["runs"]}
    updates["EchoMatch","published"] = manifest["reference"]["update"]
    runs.insert(2, "update", [updates[a,s] for a,s in zip(runs.arm, runs.seed)])
    runs.to_csv(out/"per-seed.csv", index=False)
    summarize_seeds(runs, ["arm"]).to_csv(out/"mean-sd.csv", index=False)

    base = runs[runs.arm == "E2"].set_index("seed")[MEASURES]
    diffs = []
    for arm in (*ARMS[1:], "EchoMatch"):
        sub = runs[runs.arm == arm].set_index("seed")[MEASURES]
        if arm == "EchoMatch":
            # Pair this single fixed predictor with each E2 seed for the differences only.
            values = base.rsub(sub.iloc[0], axis="columns")
        else:
            values = sub - base
        diffs.append(values.reset_index().assign(arm=arm))
    paired = pd.concat(diffs)
    paired.to_csv(out/"paired-vs-e2.csv", index=False)
    summarize_seeds(paired, ["arm"]).to_csv(out/"paired-vs-e2-summary.csv", index=False)
    data["species"] = [" × ".join(sorted([s.split("_")[2],t.split("_")[2]])) for s,t in zip(data.source,data.target)]
    assert {s.split("_")[2] for s in data.source} == {"hippo", "horse", "cougar"}
    data["gt_overlap"] = [BANDS[min(int(f*4),3)] for f in data.gt_fraction]
    strata, summaries = [], []
    for k in ("species", "gt_overlap"):
        for label, sub in data.groupby(k):
            counts = dict(masks=sub[["source","target"]].drop_duplicates().shape[0], pairs=sub.pair.nunique())
            part = sub.groupby(keys, as_index=False)[MEASURES].mean()
            strata.append(part.assign(group=k, level=label, **counts))
            summaries.append(summarize_seeds(part, ["arm"]).assign(group=k, level=label, **counts))
    pd.concat(strata).to_csv(out/"subgroups-per-seed.csv", index=False)
    pd.concat(summaries).to_csv(out/"subgroups-summary.csv", index=False)
    archive_scores(raw, out)
    render_cases(data, raw, out)
    for name in ("evaluation.json","per-direction.csv"):
        shutil.copyfile(raw/name, out/name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    report(p.parse_args().raw, OUT)
