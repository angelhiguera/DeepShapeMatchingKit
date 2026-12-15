"""Decompose historical validation matches into region and within-region outcomes."""
import json
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset, check_file
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.descriptor_eval.score import MANIFEST, ROOT, WORK, norm, write_csv
from scripts.semantic_overlap.dino_controls import historical
from utils.collate_utils import custom_collate_fn

OUT = ROOT / "within-region-retrieval"
STEPS = (2500, 15200)
SEEDS = (1234, 42, 2027)
CASES = ("both_correct", "region_only", "within_only", "neither")
METRICS = (*CASES, "within_recall_10")
HYBRID = "E5 region + DINO within"


def read(path):
    return json.loads(path.read_bytes())


def population():
    check_file(MANIFEST, "9df7e33ab996a7c2c8128c50511d3188e5d4aed09c3bc9e9fb2291ad31c51d3c")
    manifest = read(MANIFEST)
    train = WORK / "train"
    for line in (ROOT / "e6-lambda005/validation-cache.sha256").read_text().splitlines():
        digest, name = line.split()
        if name.startswith(("train/dino/", "train/diffusion/")):
            check_file(WORK / name, digest)
    dataset = AnatomicalPartialSMALDataset(data_root=str(train), subset_manifest=MANIFEST, load_anatomy=True,
                                          return_corr=True, return_dist=False, return_dino=True,
                                          return_faces=True, return_evecs=True, num_evecs=50)
    labels = {n: v.numpy() for n, v in dataset.anatomical_ids.items()}
    records = read(MANIFEST.parents[1] / "coverage.json")["meshes"]
    for name in labels:
        check_file(Path(records[name]["annotation"]), manifest["meshes"][name]["annotation_sha256"])

    meshes, directions, coverage = {}, [], []
    for i, pair in enumerate(manifest["pairs"]):
        a, b = pair["meshes"]
        cross = a.split("_", 2)[2] != b.split("_", 2)[2]
        if cross:
            for shape in custom_collate_fn([dataset[i]]).values():
                n = shape["name"][0]
                assert shape["verts"].shape[1] == shape["dino"].shape[1] == len(labels[n])
                meshes[n] = {k: shape[k] for k in ("dino", "operators")}
        for d in pair["directions"]:
            src, tgt = d["source"], d["target"]
            raw = np.loadtxt(train / "maps" / d["map"], dtype=np.int64)
            assert raw.shape == (len(labels[src]),) and raw.min() >= -1 and raw.max() < len(labels[tgt])
            mapped = np.flatnonzero(raw >= 0)
            annotated = mapped[labels[tgt][raw[mapped]] >= 0]
            category_count = len(np.unique(labels[tgt][labels[tgt] >= 0]))
            q = annotated if cross and category_count >= 2 else annotated[:0]
            coverage.append(dict(pair="|".join((a, b)), source=src, target=tgt, cross_identity=cross,
                                 mapped=len(mapped), annotated_gt=len(annotated), target_categories=category_count,
                                 eligible=len(q), eligible_without_source_label=int((labels[src][q] < 0).sum())))
            if len(q):
                directions.append((src, tgt, q, raw[q]))
    return meshes, labels, directions, coverage


def predict_regions(source_queries, target, categories, pools):
    centers = np.stack([target[idx].mean(axis=0) for idx in pools])
    scores = source_queries @ centers.T
    unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
    return np.where(unique, categories[scores.argmax(axis=1)], -1)


def outcomes(source, target, target_ids, queries, gt):
    categories = np.unique(target_ids[target_ids >= 0])
    pools = [np.flatnonzero(target_ids == k) for k in categories]
    truth = target_ids[gt]
    region = predict_regions(source[queries], target, categories, pools) == truth
    within = np.zeros(len(queries), dtype=bool)
    for k, idx in zip(categories, pools):
        select = np.flatnonzero(truth == k)
        if len(select):
            # idx is increasing, so stable sorting breaks ties by original target vertex index.
            similarities = source[queries[select]] @ target[idx].T
            order = np.argsort(-similarities, axis=1, kind="stable")
            budget = (len(idx) + 9) // 10
            within[select] = (idx[order[:, :budget]] == gt[select, None]).any(axis=1)
    return np.column_stack((region, within))


def decisions(fields, labels, directions):
    return np.concatenate([outcomes(fields[a], fields[b], labels[b], q, gt) for a, b, q, gt in directions])


def percentages(flags):
    region, within = flags.T
    counts = [mask.sum() for mask in (region & within, region & ~within, ~region & within, ~region & ~within)]
    assert sum(counts) == len(flags)
    return {k: 100 * int(n) / len(flags) for k, n in zip(METRICS, [*counts, within.sum()])}


def summary_and_figure(rows, step):
    summaries = []
    for name in ("DINO", "E2", "E5", HYBRID):
        group = [r for r in rows if r["model"] == name and r["step"] in ("", step)]
        assert len(group) == (1 if name == "DINO" else 3)
        row = dict(step=step, model=name)
        for k in METRICS:
            vals = [r[k] for r in group if r[k] != ""]
            row[k + "_mean"] = mean(vals) if vals else ""
            row[k + "_sd"] = stdev(vals) if len(vals) > 1 else ""
        summaries.append(row)
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    left = np.zeros(3)
    for k, legend, color in zip(CASES, ("Both correct", "Region only", "Within-region only", "Neither"),
                                ("#16746B", "#8AD1B8", "#ECAF45", "#CBD0D9")):
        values = np.array([r[k + "_mean"] for r in summaries[:3]])
        ax.barh(["DINO", "E2", "E5"], values, left=left, color=color, height=.65, label=legend)
        for y, (start, width) in enumerate(zip(left, values)):
            if width >= 5:
                ax.text(start + width / 2, y, f"{width:.1f}", va="center", ha="center",
                        color="white" if k == "both_correct" else "#16212B", fontsize=9)
        left += values
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Share of eligible mapped queries", title=f"Reserved validation · {step:,} updates")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=4, frameon=False, fontsize=9)
    fig.savefig(OUT / f"outcomes-{step}.png", dpi=180)
    plt.close(fig)
    return summaries


def historical_fields(arm, seed, step, meshes):
    folder = historical(seed, arm)
    run = read(folder / "run.json")
    assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, 15200)
    path = Path("results/semantic_overlap") / folder.relative_to(ROOT) / f"step-{step}.pth"
    digest = read(folder / "checkpoint-hashes.json")[path.name]
    assert digest == run["checkpoints"][path.name]
    check_file(path, digest)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["iter"] == step
    net = SemanticOverlapNet().eval()
    net.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
    fields = {n: norm(net.feature_extractor(data=s)[0].numpy()) for n, s in meshes.items()}
    return fields, digest


@torch.inference_mode()
def main():
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        meshes, labels, directions, coverage = population()
    OUT.mkdir(exist_ok=True)
    fixed = decisions({n: norm(s["dino"][0].numpy()) for n, s in meshes.items()}, labels, directions)
    rows = [dict(step="", model="DINO", seed="", queries=len(fixed), checkpoint_sha256="", **percentages(fixed))]
    archive = dict(direction_names=np.array([[a,b] for a,b,_,_ in directions]),
                   offsets=np.cumsum([0] + [len(q) for _,_,q,_ in directions]),
                   source_vertex=np.concatenate([q for _,_,q,_ in directions]),
                   target_vertex=np.concatenate([gt for _,_,_,gt in directions]), DINO=fixed)
    for step in STEPS:
        for arm in ("E2", "E5"):
            for seed in SEEDS:
                fields, digest = historical_fields(arm, seed, step, meshes)
                flags = decisions(fields, labels, directions)
                archive[f"{arm}_{seed}_{step}"] = flags
                row = dict(step=step, model=arm, seed=seed, queries=len(flags), checkpoint_sha256=digest)
                rows.append(dict(**row, **percentages(flags)))
                if arm == "E5":
                    joint = 100 * np.mean(flags[:, 0] & fixed[:, 1])
                    rows.append(dict(row, model=HYBRID, **{k: joint if k == "both_correct" else "" for k in METRICS}))
    write_csv(OUT / "coverage.csv", coverage)
    write_csv(OUT / "per-seed.csv", rows)
    write_csv(OUT / "summary.csv", [r for step in STEPS for r in summary_and_figure(rows, step)])
    np.savez_compressed(OUT / "query-outcomes.npz", **archive)


if __name__ == "__main__":
    main()
