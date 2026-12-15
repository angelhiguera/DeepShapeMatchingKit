"""Measure distances of historical endpoint region predictions on frozen validation queries."""
from statistics import mean, stdev
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter

from datasets.anatomical_partialsmal_dataset import check_file
from scripts.semantic_overlap.anatomy import CATEGORIES, DISTANCES
from scripts.semantic_overlap.descriptor_eval import within_region as wr
from scripts.semantic_overlap.descriptor_eval.score import ROOT, norm, write_csv

OUT = ROOT / "region-error-severity"
STEP = 15200
MODELS = ("DINO", "E2", "E5")
ARCHIVE_SHA = "4ead84f7dbe84e3140a024dabe8d7ac50145600bccc24e45b74e9ba3037e6a0f"


def predictions(fields, labels, directions):
    parts = []
    for src, tgt, queries, _ in directions:
        ids = labels[tgt]
        categories = np.unique(ids[ids >= 0])
        pools = [np.flatnonzero(ids == k) for k in categories]
        parts.append(wr.predict_regions(fields[src][queries], fields[tgt], categories, pools))
    return np.concatenate(parts)


def tabulate(truth, pred, metadata):
    valid = pred >= 0
    wrong = valid & (pred != truth)
    graph = np.asarray(DISTANCES)
    distances = graph[truth[valid], pred[valid]]
    counts = np.bincount(distances, minlength=5)
    errors = int(wrong.sum())
    assert len(counts) == 5 and counts[1:].sum() == errors
    rows = []
    for population, histogram, total in (
        ("all", list(enumerate(counts)) + [("tie", (~valid).sum())], len(truth)),
        ("unique_errors", list(enumerate(counts[1:], start=1)), errors),
    ):
        assert sum(count for _, count in histogram) == total
        for distance, count in histogram:
            rows.append(dict(metadata, population=population, distance=distance, count=int(count),
                             denominator=total, percent=100 * int(count) / total))
    confusions = []
    for i, source_name in enumerate(CATEGORIES):
        for j, predicted_name in enumerate(CATEGORIES):
            if i != j:
                count = int(((truth == i) & (pred == j)).sum())
                confusions.append(dict(metadata, true_category=source_name, predicted_category=predicted_name,
                                       count=count, unique_errors=errors, percent=100 * count / errors))
    assert sum(r["count"] for r in confusions) == errors
    return rows, confusions


def summarize(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row["percent"])
    return [dict(zip(keys, key), mean_percent=mean(values),
                 sd_percent=stdev(values) if len(values) > 1 else "") for key, values in groups.items()]


def figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, pop, title in zip(axes, ("all", "unique_errors"), ("All eligible queries", "Incorrect region predictions")):
        for index, (model, color) in enumerate(zip(MODELS, ("#596776", "#2775AD", "#BE561D"))):
            rows = [r for r in summary if r["population"] == pop and r["model"] == model and r["distance"] != "tie"]
            x = np.array([r["distance"] for r in rows])
            ax.bar(x + (index - 1) * .25, [r["mean_percent"] for r in rows], width=.24, label=model,
                   yerr=[r["sd_percent"] for r in rows] if model != "DINO" else None,
                   capsize=2, error_kw={"elinewidth": 1}, color=color, zorder=2)
        ax.set(title=title, xlabel="Anatomical graph distance", xticks=x, ylim=(0, 100))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of queries in panel")
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "region-error-distances.png", dpi=180)
    plt.close(fig)


@torch.inference_mode()
def main():
    archive = wr.OUT / "query-outcomes.npz"
    check_file(archive, ARCHIVE_SHA)
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        meshes, labels, directions, _ = wr.population()
    truth = np.concatenate([labels[tgt][gt] for _, tgt, _, gt in directions])
    assert len(truth) == 8480 and np.all((truth >= 0) & (truth < len(CATEGORIES)))
    rows, confusions = [], []
    with np.load(archive, allow_pickle=False) as frozen:
        for name, observed in (
            ("direction_names", [[a, b] for a, b, _, _ in directions]),
            ("offsets", np.cumsum([0] + [len(q) for _, _, q, _ in directions])),
            ("source_vertex", np.concatenate([q for _, _, q, _ in directions])),
            ("target_vertex", np.concatenate([gt for _, _, _, gt in directions])),
        ):
            np.testing.assert_array_equal(observed, frozen[name])
        for model in MODELS:
            for seed in (("",) if model == "DINO" else wr.SEEDS):
                if model == "DINO":
                    fields = {n: norm(s["dino"][0].numpy()) for n, s in meshes.items()}
                    key, digest = model, ""
                else:
                    fields, digest = wr.historical_fields(model, seed, STEP, meshes)
                    key = f"{model}_{seed}_{STEP}"
                pred = predictions(fields, labels, directions)
                np.testing.assert_array_equal(pred == truth, frozen[key][:, 0])
                metadata = dict(model=model, seed=seed, step=STEP if seed != "" else "", checkpoint_sha256=digest)
                distribution, pairs = tabulate(truth, pred, metadata)
                rows.extend(distribution)
                confusions.extend(pairs)
    OUT.mkdir(exist_ok=True)
    summary = summarize(rows, ("model", "population", "distance"))
    write_csv(OUT / "distances-per-seed.csv", rows)
    write_csv(OUT / "distances-summary.csv", summary)
    write_csv(OUT / "confusions-per-seed.csv", confusions)
    # Select frequent directed confusions by count across runs of each model.
    totals = {}
    for r in confusions:
        key = (r["model"], r["true_category"], r["predicted_category"])
        totals[key] = totals.get(key, 0) + r["count"]
    top = []
    for model in MODELS:
        ranked = sorted((k for k in totals if k[0] == model), key=lambda k: (-totals[k], k))
        for _, true, predicted in ranked[:3]:
            selected = [r for r in confusions if (r["model"], r["true_category"], r["predicted_category"])
                        == (model, true, predicted)]
            top.extend(summarize(selected, ("model", "true_category", "predicted_category")))
    write_csv(OUT / "top-confusions.csv", top)
    figure(summary)


if __name__ == "__main__":
    main()
