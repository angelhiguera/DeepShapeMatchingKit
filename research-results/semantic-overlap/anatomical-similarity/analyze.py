"""Measure cross-identity anatomical retrieval on the two frozen PartialSMAL splits."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset, check_file
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.anatomy import CATEGORIES
from scripts.semantic_overlap.descriptor_eval import e5
from scripts.semantic_overlap.descriptor_eval.progress import STEPS
from scripts.semantic_overlap.descriptor_eval.score import ROOT, norm, sha, write_csv
from utils.collate_utils import custom_collate_fn

OUT = ROOT / "anatomical-similarity"
V1 = ROOT / "anatomical-expansion-v1"
V2 = ROOT / "anatomical-expansion-v2"
# Pin the vertex manifests from the reference commit, including the expanded 94-pair fit.
SPLITS = {
    "validation": (V1 / "vertices/validation.json", "9df7e33ab996a7c2c8128c50511d3188e5d4aed09c3bc9e9fb2291ad31c51d3c"),
    "training": (V2 / "vertices/fitting.json", "b7a4cbda5ee0505382a89dd67299f0fc27315b7ac27c58067a46f46138458854"),
}
DINO = ("DINO", "", "")
SEEDS = (1234, 42, 2027)


def read(path):
    return json.loads(path.read_bytes())


def identity(mesh):
    _, _, species, animal = mesh.split("_")
    return species, animal


def load_models(weights):
    models, hashes = {}, {}
    for family in ("E2", "E5"):
        for seed in SEEDS:
            evidence = e5.evidence(seed, family)
            run = read(evidence / "run.json")
            assert (run["arm"], run["seed"], run["updates"]) == (family, seed, 15200)
            receipts = read(evidence / "checkpoint-hashes.json")
            for step in STEPS:
                path = weights / evidence.relative_to(ROOT) / f"step-{step}.pth"
                digest = receipts[path.name]
                assert digest == run["checkpoints"][path.name]
                check_file(path, digest)
                state = torch.load(path, weights_only=True, map_location="cpu")
                assert state["iter"] == step
                network = SemanticOverlapNet().eval()
                network.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
                key = (family, seed, step)
                models[key], hashes[key] = network.feature_extractor, digest
    return models, hashes


def eligible_directions(pair, labels):
    directions = []
    for direction in pair["directions"]:
        source, target = direction["source"], direction["target"]
        candidates = np.unique(labels[target][labels[target] >= 0])
        present = np.intersect1d(labels[source], candidates)
        if len(candidates) >= 2 and len(present):
            queries = np.flatnonzero(np.isin(labels[source], present))
            directions.append((source, target, candidates, queries))
    return directions


def pair_accuracy(fields, labels, directions):
    accuracies = []
    for source, target, candidates, queries in directions:
        # One dot product with this unnormalized mean equals the mean of the cosines.
        target_means = np.stack([fields[target][labels[target] == k].mean(axis=0) for k in candidates])
        scores = fields[source][queries] @ target_means.T
        truth = labels[source][queries]
        unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
        correct = unique & (candidates[scores.argmax(axis=1)] == truth)
        accuracies.append(np.mean([correct[truth == k].mean() for k in np.unique(truth)]))
    return np.mean(accuracies)


def evaluate(split, train, models, hashes, annotation_records):
    manifest_path, digest = SPLITS[split]
    check_file(manifest_path, digest)
    manifest = read(manifest_path)
    # This loader checks both maps, the OFF and vertex archive hashes, length and ID range.
    dataset = AnatomicalPartialSMALDataset(
        data_root=str(train), subset_manifest=manifest_path, load_anatomy=True,
        return_evecs=True, return_corr=True, return_dino=True, return_faces=True, num_evecs=50,
    )
    labels = {name: tensor.numpy() for name, tensor in dataset.anatomical_ids.items()}
    for name, ids in labels.items():
        record = annotation_records[name]
        check_file(Path(record["annotation"]), manifest["meshes"][name]["annotation_sha256"])
        counts = {CATEGORIES[k]: int((ids == k).sum()) for k in np.unique(ids[ids >= 0])}
        assert counts == record["eligible_categories"], name

    pair_scores = defaultdict(list)
    coverage = dict(manifest_pairs=len(dataset), cross_identity_pairs=0, eligible_pairs=0,
                    eligible_directions=0, eligible_category_directions=0, source_vertex_queries=0)
    by_category = Counter()
    population = hashlib.sha256()
    for i, pair in enumerate(manifest["pairs"]):
        a, b = pair["meshes"]
        if identity(a) == identity(b):
            continue
        coverage["cross_identity_pairs"] += 1
        directions = eligible_directions(pair, labels)
        if not directions:
            continue
        coverage["eligible_pairs"] += 1
        coverage["eligible_directions"] += len(directions)
        for source, target, candidates, queries in directions:
            categories, counts = np.unique(labels[source][queries], return_counts=True)
            coverage["eligible_category_directions"] += len(categories)
            coverage["source_vertex_queries"] += len(queries)
            by_category.update({CATEGORIES[k]: int(n) for k, n in zip(categories, counts)})
            header = [source, target, candidates.tolist(), len(queries)]
            population.update(json.dumps(header).encode() + b"\n")
            population.update(queries.astype("<i8").tobytes())

        shapes = {}
        for shape in custom_collate_fn([dataset[i]]).values():
            name = shape["name"][0]
            assert torch.equal(shape["anatomical_ids"][0], dataset.anatomical_ids[name])
            assert shape["verts"].shape[1] == shape["dino"].shape[1] == len(labels[name])
            shapes[name] = {k: v for k, v in shape.items() if k not in ("corr", "partiality_mask", "anatomical_ids")}
        assert set(shapes) == {a, b}
        for key, extractor in [(DINO, None), *models.items()]:
            fields = {}
            for name, data in shapes.items():
                raw = data["dino"] if extractor is None else extractor(data=data)
                assert raw.ndim == 3 and raw.shape[:2] == (1, len(labels[name]))
                fields[name] = norm(raw[0].numpy())
            pair_scores[key].append(pair_accuracy(fields, labels, directions))
        if coverage["eligible_pairs"] % 10 == 0:
            print(f"{split}: {coverage['eligible_pairs']} pairs scored", flush=True)

    print(split, coverage, flush=True)
    rows = []
    for (family, seed, step), scores in pair_scores.items():
        assert len(scores) == coverage["eligible_pairs"]
        for x in STEPS if family == "DINO" else (step,):
            rows.append(dict(split=split, model=family, seed=seed, updates=x,
                             anatomical_retrieval_accuracy=float(np.mean(scores)), **coverage,
                             vertex_queries_by_category=json.dumps(dict(sorted(by_category.items()))),
                             population_sha256=population.hexdigest(), manifest_sha256=digest,
                             checkpoint_sha256=hashes.get((family, seed, step), "")))
    return rows


def figures(rows):
    for split in SPLITS:
        fig, ax = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
        for family, color, marker in [("DINO", "#545862", None), ("E2", "#0072B2", "o"), ("E5", "#B44913", "s")]:
            means, deviations = [], []
            for step in STEPS:
                values = [float(r["anatomical_retrieval_accuracy"]) for r in rows
                          if r["split"] == split and r["model"] == family and int(r["updates"]) == step]
                assert len(values) == (1 if family == "DINO" else 3)
                means.append(np.mean(values))
                deviations.append(np.std(values, ddof=1) if len(values) > 1 else 0)
            if marker:
                ax.fill_between(STEPS, np.subtract(means, deviations), np.add(means, deviations),
                                color=color, alpha=0.16, linewidth=0)
            ax.plot(STEPS, means, marker=marker, linestyle="-" if marker else "--",
                    color=color, linewidth=2, label=family)
        ax.set(title=f"{split.capitalize()} anatomical retrieval accuracy", xlabel="Optimizer updates",
               ylabel="Anatomical retrieval accuracy", ylim=(0, 1), xticks=STEPS)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="lower center", ncol=3, frameon=False)
        fig.savefig(OUT / f"{split}.png", dpi=180)
        plt.close(fig)


@torch.inference_mode()
def main(args):
    csv_path = OUT / "accuracy.csv"
    if args.plot_only:
        with csv_path.open() as stream:
            figures(list(csv.DictReader(stream)))
        return
    models, hashes = load_models(args.weights)
    records = {**read(V1 / "coverage.json")["meshes"], **read(V2 / "coverage.json")["meshes"]}
    rows = []
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        for split in SPLITS:
            rows.extend(evaluate(split, args.train, models, hashes, records))
    write_csv(csv_path, rows)
    figures(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="PartialSMAL train directory with frozen operator and DINO caches")
    parser.add_argument("--weights", type=Path, default=Path("results/semantic_overlap"))
    parser.add_argument("--plot-only", action="store_true", help="Regenerate the two plots from accuracy.csv")
    args = parser.parse_args()
    if not args.plot_only and not args.train:
        parser.error("--train is required for evaluation")
    main(args)
