"""Fixed-budget DINO candidate retrieval on the frozen within-region validation cohort."""
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
import torch

from datasets.anatomical_partialsmal_dataset import check_file
from scripts.semantic_overlap.anatomy import DISTANCES
from scripts.semantic_overlap.descriptor_eval import within_region as wr
from scripts.semantic_overlap.descriptor_eval.region_error_severity import ARCHIVE_SHA
from scripts.semantic_overlap.descriptor_eval.score import ROOT, norm, write_csv

OUT = ROOT / "fixed-budget-retrieval"
STEP = 15200


def predict_categories(fields, src, tgt, queries, ids):
    categories = np.unique(ids[ids >= 0])  # ascending fixed graph category ID
    centers = np.stack([fields[tgt][ids == c].mean(axis=0) for c in categories])
    scores = fields[src][queries] @ centers.T
    tied = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return categories[scores.argmax(axis=1)], tied


def candidates(order, tiers, k):
    # Stable sorting partitions the DINO order, preserving it within each tier.
    ranking = order if tiers is None else order[np.argsort(tiers[order], kind="stable")]
    selected = ranking[:k]
    assert len(selected) == k and len(np.unique(selected)) == k
    return selected


def tier_orders(ids):
    annotated = ids >= 0
    base = np.where(annotated, 0, 1)
    guided = {}
    for c in np.unique(ids[annotated]):
        neighborhood = np.flatnonzero(np.asarray(DISTANCES[c]) <= 1)
        for method, preferred in (("C", ids == c), ("D", np.isin(ids, neighborhood))):
            guided[method, c] = np.where(preferred, 0, np.where(annotated, 1, 2))
    return base, guided


def summarize(archive):
    rows, summary = [], []
    for method in "ABCD":
        seeds = wr.SEEDS if method in "CD" else ("",)
        group = []
        for seed in seeds:
            hits = archive[f"{method}_{seed}" if seed != "" else method].astype(int)
            row = dict(method=method, seed=seed, queries=len(hits), hits=int(hits.sum()),
                       recall_pct=100 * hits.mean())
            for baseline in "AB":
                row[f"vs_{baseline}_pp"] = 100 * (hits - archive[baseline]).mean()
            group.append(row)
        rows.extend(group)
        result = dict(method=method, runs=len(group))
        for key in ("recall_pct", "vs_A_pp", "vs_B_pp"):
            values = [r[key] for r in group]
            result[key + "_mean"] = mean(values)
            result[key + "_sd"] = stdev(values) if len(values) > 1 else ""
        summary.append(result)
    return rows, summary


@torch.inference_mode()
def main():
    frozen_path = wr.OUT / "query-outcomes.npz"
    check_file(frozen_path, ARCHIVE_SHA)
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        meshes, labels, directions, coverage = wr.population()
    dino = {name: norm(shape["dino"][0].numpy()) for name, shape in meshes.items()}
    offsets = np.cumsum([0] + [len(q) for _, _, q, _ in directions])
    archive = dict(direction_names=np.array([[a, b] for a, b, _, _ in directions]), offsets=offsets,
                   source_vertex=np.concatenate([q for _, _, q, _ in directions]),
                   target_vertex=np.concatenate([gt for _, _, _, gt in directions]))
    assert offsets[-1] == 8480 and len(directions) == 15
    with np.load(frozen_path, allow_pickle=False) as frozen:
        for key, data in archive.items():
            np.testing.assert_array_equal(data, frozen[key])
        checkpoint_rows = []
        truth = np.concatenate([labels[tgt][gt] for _, tgt, _, gt in directions])
        assert (truth >= 0).all()
        for seed in wr.SEEDS:
            fields, digest = wr.historical_fields("E5", seed, STEP, meshes)
            parts = [predict_categories(fields, src, tgt, queries, labels[tgt])
                     for src, tgt, queries, _ in directions]
            preds, ties = (np.concatenate(column) for column in zip(*parts))
            np.testing.assert_array_equal((preds == truth) & ~ties, frozen[f"E5_{seed}_{STEP}"][:, 0])
            archive[f"category_{seed}"], archive[f"tie_{seed}"] = preds, ties
            checkpoint_rows.append(dict(seed=seed, step=STEP, checkpoint_sha256=digest, category_ties=int(ties.sum())))
    for key in ["A", "B"] + [f"{m}_{s}" for m in "CD" for s in wr.SEEDS]:
        archive[key] = np.zeros(len(truth), dtype=bool)

    by_direction = {(r["source"], r["target"]): r for r in coverage}
    for r in coverage:
        ids = labels[r["target"]]
        k = (len(ids) + 9) // 10
        labeled = int((ids >= 0).sum())
        r.update(target_vertices=len(ids), labeled=labeled, unlabeled=len(ids) - labeled, k=k,
                 guaranteed_queries=r["eligible"] if labeled <= k else 0)

    for direction, (src, tgt, queries, gt) in enumerate(directions):
        row = by_direction[src, tgt]
        base, guided = tier_orders(labels[tgt])
        scores = dino[src][queries] @ dino[tgt].T
        orders = np.argsort(-scores, axis=1, kind="stable")
        for idx, order, target in zip(range(offsets[direction], offsets[direction + 1]), orders, gt):
            tiers = {"A": None, "B": base}
            for seed in wr.SEEDS:
                predicted = archive[f"category_{seed}"][idx]
                for method in "CD":
                    tiers[f"{method}_{seed}"] = guided[method, predicted]
            for key, tier in tiers.items():
                selected = candidates(order, tier, row["k"])
                archive[key][idx] = target in selected
                if row["guaranteed_queries"] and key != "A":
                    assert archive[key][idx]

    rows, summary = summarize(archive)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "per-seed.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "coverage.csv", coverage)
    write_csv(OUT / "checkpoints.csv", checkpoint_rows)
    np.savez_compressed(OUT / "query-outcomes.npz", **archive)


if __name__ == "__main__":
    main()
