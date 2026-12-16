"""Measure discrimination of overlap within shared, reliably annotated categories."""
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import roc_auc_score

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset, check_file
from scripts.semantic_overlap.anatomy import CATEGORIES
from scripts.semantic_overlap.descriptor_eval.score import MANIFEST, WORK, write_csv
from scripts.semantic_overlap.descriptor_eval.within_region import SEEDS, read
from scripts.semantic_overlap.export_overlap_viewer import STEP, validation_pairs, verified_predictions

OUT = Path(__file__).resolve().parent


def eligible_groups(pairs):
    manifest = read(MANIFEST)
    annotation_paths = read(MANIFEST.parents[1] / "coverage.json")["meshes"]
    # Read the aligned annotation archives separately from the inference batches.
    dataset = AnatomicalPartialSMALDataset(data_root=str(WORK / "train"), subset_manifest=MANIFEST,
                                          return_corr=True, load_anatomy=True)
    labels = {n: ids.numpy() for n, ids in dataset.anatomical_ids.items()}
    for n in labels:
        check_file(Path(annotation_paths[n]["annotation"]), manifest["meshes"][n]["annotation_sha256"])

    coverage, groups = [], {}
    for pair, batch in pairs.items():
        for shape in batch.values():
            assert "anatomical_ids" not in shape
            src = shape["name"][0]
            target = next(n for n in pair if n != src)
            gt = shape["partiality_mask"].flatten().numpy().astype(bool)
            assert gt.shape == labels[src].shape
            for index, category in enumerate(CATEGORIES):
                vertices = np.flatnonzero(labels[src] == index)
                positive = int(gt[vertices].sum())
                negative = len(vertices) - positive
                target_count = int((labels[target] == index).sum())
                eligible = min(target_count, positive, negative) > 0
                coverage.append(dict(source=src, target=target, category=category, source_positive=positive,
                                     source_negative=negative, target_annotated=target_count, eligible=eligible))
                if eligible:
                    groups[pair, src, category] = (vertices, gt[vertices])
    return groups, coverage


def main():
    pairs = validation_pairs()
    groups, coverage = eligible_groups(pairs)
    group_rows, seed_rows, checkpoints = [], [], []
    for seed in SEEDS:
        scores = {}
        for model in ("E2", "E5"):
            preds, digest = verified_predictions(pairs, model, seed, return_logits=True)
            checkpoints.append(dict(model=model, seed=seed, step=STEP, sha256=digest))
            for key, (vertices, gt) in groups.items():
                logits = preds[key[:2]][0][vertices]
                assert np.isfinite(logits).all()
                scores[key, model] = roc_auc_score(gt, logits)
        current = []
        for (pair, src, category), (_, gt) in groups.items():
            key = pair, src, category
            e2, e5 = scores[key, "E2"], scores[key, "E5"]
            current.append(dict(seed=seed, source=src, target=next(n for n in pair if n != src), category=category,
                                positive=int(gt.sum()), negative=int((~gt).sum()), E2=e2, E5=e5, E5_minus_E2=e5-e2))
        group_rows.extend(current)
        for category in ("all", *CATEGORIES):
            rows = [r for r in current if category == "all" or r["category"] == category]
            seed_rows.append(dict(seed=seed, category=category, groups=len(rows),
                                  positive=sum(r["positive"] for r in rows), negative=sum(r["negative"] for r in rows),
                                  **{k: mean(r[k] for r in rows) if rows else "" for k in ("E2", "E5", "E5_minus_E2")}))

    summary = []
    for category in ("all", *CATEGORIES):
        rows = [r for r in seed_rows if r["category"] == category]
        item = {k: rows[0][k] for k in ("category", "groups", "positive", "negative")}
        for k in ("E2", "E5", "E5_minus_E2"):
            values = [r[k] for r in rows]
            item[k + "_mean"] = mean(values) if item["groups"] else ""
            item[k + "_sd"] = stdev(values) if item["groups"] else ""
        summary.append(item)
    write_csv(OUT / "coverage.csv", coverage)
    write_csv(OUT / "group-auroc.csv", group_rows)
    write_csv(OUT / "per-seed.csv", seed_rows)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "checkpoints.csv", checkpoints)


if __name__ == "__main__":
    main()
