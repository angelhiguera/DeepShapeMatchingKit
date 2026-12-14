"""Score archived E2–E5 checkpoints and join the frozen validation logs."""
import csv
import json
from pathlib import Path

import numpy as np

from scripts.semantic_overlap.descriptor_eval import e4, e5
from scripts.semantic_overlap.descriptor_eval.score import FRACTIONS, MANIFEST, ROOT, TRAIN, WORK, sha, write_csv

OUT = ROOT / "descriptor-training-progress"
STEPS = (2500, 5000, 7500, 10000, 12500, 15200)
DESCRIPTORS = ("geodesic", "exact", *(f"recall_{p}" for p in FRACTIONS))
OVERLAP = ("iou", "bce", "strict_agreement")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def query_counts():
    manifest = read_json(MANIFEST)
    counts = {}
    for name, info in manifest["meshes"].items():
        assert sha(TRAIN / "shapes" / (name + ".off")) == info["off_sha256"]
    for pair in manifest["pairs"]:
        for d in pair["directions"]:
            path = TRAIN / "maps" / d["map"]
            assert sha(path) == d["sha256"]
            raw = np.loadtxt(path, dtype=int)
            counts[d["source"], d["target"]] = int((raw >= 0).sum())
    assert len(counts) == 18 and sum(counts.values()) == 13594
    return counts


def main():
    OUT.mkdir(exist_ok=True)
    counts = query_counts()
    cache_receipt = ROOT / "e6-lambda005/validation-cache.sha256"
    for line in cache_receipt.read_text().splitlines():
        digest, name = line.split()
        assert sha(WORK / name) == digest
    directions, summaries, receipts = [], [], []
    for arm in e5.ARMS:
        for seed in e4.SEEDS:
            folder = e5.evidence(seed, arm)
            run = read_json(folder / "run.json")
            assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, 15200)
            assert run["validation_manifest_sha256"] == sha(MANIFEST)
            curve = {(r["step"], r["split"]): r for r in read_json(folder / "curve.json")}
            for step in STEPS:
                name = f"step-{step}.pth"
                checkpoint = Path("results/semantic_overlap") / folder.relative_to(ROOT) / name
                digest = run["checkpoints"][name]
                assert digest == read_json(folder / "checkpoint-hashes.json")[name]
                evidence = ""
                if step == 15200:
                    assert sha(checkpoint) == digest
                    archive = (e5.OUT if arm == "E5" else e4.OUT) / f"descriptor-{seed}-{arm}.csv"
                    rows = read_csv(archive)
                    evidence = str(archive)
                else:
                    rows = e4.checkpoint_scores(seed, arm, step, folder)
                assert len(rows) == len(counts)
                assert {(r["source"],r["target"]): int(r["queries"]) for r in rows} == counts
                for r in rows:
                    assert r["arm"] == arm and int(r["seed"]) == seed
                    recall = [float(r[f"recall_{p}"]) for p in FRACTIONS]
                    assert sorted(recall) == recall and recall[-1] == 1
                    directions.append(dict(step=step, **r))
                metrics = {k: sum(float(r[k])*int(r["queries"]) for r in rows)/13594 for k in DESCRIPTORS}
                validation, fitting = (curve[step, split] for split in ("validation","annotated_fitting"))
                summaries.append(dict(arm=arm, seed=seed, step=step, **metrics,
                                      **{k:validation[k] for k in OVERLAP}, fitting_bce=fitting["bce"]))
                receipts.append(dict(arm=arm, seed=seed, step=step, checkpoint=str(checkpoint),
                                     checkpoint_sha256=digest, curve_sha256=sha(folder/"curve.json"),
                                     archived_descriptor_csv=evidence,
                                     archived_descriptor_sha256=sha(archive) if evidence else ""))
            print(f"{arm} seed {seed} complete", flush=True)
    write_csv(OUT / "directions.csv", directions)
    write_csv(OUT / "per-seed.csv", summaries)
    write_csv(OUT / "provenance.csv", receipts)


if __name__ == "__main__":
    main()
