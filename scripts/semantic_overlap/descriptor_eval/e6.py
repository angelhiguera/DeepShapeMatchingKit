"""Compare the two anatomical weights on matched E5 and E6 checkpoints."""
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.semantic_overlap.descriptor_eval import e4, e5, report_e5 as report
from scripts.semantic_overlap.descriptor_eval.score import sha, write_csv
from scripts.semantic_overlap.report_expanded_rnc import METRICS, table

OUT = e4.ROOT / "e6-lambda005"
CACHE = Path("results/semantic_overlap/e6-descriptors")
ARMS = ("E5", "E6")


def training_config(folder, weight):
    config = report.read(folder / "config.json")
    assert config["train"].pop("rnc_weight") == weight
    assert config["path"]["resume"] is False
    config["path"].pop("models")
    config["datasets"]["common"].pop("data_root")
    return config


def audit(seed, old, new):
    assert training_config(old, 0.1) == training_config(new, 0.05)
    baseline = report.read(old / "run.json")
    run = report.read(new / "run.json")
    assert run["arm"] == "E6" and run["updates"] == 15200 and run["seed"] == seed
    for key in ("seed", "pairs", "updates", "initial_sha256", "sample_order_sha256", "exposures",
                "fitting_manifest_sha256", "validation_manifest_sha256", "additional_sha256"):
        assert baseline[key] == run[key], (seed, key)
    hashes = report.read(new / "supervision-hashes.json")
    assert hashes == report.read(old / "supervision-hashes.json")
    for name, digest in hashes.items():
        assert sha(e4.ROOT / "anatomical-expansion-v2/vertices" / name) == digest
    checkpoints = report.verify_checkpoints(new, seed, run, report.read(new / "selected.json"))
    exposures = report.verify_exposures(new, seed, run)
    return checkpoints, exposures


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    paired, checkpoints, exposures = [], [], []
    for seed in e4.SEEDS:
        folders = {"E5": e5.OUT / str(seed), "E6": OUT / str(seed)}
        verified, counts = audit(seed, folders["E5"], folders["E6"])
        checkpoints.extend(verified)
        exposures.append(counts)
        curves = {arm: report.read(folder / "curve.json") for arm, folder in folders.items()}
        for arm, folder in folders.items():
            e4.measure(seed, arm, folder=folder, out=OUT, cache=CACHE)
        e4.heatmap(seed, ARMS, OUT, dict.fromkeys(ARMS, CACHE))
        for split in report.SPLITS:
            endpoint = {}
            for arm in ARMS:
                rows = [r for r in curves[arm] if r["split"] == split]
                expected = [15200] if split == "full_fitting" else report.STEPS
                assert [r["step"] for r in rows] == expected
                endpoint[arm] = rows[-1].copy()
            labels = dict(METRICS)
            if split == "validation":
                labels.update(report.DESC)
                for arm in ARMS:
                    endpoint[arm].update(report.descriptor(seed, arm, OUT))
                initial = [next(r for r in curves[a] if r["split"] == split and r["step"] == 0) for a in ARMS]
                for metric in ("iou", "bce", "anatomical_rnc", "bce_grad_norm", "strict_agreement"):
                    np.testing.assert_allclose(initial[0][metric], initial[1][metric], rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(initial[0]["weighted_rnc_grad_norm"] / 2,
                                           initial[1]["weighted_rnc_grad_norm"], rtol=1e-5)
            for key, label in labels.items():
                a, b = [endpoint[arm][key] for arm in ARMS]
                paired.append(dict(seed=seed, split=split, metric=key, label=label, E5=a, E6=b, delta=b-a))
    write_csv(OUT / "paired-endpoints.csv", paired)
    write_csv(OUT / "checkpoint-verification.csv", checkpoints)
    write_csv(OUT / "exposures.csv", exposures)
    sections = ["# Lower anatomical loss weight",
                "E5 used λ = 0.1 and E6 used λ = 0.05. Values are means and sample standard deviations across "
                "three matched seeds at 15,200 updates. Each difference is E6 minus E5. Lower geodesic error, "
                "BCE and anatomical loss indicate improvement. Both sets of descriptors were rescored together "
                "on 13,594 mapped validation queries. The nine validation pairs cover five identities."]
    for split, heading in zip(report.SPLITS, ("Validation", "Common 50 fitting pairs", "All 94 fitting pairs")):
        subset = [r for r in paired if r["split"] == split]
        rows = []
        for label in dict.fromkeys(r["label"] for r in subset):
            group = [r for r in subset if r["label"] == label]
            row = [label]
            for column in ("E5", "E6", "delta"):
                values = [r[column] for r in group]
                row.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
            rows.append(row)
        sections.extend([f"## {heading}", table(["Metric", *ARMS, "Paired difference"], rows)])
    sections.extend(["[Per-seed endpoints](paired-endpoints.csv) · [Measured exposures](exposures.csv) · "
                     "[Checkpoint verification](checkpoint-verification.csv) · [Protocol](protocol.md)",
                     "Frozen-anchor similarity maps by seed. " + " · ".join(
                         f"[{s}](heatmaps-{s}.png)" for s in e4.SEEDS)])
    (OUT / "README.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
