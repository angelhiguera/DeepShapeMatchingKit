"""Reconstruct the validation-only selection and its checkpoint verification list."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("research-results/semantic-overlap")
OUT = ROOT / "official-test"
STEPS = (2500, 5000, 7500, 10000, 12500, 15200)
SEEDS = (1234, 42, 2027)
ARMS = ("E2", "E3", "E4", "E5", "E6")
METRICS = ("iou", "bce", "balanced_accuracy", "precision", "recall", "auroc",
           "average_precision", "predicted_positive_fraction")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def folder(arm, seed):
    if arm in ("E2", "E3"):
        if seed == 1234:
            return ROOT / "anatomical-expanded-15200" / arm
        return ROOT / "anatomical-repeats" / str(seed) / arm
    experiment = {"E4": "e4-fine-semantic", "E5": "e5-full-anatomical", "E6": "e6-lambda005"}
    return ROOT / experiment[arm] / str(seed)


def selection():
    reference = Path("checkpoints/echo_match/echo_match_psmal_dino.pth")
    assert sha(reference) == "acbe75fd2091980fb9628f4458b118287af5639e11f05023c1af42a69849fe59"
    manifest = dict(rule="Highest recorded validation IoU on the common grid, earliest update on ties.",
                    steps=STEPS, runs=[], reference=dict(path=str(reference), sha256=sha(reference),
                    upstream_commit="ecad048af3c6d76201d81e8c998aa621e6a11422", update=48000, epoch=158))
    checks = []
    for arm in ARMS:
        for seed in SEEDS:
            base = folder(arm, seed)
            run, config, hashes, curve = (json.loads((base / name).read_bytes()) for name in
                                          ("run.json", "config.json", "checkpoint-hashes.json", "curve.json"))
            assert (run["arm"], run["seed"], run["updates"], run["pairs"]) == (arm, seed, 15200, 94)
            assert config["manual_seed"] == seed and config["path"]["models"] == run["output"]
            for split in ("fitting", "validation"):
                assert sha(ROOT / "anatomical-expansion-v1/vertices" / f"{split}.json") == run[f"{split}_manifest_sha256"]
            candidates = []
            for step in STEPS:
                row, = [r for r in curve if r["step"] == step and r["split"] == "validation"]
                name = f"step-{step}.pth"
                assert hashes[name] == run["checkpoints"][name]
                checks.append(f"{hashes[name]}  {run['output']}/{name}")
                candidates.append(dict(update=step, sha256=hashes[name], validation_iou=row["iou"]))
            best = min(candidates, key=lambda c: (-c["validation_iou"], c["update"]))
            row, = [r for r in curve if r["step"] == best["update"] and r["split"] == "validation"]
            manifest["runs"].append(dict(arm=arm, seed=seed, training_job=run["job"],
                selected_update=best["update"], sha256=best["sha256"],
                checkpoint=f"{run['output']}/step-{best['update']}.pth", validation={k:row[k] for k in METRICS},
                source=str(base), source_sha256={f:sha(base/f) for f in
                    ("curve.json", "run.json", "config.json", "checkpoint-hashes.json")},
                validation_manifest_sha256=run["validation_manifest_sha256"], candidates=candidates))
    return manifest, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checksums", action="store_true")
    args = parser.parse_args()
    manifest, checks = selection()
    print("\n".join(checks) if args.checksums else json.dumps(manifest, indent=2, allow_nan=False))
