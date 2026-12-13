"""Audit the fixed-budget outputs and regenerate the endpoint report and learning curves."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ("E0", "E1", "E2", "E3")
COMPARISONS = (("E1", "E0"), ("E3", "E2"))
BUDGET = 15200
EXPANSION = Path("research-results/semantic-overlap/anatomical-expansion-v1")
METRICS = {
    "iou": "IoU", "bce": "BCE", "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision", "recall": "Recall", "auroc": "AUROC",
    "average_precision": "Average precision", "predicted_positive_fraction": "Predicted positive fraction",
    "anatomical_rnc": "Anatomical RnC", "strict_agreement": "Strict agreement",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *rows])


def check_runs(root, runs, curves):
    manifest = read(EXPANSION / "manifest.json")
    fitting = set(manifest["fitting_identities"])
    reserved = set(manifest["validation_identities"])
    assert fitting.isdisjoint(reserved)
    directions = read(Path(manifest["source"]))["directions"]
    eligible = {tuple(sorted([d["source"], d["target"]])) for d in directions
                if all(d[k].split("_", 2)[2] in fitting for k in ("source", "target"))}
    labeled = {tuple(p["meshes"]) for p in manifest["pairs"]["fitting"]}
    informative = {tuple(p["meshes"]) for p in read(EXPANSION / "pair-supervision.json")["fitting"] if p["informative"]}
    extra = {tuple(p["meshes"]) for p in read(root / "additional.json")["pairs"]}
    assert len(labeled) == 50 and len(informative) == 47 and extra == eligible - labeled and len(eligible) == 94
    expected_steps = [*range(0, BUDGET, 500), BUDGET]
    assert len(set(run["initial_sha256"] for run in runs.values())) == 1
    for a, b in COMPARISONS:
        assert runs[a]["sample_order_sha256"] == runs[b]["sample_order_sha256"]
        assert runs[a]["exposures"] == runs[b]["exposures"]
    for arm, run in runs.items():
        exposures = {tuple(k.split("|")): v for k, v in run["exposures"].items()}
        expected = labeled if arm in ("E0", "E1") else eligible
        assert exposures.keys() == expected and sum(exposures.values()) == run["updates"] == BUDGET
        assert run["seed"] == 1234 and run["pairs"] == len(expected)
        assert max(exposures.values()) - min(exposures.values()) <= 1
        counts = run["counts"]
        assert counts["bce"] == BUDGET and counts["annotated_pair"] == sum(exposures[k] for k in labeled)
        enabled = arm in ("E1", "E3")
        assert counts["aux_enabled"] == (counts["annotated_pair"] if enabled else 0)
        potential = sum(exposures[k] for k in informative)
        assert 0 <= counts.get("nonzero_aux", 0) <= (potential if enabled else 0)
        assert run["additional_sha256"] == sha(root / "additional.json")
        for split in ("fitting", "validation"):
            assert run[split + "_manifest_sha256"] == sha(EXPANSION / "vertices" / (split + ".json"))
        expected_checkpoints = {f"step-{n}.pth" for n in [*range(2500, BUDGET, 2500), BUDGET]}
        assert run["checkpoints"].keys() == expected_checkpoints
        assert run["checkpoints"] == read(root / arm / "checkpoint-hashes.json")
        for split in ("annotated_fitting", "validation"):
            rows = [r for r in curves[arm] if r["split"] == split]
            assert [r["step"] for r in rows] == expected_steps
            assert len({r["strict_comparisons"] for r in rows}) == 1
            masks = read(root / arm / f"{split}-{BUDGET}.json")
            split_key = "fitting" if split == "annotated_fitting" else split
            keys = {tuple(p["meshes"]) for p in manifest["pairs"][split_key]}
            assert Counter((r["pair"], r["source"]) for r in masks) == Counter(
                ("|".join(pair), source) for pair in keys for source in pair)
            for metric in METRICS:
                score = (sum(r["strict_correct"] for r in masks) / sum(r["strict_comparisons"] for r in masks)
                         if metric == "strict_agreement" else mean(r[metric] for r in masks))
                assert abs(score - rows[-1][metric]) < 1e-8


def pair_results(root, arm):
    rows = read(root / arm / f"validation-{BUDGET}.json")
    paired = {}
    for pair in sorted({r["pair"] for r in rows}):
        masks = [r for r in rows if r["pair"] == pair]
        metrics = {k: mean(r[k] for r in masks) for k in METRICS if k != "strict_agreement"}
        metrics["strict_agreement"] = sum(r["strict_correct"] for r in masks) / sum(r["strict_comparisons"] for r in masks)
        paired[pair] = metrics
    return paired


def plot(root, curves):
    panels = [
        ("validation", "iou", "Validation IoU"), ("validation", "bce", "Validation BCE"),
        ("validation", "auroc", "Validation AUROC"), ("validation", "anatomical_rnc", "Validation anatomical RnC"),
        ("annotated_fitting", "strict_agreement", "Fitting strict agreement"),
        ("validation", "strict_agreement", "Validation strict agreement"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    colors = ("#235580", "#235580", "#af4c14", "#af4c14")
    for ax, (split, metric, title) in zip(axes.flat, panels):
        for i, arm in enumerate(ARMS):
            rows = [r for r in curves[arm] if r["split"] == split]
            ax.plot([r["step"] / 1000 for r in rows], [r[metric] for r in rows], color=colors[i],
                    linestyle="--" if arm in ("E0", "E2") else "-", lw=1.5, label=arm)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([0, 5, 10, 15])
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer updates (thousands)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(root / "learning-curves.png", dpi=160)
    plt.close(fig)


def report(root, checkpoints=None):
    runs = {a: read(root / a / "run.json") for a in ARMS}
    curves = {a: read(root / a / "curve.json") for a in ARMS}
    check_runs(root, runs, curves)
    if checkpoints is not None:
        for arm, run in runs.items():
            for name, digest in run["checkpoints"].items():
                assert sha(checkpoints / arm / name) == digest, (arm, name)
    end = {a: {r["split"]: r for r in curves[a] if r["step"] == BUDGET} for a in ARMS}
    val = {a: end[a]["validation"] for a in ARMS}
    pairs = {a: pair_results(root, a) for a in ARMS}
    deltas = []
    for a, b in COMPARISONS:
        for key in pairs[a]:
            deltas.append(dict(comparison=f"{a} minus {b}", pair=key,
                               **{k: pairs[a][key][k] - pairs[b][key][k] for k in METRICS}))
    write_csv(root / "paired-validation.csv", deltas)
    plot(root, curves)
    sections = ["# Expanded Anatomical RnC at 15,200 optimizer updates",
                "E0 and E1 train on the same 50 annotated pairs. E2 and E3 train on all 94 pairs restricted to "
                "fitting identities. E0 and E2 use BCE alone. E1 and E3 add anatomical RnC on eligible "
                "vertices of the annotated pairs. All four runs used seed 1234.",
                "## Fixed-budget validation", table(["Metric", *ARMS, "E1 − E0", "E3 − E2"], [
                    [label, *(f"{val[a][metric]:.4f}" for a in ARMS),
                     *(f"{val[a][metric] - val[b][metric]:+.4f}" for a, b in COMPARISONS)]
                    for metric, label in METRICS.items()])]
    for a, b in COMPARISONS:
        diffs = [r["iou"] for r in deltas if r["comparison"] == f"{a} minus {b}"]
        sections.append(f"With {runs[a]['pairs']} fitting pairs, adding the auxiliary changed validation IoU by "
                        f"{mean(diffs) * 100:+.2f} percentage points. IoU increased on {sum(x > 0 for x in diffs)} "
                        f"of nine pairs, decreased on {sum(x < 0 for x in diffs)} and tied on {diffs.count(0)}.")
    sections += ["[Per-pair endpoint differences](paired-validation.csv) average the two directional masks within "
                 "each held-out pair. Strict agreement pools the applicable strict comparisons.",
                 "![Learning curves for all four arms](learning-curves.png)", "## Optimization exposures"]
    rows = []
    for a in ARMS:
        run = runs[a]
        freq = run["counts"]
        nz = freq.get("nonzero_aux", 0)
        dist = Counter(run["exposures"].values())
        rows.append([a, run["pairs"], freq["bce"], ", ".join(f"{n} × {v}" for v, n in sorted(dist.items())),
                     freq["annotated_pair"], freq["aux_enabled"], f"{nz} ({100 * nz / BUDGET:.2f}%)"])
    sections.append(table(["Arm", "Pairs", "BCE updates", "Pairs × exposures each", "Annotated exposures",
                           "Auxiliary enabled", "Positive auxiliary loss"], rows))
    sections += ["## Anatomical diagnostics", table(["Arm", "Fitting RnC", "Validation RnC",
                 "Fitting strict correct / total", "Validation strict correct / total"], [
                     [a, *(f"{end[a][s]['anatomical_rnc']:.4f}" for s in ("annotated_fitting", "validation")),
                      *(f"{end[a][s]['strict_correct']:,} / {end[a][s]['strict_comparisons']:,} "
                        f"({end[a][s]['strict_agreement']:.2%})" for s in ("annotated_fitting", "validation"))]
                     for a in ARMS]), "## Feature-extractor gradient diagnostics",
                 "Gradients are from the mean BCE and the mean 0.1-weighted anatomical loss over the indicated "
                 "annotated split in evaluation mode. BCE-only arms receive the same diagnostic.",
                 table(["Arm", "Update", "Split", "BCE norm", "Weighted RnC norm", "Cosine"], [
                     [a, r["step"], r["split"], f"{r['bce_grad_norm']:.5g}", f"{r['weighted_rnc_grad_norm']:.5g}",
                      f"{r['grad_cosine']:+.4f}"] for a in ARMS for r in curves[a] if "grad_cosine" in r]),
                 "## Fixed-budget checkpoints",
                 table(["Arm and periodic hashes", "SLURM job", "Endpoint SHA-256"], [
                     [f"[{a}]({a}/checkpoint-hashes.json)", runs[a]["job"],
                      f"`{runs[a]['checkpoints']['step-15200.pth']}`"] for a in ARMS]),
                 "## Interpretation limits",
                 "The fixed validation set covers nine pairs from five held-out identities. Pair outcomes can share "
                 "animal identities. There is one matched seed. The expansion annotations have structural and "
                 "visibility checks, but no independent anatomical accuracy verification. Ranking agreement measures "
                 "consistency with these annotations. Generalization here is measured on the reserved validation identities.",
                 "The [protocol and reproduction commands](protocol.md) document how to obtain each run. Each arm "
                 "directory contains its curve, endpoint mask metrics, effective configuration, per-pair exposure "
                 "counts, initialization and sample-order digests, and checkpoint hashes."]
    (root / "README.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--checkpoints", type=Path, help="Also verify every checkpoint binary in this local directory.")
    args = parser.parse_args()
    report(args.evidence, args.checkpoints)
