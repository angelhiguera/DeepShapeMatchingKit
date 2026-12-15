"""Score the fixed E7/E8 checkpoints and compare matched seeds on reserved validation."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from scripts.semantic_overlap.dino_controls import OUT, ROOT, historical, verify_run
from scripts.semantic_overlap.descriptor_eval import e4, progress
from scripts.semantic_overlap.descriptor_eval.progress import (
    DESCRIPTORS, STEPS, read_csv, read_json, write_csv,
)
from scripts.semantic_overlap.descriptor_eval.score import MANIFEST, WORK, sha

ARMS = ("E2", "E5", "E7", "E8")
OVERLAP = ("iou", "bce", "precision", "recall", "auroc", "average_precision", "strict_agreement")
GRADS = ("bce_grad_norm", "weighted_rnc_grad_norm", "grad_cosine")
METRICS = (*OVERLAP, *DESCRIPTORS)
END = STEPS[-1]


def verify_losses(folder, run):
    counts, digest = Counter(), hashlib.sha256()
    windows, sums = [], Counter()
    with gzip.open(folder / "training-loss.csv.gz", "rt") as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            assert int(row["step"]) == i and int(row["epoch"]) == (i - 1) // 94 + 1
            assert float(row["lr"]) == (.001 if i <= 7600 else .0005)
            bce, aux, weight, total = (float(row[k]) for k in ("bce", "weighted_rnc", "weight", "total"))
            assert np.isfinite([bce, aux, total]).all()
            assert np.isclose(total, bce + aux, rtol=2e-7, atol=1e-10)
            if run["arm"] == "E8":
                assert weight == .1 and np.isclose(aux, weight * float(row["anatomical_rnc"]), rtol=1e-7)
            else:
                assert weight == aux == 0 and not row["anatomical_rnc"]
            sums.update(bce=bce, weighted_rnc=aux, total=total, n=1)
            if i % 500 == 0 or i == END:
                windows.append(dict(arm=run["arm"], seed=run["seed"], step=i, updates=sums["n"],
                                    **{k:sums[k]/sums["n"] for k in ("bce","weighted_rnc","total")}))
                sums.clear()
            pair = row["pair"]
            counts[pair] += 1
            digest.update((pair + "\n").encode())
    assert sum(counts.values()) == END and counts == run["exposures"]
    assert digest.hexdigest() == run["sample_order_sha256"]
    return windows


def verify_checkpoints(folder, ckpts, validation):
    raw = Path("results/semantic_overlap") / folder.relative_to(ROOT)
    assert set(ckpts) == {f"step-{s}.pth" for s in (*range(2500, END, 2500), END)}
    for name, digest in ckpts.items():
        assert sha(raw / name) == digest
    for metric, choose in (("iou", max), ("bce", min)):
        selected = read_json(folder / "selected.json")[metric]
        best = choose(validation, key=lambda row: row[metric])
        assert (selected["step"], selected["value"]) == (best["step"], best[metric])
        assert sha(raw / selected["file"]) == selected["sha256"]


def stopping_point(validation, patience, min_delta):
    best = validation[0]
    stale = 0
    for row in validation[1:]:
        if row["bce"] < best["bce"] - min_delta:
            best, stale = row, 0
        else:
            stale += 1
            if stale == patience:
                return row["step"], best["step"]
    return None, best["step"]


def replay_stopping(patience, min_delta):
    stops = []
    for arm in ARMS:
        for seed in e4.SEEDS:
            folder = OUT / arm / str(seed) if arm in ("E7", "E8") else historical(seed, arm)
            validation = [r for r in read_json(folder / "curve.json") if r["split"] == "validation"]
            stop, best = stopping_point(validation, patience, min_delta)
            stops.append(dict(arm=arm, seed=seed, patience=patience, min_delta=min_delta,
                              trigger_step=stop, best_so_far_step=best))
    write_csv(OUT / "stopping-replay.csv", stops)


def plot(rows, metrics, filename):
    fig, axes = plt.subplots(len(metrics), len(ARMS), sharex=True, sharey="row",
                             figsize=(12, 1.8 * len(metrics) + 1), squeeze=False)
    for j, arm in enumerate(ARMS):
        axes[0, j].set_title(arm)
        for i, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            for seed in e4.SEEDS:
                curve = [r for r in rows if r["seed"] == seed and r["arm"] == arm]
                ax.plot([r["step"] for r in curve], [r[metric] for r in curve], label=str(seed))
            if j == 0:
                ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Optimizer updates")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0,.03,1,.95))
    fig.savefig(OUT / filename, dpi=145)
    plt.close(fig)


def endpoint_tables(summaries):
    values = {(r["metric"], r["arm_or_contrast"]): f'{r["mean"]:.4f} ± {r["sample_sd"]:.4f}' for r in summaries}
    labels = {"iou":"Overlap IoU", "bce":"Overlap BCE", "auroc":"AUROC", "average_precision":"Average precision",
              "geodesic":"Direct geodesic error", "exact":"Exact nearest neighbor", "strict_agreement":"Strict agreement",
              "bce_grad_norm":"Extractor BCE gradient norm", "weighted_rnc_grad_norm":"Extractor weighted RnC gradient norm",
              "grad_cosine":"Extractor gradient cosine",
              **{f"recall_{p}":f"Candidate recall at {p}%" for p in (1, 5, 10, 25, 50, 100)}}
    lines = ["# Fixed-endpoint validation", "",
             "Values are means ± sample SD across three seeds at update 15,200. "
             "Differences are paired within seed. Lower BCE and geodesic error indicate improvement.", ""]
    for title, keys in (("Arms", ARMS),
                        ("Paired differences", ("E7_minus_E2", "E8_minus_E5", "E8_minus_E7",
                                                "E5_minus_E2", "interaction"))):
        lines.extend([f"## {title}", "", "| Metric | " + " | ".join(k.replace("_minus_", " − ") for k in keys) + " |",
                      "| --- | " + " | ".join("---:" for _ in keys) + " |"])
        for metric in (*METRICS, *GRADS):
            lines.append("| " + labels.get(metric, metric.capitalize()) + " | " +
                         " | ".join(values[metric, key] for key in keys) + " |")
        lines.append("")
    lines.append("Interaction is (E8 − E7) − (E5 − E2). Candidate recall weights each mapped query equally.")
    (OUT / "endpoints.md").write_text("\n".join(lines) + "\n")


def main():
    counts = progress.query_counts()
    for line in (ROOT / "e6-lambda005/validation-cache.sha256").read_text().splitlines():
        digest, name = line.split()
        assert sha(WORK / name) == digest
    old = {(r["arm"], int(r["seed"]), int(r["step"])): r
           for r in read_csv(progress.OUT / "per-seed.csv")}
    old_provenance = {(r["arm"], int(r["seed"]), int(r["step"])): r
                      for r in read_csv(progress.OUT / "provenance.csv")}
    endpoints, grid, curves, directions, provenance = {}, [], [], [], []
    training_windows = []
    for seed in e4.SEEDS:
        init = None
        for arm in ARMS:
            new = arm in ("E7", "E8")
            folder = OUT / arm / str(seed) if new else historical(seed, arm)
            run = read_json(folder / "run.json")
            assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, END)
            assert run["validation_manifest_sha256"] == sha(MANIFEST)
            if new:
                verify_run(run)
                training_windows.extend(verify_losses(folder, run))
                config = read_json(folder / "config.json")
                baseline = historical(seed, "E5" if arm == "E8" else "E2")
                reference = read_json(baseline / "config.json")
                assert config["networks"]["semantic_overlap_net"].pop("use_dino") is True
                for setting in (config, reference):
                    del setting["path"]["models"], setting["datasets"]["common"]["data_root"]
                assert config == reference, (arm, seed, "historical configuration")
                if arm == "E8":
                    assert read_json(folder / "supervision-hashes.json") == read_json(baseline / "supervision-hashes.json")
                if init is not None:
                    assert init == run["initial_sha256"]
                init = run["initial_sha256"]
            log = read_json(folder / "curve.json")
            fit = {r["step"]:r for r in log if r["split"] == "annotated_fitting"}
            val = [r for r in log if r["split"] == "validation"]
            assert [r["step"] for r in val] == [*range(0, END, 500), END]
            ckpts = read_json(folder / "checkpoint-hashes.json")
            assert ckpts == run["checkpoints"]
            if new:
                verify_checkpoints(folder, ckpts, val)
            for row in val:
                step = row["step"]
                trace = dict(arm=arm, seed=seed, step=step, fitting_bce=fit[step]["bce"],
                             fitting_rnc=fit[step]["anatomical_rnc"], validation_rnc=row["anatomical_rnc"],
                             **{k: row[k] for k in OVERLAP}, **{k: row.get(k) for k in GRADS})
                curves.append(trace)
                if step not in STEPS:
                    continue
                checkpoint_hash = ckpts[f"step-{step}.pth"]
                if new:
                    rows = e4.checkpoint_scores(seed, arm, step, folder, use_dino=True)
                    assert {(r["source"], r["target"]): r["queries"] for r in rows} == counts
                    directions.extend(dict(step=step, **r) for r in rows)
                    descriptors = {k: sum(r[k]*r["queries"] for r in rows)/sum(counts.values())
                                   for k in DESCRIPTORS}
                else:
                    key = arm, seed, step
                    assert old_provenance[key]["checkpoint_sha256"] == checkpoint_hash
                    assert old_provenance[key]["curve_sha256"] == sha(folder / "curve.json")
                    descriptors = {k:float(old[key][k]) for k in DESCRIPTORS}
                grid.append(dict(**trace, **descriptors))
                provenance.append(dict(arm=arm, seed=seed, step=step, checkpoint_sha256=checkpoint_hash,
                                       run_sha256=sha(folder / "run.json"), curve_sha256=sha(folder / "curve.json"),
                                       historical_csv_sha256="" if new else sha(progress.OUT / "per-seed.csv")))
                if step == END:
                    endpoints[seed, arm] = grid[-1]
            print(arm, seed, "scored", flush=True)
    paired, summaries = [], []
    for metric in (*METRICS, *GRADS):
        for seed in e4.SEEDS:
            a,b,c,d = [endpoints[seed,arm][metric] for arm in ARMS]
            paired.append(dict(metric=metric, seed=seed, E2=a, E5=b, E7=c, E8=d,
                               E7_minus_E2=c-a, E8_minus_E5=d-b, E8_minus_E7=d-c,
                               E5_minus_E2=b-a, interaction=(d-c)-(b-a)))
        for key in list(paired[-1])[2:]:
            values = [r[key] for r in paired[-3:]]
            summaries.append(dict(metric=metric, arm_or_contrast=key, mean=mean(values), sample_sd=stdev(values)))
    endpoint_tables(summaries)
    for name, rows in (("per-seed",grid), ("curves",curves), ("directions",directions),
                       ("paired-endpoints",paired), ("endpoint-summary",summaries),
                       ("provenance",provenance), ("training-loss-windows",training_windows)):
        write_csv(OUT / f"{name}.csv", rows)
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(11, 5))
    for i, arm in enumerate(("E7", "E8")):
        for j, seed in enumerate(e4.SEEDS):
            tw = [r for r in training_windows if (r["arm"], r["seed"]) == (arm, seed)]
            vw = [r for r in curves if (r["arm"], r["seed"]) == (arm, seed)]
            ax = axes[i, j]
            ax.plot([r["step"] for r in tw], [r["total"] for r in tw], label="Mean training objective")
            weight = 0.1 if arm == "E8" else 0.
            ax.plot([r["step"] for r in vw], [r["bce"]+weight*r["validation_rnc"] for r in vw],
                    label="Validation objective")
            ax.set_title(f"{arm} · {seed}")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Optimizer updates")
    fig.supylabel("Loss")
    fig.tight_layout(rect=(0,.03,1,.92))
    fig.savefig(OUT / "objective-trajectories.png", dpi=145)
    plt.close(fig)
    plot(curves, (("fitting_bce","Common fitting BCE"), ("bce","Validation BCE"),
                  ("iou","Validation IoU"), ("strict_agreement","Strict agreement")), "overlap-trajectories.png")
    plot(grid, (("geodesic","Geodesic error"), *((f"recall_{p}",f"Recall at {p}%") for p in (1,5,10,25,50))),
         "descriptor-trajectories.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patience", type=int, default=3, help="consecutive validation checks without improvement")
    parser.add_argument("--min-delta", type=float, default=0.)
    parser.add_argument("--replay-only", action="store_true", help="use saved curves and skip descriptor extraction")
    args = parser.parse_args()
    if args.patience < 1 or not np.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("patience must be positive and min-delta finite and nonnegative")
    if not args.replay_only:
        main()
    replay_stopping(args.patience, args.min_delta)
