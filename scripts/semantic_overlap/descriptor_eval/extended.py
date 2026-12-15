"""Score the from-scratch 30,000-update E2/E5 runs on the original reserved pairs."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import torch

from scripts.semantic_overlap.descriptor_eval import e4, progress
from scripts.semantic_overlap.descriptor_eval.progress import read_json, read_csv, write_csv
from scripts.semantic_overlap.descriptor_eval.score import ROOT, WORK, sha
from scripts.semantic_overlap.dino_controls import historical

OUT = ROOT / "e2-e5-30000"
RAW = Path("results/semantic_overlap")
END = 30000
PREFIX = 15200
STEPS = sorted({*range(2500, END + 1, 2500), PREFIX})
ARMS = ("E2", "E5")
NET = "semantic_overlap_net"


def equal_state(a, b):
    """Compare deserialized checkpoints even when their container bytes differ."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def check_run(folder, old, arm, seed):
    run, historical_run = (read_json(d / "run.json") for d in (folder, old))
    assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, END)
    for k in ("pairs", "gpu", "torch", "initial_sha256", "validation_manifest_sha256",
              "fitting_manifest_sha256", "additional_sha256"):
        assert run[k] == historical_run[k], (folder, k)
    current, original = (read_json(d / "config.json") for d in (folder, old))
    for config, updates in ((current, END), (original, PREFIX)):
        assert config["train"].pop("total_updates") == updates
        del config["path"]["models"], config["datasets"]["common"]["data_root"]
    assert current == original, folder
    if arm == "E5":
        assert read_json(folder / "supervision-hashes.json") == read_json(old / "supervision-hashes.json")
    prefix = read_json(folder / "historical-prefix.json")
    for k in ("updates", "sample_order_sha256", "exposures", "counts"):
        assert prefix[k] == historical_run[k], (folder, k)
    checksums = read_json(folder / "checkpoint-hashes.json")
    assert checksums == run["checkpoints"]
    assert set(checksums) == {f"step-{step}.pth" for step in STEPS}
    return checksums


def plot(rows):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for arm, color, marker in (("E2", "#0072B2", "o"), ("E5", "#B44913", "s")):
        values = defaultdict(list)
        for row in rows:
            if row["arm"] == arm:
                values[row["step"]].append(100 * row["recall_10"])
        means, lower, upper = [], [], []
        for step in STEPS:
            mid, sd = mean(values[step]), stdev(values[step])
            means.append(mid)
            lower.append(mid - sd)
            upper.append(mid + sd)
        ax.fill_between(STEPS, lower, upper, color=color, alpha=0.15, linewidth=0)
        ax.plot(STEPS, means, marker=marker, markersize=4, color=color, label=arm)
    ax.axvline(PREFIX, color="#555555", linestyle=":", label="Historical endpoint (15,200)")
    ax.set(title="Direct vertex retrieval on reserved validation pairs",
           xlabel="Optimizer updates", ylabel="Recall at 10% of target vertices (%)")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "recall-10.png", dpi=180)
    plt.close(fig)



def plot_validation():
    """Show the original monitoring metrics at every recorded validation update."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True, layout="constrained")
    metrics = (("bce", "Validation BCE"), ("iou", "Validation IoU"),
               ("strict_agreement", "Strict anatomical agreement"))
    for arm, color in (("E2", "#0072B2"), ("E5", "#B44913")):
        logs = [read_json(OUT / arm / str(seed) / "curve.json") for seed in e4.SEEDS]
        curves = [{r["step"]: r for r in log if r["split"] == "validation"} for log in logs]
        steps = sorted(curves[0])
        assert all(sorted(curve) == steps for curve in curves)
        for ax, (metric, label) in zip(axes, metrics):
            values = [[curve[step][metric] for curve in curves] for step in steps]
            center, spread = list(map(mean, values)), list(map(stdev, values))
            ax.plot(steps, center, color=color, label=arm)
            ax.fill_between(steps, [m - s for m, s in zip(center, spread)],
                            [m + s for m, s in zip(center, spread)], color=color, alpha=0.15, linewidth=0)
            ax.set_ylabel(label)
    for ax in axes:
        ax.axvline(PREFIX, color="#555555", linestyle=":", label="Historical endpoint (15,200)")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    axes[-1].set_xlabel("Optimizer updates")
    fig.savefig(OUT / "validation-curves.png", dpi=180)
    plt.close(fig)

def main():
    counts = progress.query_counts()
    for line in (ROOT / "e6-lambda005/validation-cache.sha256").read_text().splitlines():
        digest, name = line.split()
        assert sha(WORK / name) == digest
    old_scores = {(r["arm"], int(r["seed"]), int(r["step"])): r
                  for r in read_csv(progress.OUT / "per-seed.csv")}
    grid, directions, prefix_curves, prefix_states = [], [], [], []
    for arm in ARMS:
        for seed in e4.SEEDS:
            folder, old = OUT / arm / str(seed), historical(seed, arm)
            checksums = check_run(folder, old, arm, seed)
            old_hashes = read_json(old / "checkpoint-hashes.json")
            curves = {(r["split"], r["step"]): r for r in read_json(folder / "curve.json")}
            val_steps = sorted(step for split, step in curves if split == "validation")
            assert val_steps == sorted({*range(0, END + 1, 500), PREFIX})
            old_curve = read_json(old / "curve.json")
            assert {(r["split"], r["step"]) for r in old_curve} == {k for k in curves if k[1] <= PREFIX}
            for ref in old_curve:
                actual = curves[ref["split"], ref["step"]]
                assert actual.keys() == ref.keys()
                prefix_curves.append(dict(arm=arm, seed=seed, step=ref["step"], split=ref["split"],
                                          exact_all_metrics=actual == ref, **{
                    f"delta_{k}": actual[k] - ref[k] for k in ("bce", "iou", "strict_agreement")}))
            for step in STEPS:
                name = f"step-{step}.pth"
                checkpoint = RAW / folder.relative_to(ROOT) / name
                assert sha(checkpoint) == checksums[name]
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                scheduler = state["schedulers"][NET]
                optimizer = state["optimizers"][NET]
                assert state["iter"] == scheduler["last_epoch"] == step
                assert {int(v["step"]) for v in optimizer["state"].values()} == {step}
                next_lr = .001 * .5 ** (step // 7600)
                assert scheduler["_last_lr"] == [next_lr] and optimizer["param_groups"][0]["lr"] == next_lr
                rows = e4.checkpoint_scores(seed, arm, step, folder)
                assert len(rows) == len(counts) and {(r["source"], r["target"]): r["queries"] for r in rows} == counts
                directions.extend(dict(step=step, **r) for r in rows)
                metrics = {k: sum(r[k] * r["queries"] for r in rows) / sum(counts.values())
                           for k in progress.DESCRIPTORS}
                validation = curves["validation", step]
                grid.append(dict(arm=arm, seed=seed, step=step, **metrics,
                                 **{k: validation[k] for k in progress.OVERLAP},
                                 fitting_bce=curves["annotated_fitting", step]["bce"],
                                 next_lr=next_lr, checkpoint_sha256=checksums[name]))
                if step <= PREFIX:
                    old_path = RAW / old.relative_to(ROOT) / name
                    assert sha(old_path) == old_hashes[name]
                    same_file = checksums[name] == old_hashes[name]
                    same_state = same_file or equal_state(state, torch.load(old_path, weights_only=True, map_location="cpu"))
                    previous = old_scores.get((arm, seed, step))
                    prefix_states.append(dict(arm=arm, seed=seed, step=step, same_file=same_file,
                                              same_training_state=same_state, historical_sha256=old_hashes[name],
                                              delta_recall_10=metrics["recall_10"] - float(previous["recall_10"]) if previous else ""))
            print(f"{arm} seed {seed}: scored all {len(STEPS)} checkpoints", flush=True)
    for name, rows in (("per-seed", grid), ("directions", directions),
                       ("historical-curves", prefix_curves), ("historical-checkpoints", prefix_states)):
        write_csv(OUT / f"{name}.csv", rows)
    plot(grid)
    plot_validation()


if __name__ == "__main__":
    main()
