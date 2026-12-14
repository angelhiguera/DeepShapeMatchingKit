"""Summarize descriptor trajectories and compare them to the frozen overlap logs."""
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.semantic_overlap.report_expanded_rnc import table
from scripts.semantic_overlap.descriptor_eval import e4, e5
from scripts.semantic_overlap.descriptor_eval.progress import (
    DESCRIPTORS, FRACTIONS, OUT, OVERLAP, STEPS, read_csv, read_json, write_csv,
)

METRICS = (*DESCRIPTORS, *OVERLAP, "fitting_bce")
COLORS = ("#925318", "#09795b", "#76549b")
LABELS = {
    "geodesic": "Normalized geodesic error", "iou": "Validation IoU",
    "bce": "Validation BCE", "strict_agreement": "Strict anatomical agreement",
    **{f"recall_{p}": f"Recall at {p}% of target" for p in FRACTIONS},
}


def trajectories(data, metrics, filename):
    fig, axes = plt.subplots(len(metrics), len(e5.ARMS), figsize=(12.8, 1.65 * len(metrics) + 1.3),
                             sharex=True, sharey="row", squeeze=False)
    x = [step / 1000 for step in STEPS]
    for i, metric in enumerate(metrics):
        for j, arm in enumerate(e5.ARMS):
            ax = axes[i, j]
            values = [[data[arm, s, t][metric] for t in STEPS] for s in e4.SEEDS]
            for seed_values, color in zip(values, COLORS):
                ax.plot(x, seed_values, color=color, marker=".", linewidth=1, alpha=.9)
            mids, sds = zip(*[(mean(v), stdev(v)) for v in zip(*values)])
            ax.fill_between(x, [m-s for m,s in zip(mids,sds)], [m+s for m,s in zip(mids,sds)],
                            color="#526272", alpha=.17, linewidth=0)
            ax.plot(x, mids, color="#142330", linewidth=1.8)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(arm)
            if j == 0:
                ax.set_ylabel(LABELS[metric].replace(" at ", "\nat ").replace("anatomical ", "anatomical\n")
                              .replace("geodesic ", "geodesic\n"), fontsize=9)
            ax.set_xticks(x, ["2.5","5","7.5","10","12.5","15.2"], fontsize=8)
    handles = [Line2D([], [], color=c, marker=".", label=f"Seed {s}") for c,s in zip(COLORS, e4.SEEDS)]
    handles.append(Line2D([], [], color="#142330", lw=2, label="Mean (band = ±1 sample SD)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.supxlabel("Optimizer updates (thousands)")
    fig.tight_layout(rect=(0,.025,1,.965))
    fig.savefig(OUT / filename, dpi=145)
    plt.close(fig)


def differences(start, end):
    return {f"delta_{k}": end[k] - start[k] for k in METRICS}


def main():
    data = {}
    for row in read_csv(OUT / "per-seed.csv"):
        key = (row["arm"], int(row["seed"]), int(row["step"]))
        assert key not in data
        data[key] = {k:float(row[k]) for k in METRICS}
    assert len(data) == 72
    aggregate, markers, intervals = [], [], []
    for arm in e5.ARMS:
        for t in STEPS:
            row = dict(arm=arm, step=t)
            for k in METRICS:
                samples = [data[arm,s,t][k] for s in e4.SEEDS]
                row[k + "_mean"], row[k + "_sample_sd"] = mean(samples), stdev(samples)
            aggregate.append(row)
        for s in e4.SEEDS:
            series = read_json(e5.evidence(s,arm) / "curve.json")
            val = sorted((r for r in series if r["split"] == "validation"), key=lambda r:r["step"])
            for criterion, select, metric in (("minimum_bce",min,"bce"), ("maximum_iou",max,"iou")):
                best = select(val, key=lambda r:r[metric])
                anchor = next(t for t in STEPS if t >= best["step"])
                markers.append(dict(arm=arm, seed=s, criterion=criterion, logged_best=best["step"],
                                    start=anchor, end=STEPS[-1],
                                    **differences(data[arm,s,anchor],data[arm,s,STEPS[-1]])))
            for t, u in zip(STEPS, STEPS[1:]):
                changes = differences(data[arm,s,t],data[arm,s,u])
                intervals.append(dict(arm=arm,seed=s,start=t,end=u,
                                      validation_bce_up_fitting_bce_down=changes["delta_bce"]>0 and changes["delta_fitting_bce"]<0,
                                      **changes))
    sections = ["# Checkpoint metrics", "Each cell gives the mean ± sample standard deviation over seeds 1234, 42 and 2027."]
    for metric, label in LABELS.items():
        rows = []
        for t in STEPS:
            row = [t]
            for arm in e5.ARMS:
                values = [data[arm,s,t][metric] for s in e4.SEEDS]
                row.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
            rows.append(row)
        sections.extend([f"## {label}", table(["Update", *e5.ARMS], rows)])
    (OUT / "curve-tables.md").write_text("\n\n".join(sections) + "\n")
    write_csv(OUT / "mean-sd.csv", aggregate)
    write_csv(OUT / "post-overlap-optimum.csv", markers)
    write_csv(OUT / "adjacent-intervals.csv", intervals)
    trajectories(data, ("bce","iou","strict_agreement","geodesic","recall_10"), "overlap-and-descriptors.png")
    trajectories(data, tuple(f"recall_{p}" for p in FRACTIONS), "recall-by-budget.png")


if __name__ == "__main__":
    main()
