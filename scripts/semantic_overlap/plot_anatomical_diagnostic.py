"""Plot the two committed train-only monitoring tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(directory):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, constrained_layout=True)
    metrics = [("bce", "Overlap BCE"), ("iou", "Overlap IoU"), ("auroc", "Overlap AUROC"),
               ("anatomical_rnc", "Anatomical RnC"), ("strict_agreement", "Strict ranking agreement"),
               ("gradient_cosine", "Extractor gradient cosine")]
    for arm, color, marker in (("E0", "#245783", "o"), ("E1", "#ad5125", "s")):
        with (directory / arm / "curve.csv").open() as source:
            rows = list(csv.DictReader(source))
        steps = [int(row["step"]) for row in rows]
        for ax, (key, title) in zip(axes.flat, metrics):
            values = [float(row[key]) if row[key] else float("nan") for row in rows]
            ax.plot(steps, values, color=color, marker=marker, markersize=3, linewidth=1.6, label=arm)
            ax.set_title(title, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.set_xticks([0, 250, 500, 750, 1000])
    axes[0, 0].axhline(0.685307961, color="#666666", linestyle=":", label="Constant BCE")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 2].axhline(0, color="#666666", lw=0.8, linestyle=":")
    for ax in axes[1]:
        ax.set_xlabel("Optimizer updates")
    for ax in (axes[0, 1], axes[0, 2], axes[1, 1]):
        ax.set_ylim(-0.02, 1.02)
    fig.suptitle("Five-pair training diagnostic", fontsize=16)
    fig.savefig(directory / "learning-curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
